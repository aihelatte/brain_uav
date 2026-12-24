"""Unified V3 ANN/SNN multi-seed training, MPS concurrency, evaluation, and split-export pipeline.

Designed for the V3 upgraded scenario preset (2400 km range, 1500 s horizon,
12g kinematic constraints) without modifying any historical V2 defaults or
frozen V2 source manifests.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import sys
import time
from typing import Any, Callable, Sequence

from brain_uav.config import ScenarioConfig
from brain_uav.models import require_v2_spikingjelly
from brain_uav.scripts.run_v2_td3_curriculum import prepare_v2_validation_pools
from brain_uav.scripts.v2_mps_diagnostic import (
    CONTROL as MPS_CONTROL,
    SERVER as MPS_SERVER,
    Session as MPSSession,
    gpu_processes,
    mps_processes,
)
from brain_uav.trainers.v2_bc import load_v2_bc_trajectory_cluster
from brain_uav.trainers.v2_validation import (
    derive_validation_stage_seed,
    evaluate_v2_fixed_validation,
    generate_v2_validation_pool,
    load_v2_validation_pool,
    save_v2_validation_pool,
    scenario_config_snapshot,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_EXPERT_CLUSTER = Path('outputs/v3_2400km_12g_20261212_184034/expert_clusters')
DEFAULT_MODELS = ('ann', 'snn')
DEFAULT_SEEDS = (7, 11, 23, 41)
ALL_STAGES = ('easy', 'medium', 'hard')
VALIDATION_SEED = 20260904
INDEPENDENT_SEED = 20261121
DEFAULT_SCENARIO_COUNT = 100
DEFAULT_TMUX_SESSION = 'v3_4seed_mps'


def file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(text, encoding='utf-8')
    tmp.replace(path)


def atomic_write_json(path: Path, payload: Any) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    atomic_write_text(path, text)


def _link_or_copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if source.resolve() == target.resolve():
            return
        target.unlink()
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def _resolve_stages(max_stage: str, start_stage: str = 'easy') -> tuple[str, ...]:
    start_idx = ALL_STAGES.index(start_stage)
    end_idx = ALL_STAGES.index(max_stage)
    if start_idx > end_idx:
        raise ValueError(f'start_stage ({start_stage}) cannot come after max_stage ({max_stage}).')
    return ALL_STAGES[start_idx : end_idx + 1]


def _resolve_expert_cluster(path: Path) -> Path:
    return path if path.is_absolute() else (REPO_ROOT / path)


def _default_run_root(run_label: str) -> Path:
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    return REPO_ROOT / 'outputs' / f'{run_label}_{stamp}'


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    start_stage = getattr(args, 'start_stage', 'easy')
    pipeline_mode = getattr(args, 'mode', 'staged')
    stages = list(_resolve_stages(args.max_stage, start_stage))
    models = list(args.models)
    seeds = [int(s) for s in args.seeds]
    if pipeline_mode == 'staged':
        jobs = [
            {
                'id': f'{stage}_{model}_seed{seed}',
                'stage': stage,
                'model': model,
                'seed': seed,
                'stage_dir': f'runs/{stage}_{model}_seed{seed}',
            }
            for stage in stages
            for seed in seeds
            for model in models
        ]
    else:
        jobs = [
            {
                'id': f'{model}_seed{seed}',
                'model': model,
                'seed': seed,
                'stages': stages,
                'bc_dir': f'runs/bc_{model}_seed{seed}',
                'td3_dir': f'runs/td3_{model}_seed{seed}',
            }
            for seed in seeds
            for model in models
        ]
    return {
        'format': 'v2_training_pipeline',
        'pipeline_generation': 'v3',
        'pipeline_mode': pipeline_mode,
        'format_version': 1,
        'scenario_preset': 'upgraded_preset',
        'scenario_config': scenario_config_snapshot(ScenarioConfig.upgraded_preset()),
        'root': str(args.root),
        'run_label': args.run_label,
        'expert_cluster': str(_resolve_expert_cluster(args.expert_cluster)),
        'models': models,
        'seeds': seeds,
        'start_stage': start_stage,
        'stages': stages,
        'bc_seed': int(getattr(args, 'bc_seed', 7)),
        'parent_ann': str(args.parent_ann) if getattr(args, 'parent_ann', None) else None,
        'parent_snn': str(args.parent_snn) if getattr(args, 'parent_snn', None) else None,
        'max_workers': int(args.max_workers),
        'device': args.device,
        'use_mps': bool(args.mps),
        'validation_seed': int(args.validation_seed),
        'independent_seed': int(args.independent_seed),
        'scenario_count': int(args.scenario_count),
        'eval_independent': bool(args.eval_independent),
        'export_winner_pt': bool(args.export_winner_pt),
        'jobs': jobs,
    }


def run_preflight_check(
    args: argparse.Namespace,
    *,
    check_gpu_idle: Callable[[], list[int] | set[int]] = gpu_processes,
    check_mps_running: Callable[[], list[str]] = mps_processes,
) -> dict[str, Any]:
    """Read-only environment, expert cluster, CUDA, and MPS readiness check."""

    errors: list[str] = []
    info: dict[str, Any] = {
        'python': sys.executable,
        'repo_root': str(REPO_ROOT),
        'device': args.device,
        'use_mps': bool(args.mps),
    }

    expert_dir = _resolve_expert_cluster(args.expert_cluster)
    info['expert_cluster'] = str(expert_dir)
    if not (expert_dir / 'manifest.json').is_file():
        errors.append(f'Missing expert cluster manifest: {expert_dir / "manifest.json"}')
    else:
        try:
            cluster = load_v2_bc_trajectory_cluster(expert_dir)
            expected_cfg = scenario_config_snapshot(ScenarioConfig.upgraded_preset())
            info['expert_trajectory_count'] = int(cluster.trajectory_count)
            info['expert_uav_collision_radius'] = float(cluster.uav_collision_radius)
            if cluster.manifest.get('scenario_config') != expected_cfg:
                errors.append('Expert cluster scenario_config does not match ScenarioConfig.upgraded_preset().')
        except Exception as exc:
            errors.append(f'Failed to load expert cluster: {exc}')

    if 'snn' in args.models:
        try:
            require_v2_spikingjelly()
            info['spikingjelly'] = 'ok'
        except Exception as exc:
            errors.append(f'SpikingJelly unavailable: {exc}')

    if args.device == 'cuda':
        try:
            self_pid = os.getpid()
            active_gpu = sorted(int(p) for p in check_gpu_idle() if int(p) != self_pid)
            info['active_gpu_pids'] = active_gpu
            if active_gpu and not args.allow_busy_gpu:
                errors.append(f'GPU currently in use by PIDs {active_gpu}.')
        except Exception as exc:
            errors.append(f'GPU process query failed: {exc}')

        try:
            import torch

            if not torch.cuda.is_available():
                errors.append('CUDA requested but torch.cuda.is_available() is False.')
            else:
                info['cuda_device'] = torch.cuda.get_device_name(0)
                smi = subprocess.run(
                    ['nvidia-smi', '--query-gpu=memory.free,memory.total', '--format=csv,noheader,nounits'],
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=False,
                )
                if smi.returncode == 0 and smi.stdout.strip():
                    first_line = smi.stdout.strip().splitlines()[0]
                    free_mib, total_mib = [float(x.strip()) for x in first_line.split(',')[:2]]
                    info['cuda_free_gib'] = round(free_mib / 1024.0, 2)
                    info['cuda_total_gib'] = round(total_mib / 1024.0, 2)
        except Exception as exc:
            errors.append(f'CUDA check failed: {exc}')

    if args.mps:
        for binary in (MPS_CONTROL, MPS_SERVER):
            if not os.access(binary, os.X_OK):
                errors.append(f'Missing executable MPS binary: {binary}')
        try:
            running_mps = list(check_mps_running())
            info['active_mps_processes'] = running_mps
            if running_mps:
                errors.append(f'Existing MPS process detected: {running_mps}')
        except Exception as exc:
            errors.append(f'MPS process query failed: {exc}')

    if args.root.exists() and any(args.root.iterdir()):
        errors.append(f'Refusing to overwrite non-empty output root: {args.root}')

    start_stage = getattr(args, 'start_stage', 'easy')
    if getattr(args, 'mode', 'staged') == 'staged' and start_stage != 'easy':
        for model in args.models:
            parent_path = getattr(args, f'parent_{model}', None)
            if parent_path is None:
                errors.append(f'start_stage={start_stage} requires --parent-{model} checkpoint.')
            else:
                resolved_p = parent_path if parent_path.is_absolute() else (REPO_ROOT / parent_path)
                if not resolved_p.is_file():
                    errors.append(f'Missing --parent-{model} checkpoint: {resolved_p}')

    return {'ok': not errors, 'errors': errors, 'info': info}


def _scenario_physical_keys(pool) -> list[str]:
    keys = []
    for record in pool.scenarios:
        payload = record['payload'] if isinstance(record, dict) and 'payload' in record else record
        keys.append(
            json.dumps(
                {
                    'state': payload['state'],
                    'goal': payload['goal'],
                    'zones': payload.get('zones', []),
                    'curriculum_level': payload.get('curriculum_level'),
                },
                sort_keys=True,
                separators=(',', ':'),
            )
        )
    return keys


def prepare_v3_pools(
    root: Path,
    *,
    scenario_config: ScenarioConfig,
    stages: Sequence[str],
    validation_seed: int,
    independent_seed: int,
    scenario_count: int,
    uav_collision_radius: float,
    seed_pool_search_root: Path | None = None,
    include_independent: bool = True,
) -> dict[str, Any]:
    """Prepare locked validation & independent pools before launching concurrent workers."""

    pools_dir = root / 'pools'
    pools_dir.mkdir(parents=True, exist_ok=True)

    # Optionally copy existing V3 validation pools from prior run if matching
    if seed_pool_search_root is not None and seed_pool_search_root.is_dir():
        for stage in stages:
            fname = f'v2_validation_{stage}.json'
            dst = pools_dir / fname
            if dst.is_file():
                continue
            for cand_dir in (
                'validation_pools_2400km_seed20260904',
                'validation_pools_snn_2400km_seed20260904',
                'pools',
            ):
                src = seed_pool_search_root / cand_dir / fname
                if src.is_file():
                    shutil.copyfile(src, dst)
                    break

    validation_pools = prepare_v2_validation_pools(
        pools_dir,
        scenario_config,
        validation_seed=validation_seed,
        scenario_count=scenario_count,
        uav_collision_radius=uav_collision_radius,
    )

    evidence: dict[str, Any] = {
        'validation_seed': validation_seed,
        'independent_seed': independent_seed,
        'scenario_count': scenario_count,
        'validation': {},
        'independent': {},
    }

    val_keys: set[str] = set()
    for stage in stages:
        p = Path(validation_pools[stage])
        pool_obj = load_v2_validation_pool(p, expected_level=stage)
        val_keys.update(_scenario_physical_keys(pool_obj))
        evidence['validation'][stage] = {
            'path': f'pools/{p.name}',
            'sha256': file_sha256(p),
            'content_digest': pool_obj.content_digest,
            'stage_seed': pool_obj.stage_seed,
            'scenario_count': len(pool_obj.scenarios),
        }

    if include_independent:
        ind_keys: set[str] = set()
        for stage in stages:
            p = pools_dir / f'v2_independent_{stage}.json'
            if p.is_file():
                pool_obj = load_v2_validation_pool(p, expected_level=stage)
            else:
                pool_obj = generate_v2_validation_pool(
                    scenario_config,
                    stage,
                    scenario_count=scenario_count,
                    master_seed=independent_seed,
                    uav_collision_radius=uav_collision_radius,
                )
                save_v2_validation_pool(p, pool_obj)
            stage_keys = set(_scenario_physical_keys(pool_obj))
            if stage_keys & val_keys or stage_keys & ind_keys:
                raise ValueError(f'Independent pool overlaps with validation or prior stage pool on {stage}.')
            ind_keys.update(stage_keys)
            evidence['independent'][stage] = {
                'path': f'pools/{p.name}',
                'sha256': file_sha256(p),
                'content_digest': pool_obj.content_digest,
                'stage_seed': pool_obj.stage_seed,
                'scenario_count': len(pool_obj.scenarios),
            }

    atomic_write_json(root / 'pools.json', evidence)
    return evidence


def _run_concurrent_jobs(
    *,
    root: Path,
    expert_cluster: Path,
    models: Sequence[str],
    seeds: Sequence[int],
    max_stage: str,
    validation_seed: int,
    device: str,
    max_workers: int,
    use_mps: bool,
    session_factory: Callable[[Path], Any] = MPSSession,
    popen_factory: Callable[..., Any] = subprocess.Popen,
    poll_interval_s: float = 2.0,
) -> dict[str, Any]:
    """Run all (model, seed) BC -> TD3 curriculum jobs concurrently with optional private MPS."""

    logs_dir = root / 'logs'
    runs_dir = root / 'runs'
    logs_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    ordered_jobs = [(model, int(seed), f'{model}_seed{seed}') for seed in seeds for model in models]
    pending_queue = list(ordered_jobs)
    active: dict[str, tuple[str, Any, float, str, int]] = {}
    records: dict[str, dict[str, Any]] = {}
    results: dict[str, str] = {}
    drain = False

    def _handle_signal(_signum, _frame):
        nonlocal drain
        drain = True

    old_handlers: dict[int, Any] = {}
    for sig_name in ('SIGINT', 'SIGTERM', 'SIGHUP'):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                old_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, _handle_signal)
            except (ValueError, OSError):
                pass

    def _save_status() -> None:
        atomic_write_json(
            root / 'status.json',
            {
                'updated_at': datetime.now().isoformat(timespec='seconds'),
                'use_mps': use_mps,
                'processes': records,
                'results': results,
            },
        )

    base_env = dict(os.environ)
    src_path = str(REPO_ROOT / 'src')
    prev_py = base_env.get('PYTHONPATH', '')
    base_env['PYTHONPATH'] = src_path if not prev_py else f'{src_path}{os.pathsep}{prev_py}'
    base_env['PYTHONUNBUFFERED'] = '1'
    base_env['PYTHONDONTWRITEBYTECODE'] = '1'

    session = session_factory(root / 'mps') if use_mps else None
    worker_env = dict(base_env)
    mps_info: dict[str, Any] = {'enabled': use_mps, 'stopped': None}

    def _launch(model: str, seed: int, tag: str, phase: str) -> None:
        key = f'{phase}_{tag}'
        out_dir = runs_dir / key
        if phase == 'bc':
            module_args = [
                'brain_uav.scripts.train_v2_bc',
                '--trajectory-cluster', str(expert_cluster),
                '--output-dir', str(out_dir),
            ]
        else:
            best_ckpt = runs_dir / f'bc_{tag}' / f'bc_v2_{model}_best.pt'
            module_args = [
                'brain_uav.scripts.run_v2_td3_curriculum',
                '--bc-checkpoint', str(best_ckpt),
                '--output-root', str(out_dir),
                '--validation-pool-dir', str(root / 'pools'),
                '--validation-seed', str(validation_seed),
                '--max-stage', max_stage,
            ]
        cmd = [
            sys.executable, '-u', '-B', '-m',
            *module_args,
            '--model', model,
            '--seed', str(seed),
            '--device', device,
        ]
        log_path = logs_dir / f'{key}.log'
        log_file = log_path.open('w', encoding='utf-8')
        try:
            popen_kwargs: dict[str, Any] = {
                'env': worker_env,
                'stdin': subprocess.DEVNULL,
                'stdout': log_file,
                'stderr': subprocess.STDOUT,
            }
            if os.name != 'nt':
                popen_kwargs['start_new_session'] = True
            proc = popen_factory(cmd, **popen_kwargs)
        finally:
            log_file.close()

        active[tag] = (phase, proc, time.monotonic(), model, seed)
        if session is not None:
            session.register({key: proc})
        records[key] = {
            'pid': proc.pid,
            'model': model,
            'seed': seed,
            'phase': phase,
            'mps_server': None,
            'exit_code': None,
            'log': f'logs/{key}.log',
        }
        print(f'[{time.strftime("%H:%M:%S")}] START {key} pid={proc.pid}', flush=True)
        _save_status()

    try:
        if session is not None:
            session.start()
            worker_env.update({
                'CUDA_MPS_PIPE_DIRECTORY': str(session.pipe),
                'CUDA_MPS_LOG_DIRECTORY': str(session.root / 'logs'),
            })
            mps_info['daemon_pid'] = session.daemon_pid
            mps_info['pipe_directory'] = str(session.pipe)
            print(
                f'[{time.strftime("%H:%M:%S")}] Private MPS started '
                f'daemon_pid={session.daemon_pid} pipe={session.pipe}',
                flush=True,
            )

        while pending_queue or active:
            while not drain and pending_queue and len(active) < max_workers:
                model, seed, tag = pending_queue.pop(0)
                _launch(model, seed, tag, 'bc')

            if session is not None and not drain:
                unverified = [
                    (f'{phase}_{tag}', proc, started_at)
                    for tag, (phase, proc, started_at, _, _) in active.items()
                    if records[f'{phase}_{tag}']['mps_server'] is None and proc.poll() is None
                ]
                if unverified:
                    clients = session.clients()
                    for key, proc, started_at in unverified:
                        if proc.pid in clients and proc.poll() is None:
                            records[key]['mps_server'] = clients[proc.pid]
                            print(
                                f'[{time.strftime("%H:%M:%S")}] MPS VERIFIED '
                                f'{key} pid={proc.pid} server={clients[proc.pid]}',
                                flush=True,
                            )
                            _save_status()
                        elif time.monotonic() - started_at > 180 and not records[key].get('warned'):
                            print(f'[WARN] MPS membership still unconfirmed for {key} pid={proc.pid}', flush=True)
                            records[key]['warned'] = True

            for tag, (phase, proc, _started_at, model, seed) in list(active.items()):
                rc = proc.poll()
                if rc is None:
                    continue
                del active[tag]
                key = f'{phase}_{tag}'
                records[key]['exit_code'] = int(rc)
                verified = (not use_mps) or (records[key]['mps_server'] is not None)

                if phase == 'bc':
                    best_ckpt = runs_dir / key / f'bc_v2_{model}_best.pt'
                    if rc != 0 or not best_ckpt.is_file() or best_ckpt.stat().st_size == 0:
                        results[tag] = 'BC_ERROR'
                    elif drain:
                        results[tag] = 'STOPPED'
                    elif not verified:
                        results[tag] = 'BC_MPS_UNVERIFIED'
                    else:
                        _launch(model, seed, tag, 'td3')
                        continue
                else:
                    summary_path = runs_dir / key / 'summary.json'
                    try:
                        summary = json.loads(summary_path.read_text(encoding='utf-8'))
                    except (OSError, ValueError):
                        summary = {}
                    if rc == 0 and summary.get('passed') is True:
                        results[tag] = 'PASS' if verified else 'TD3_MPS_UNVERIFIED'
                    elif rc == 1 and summary.get('passed') is False:
                        results[tag] = f'NOT_PASSED_{summary.get("failed_stage")}'
                    else:
                        results[tag] = 'TD3_ERROR'

                print(f'[{time.strftime("%H:%M:%S")}] DONE  {tag} -> {results[tag]} (rc={rc})', flush=True)
                _save_status()

            if active:
                time.sleep(poll_interval_s)
    finally:
        for _phase, proc, _started_at, _model, _seed in active.values():
            proc.wait()
        if session is not None and session.started:
            cleanup = session.finish()
            mps_info['cleanup'] = cleanup
            mps_info['stopped'] = bool(cleanup.get('stopped'))
            atomic_write_json(root / 'mps' / 'session.json', cleanup)
            if not mps_info['stopped']:
                raise RuntimeError(f'MPS shutdown unconfirmed: {cleanup.get("cleanup_error")}')
            print(f'[{time.strftime("%H:%M:%S")}] Private MPS safely stopped.', flush=True)
        for sig, handler in old_handlers.items():
            try:
                signal.signal(sig, handler)
            except (ValueError, OSError):
                pass

    return {
        'processes': records,
        'results': results,
        'mps': mps_info,
        'drained': drain,
    }


def _extract_single_stage_metrics_row(
    stage_dir: Path,
    *,
    model: str,
    seed: int,
    stage: str,
    metrics_path: Path,
    ckpt_path: Path,
) -> dict[str, Any]:
    """Extract standardized stage metrics row from a train_v2_td3 metrics JSON."""

    data: dict[str, Any] = {}
    if metrics_path.is_file():
        try:
            data = json.loads(metrics_path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            data = {}
    res = data.get('result') if isinstance(data.get('result'), dict) else {}
    val_records = res.get('validation_records') if isinstance(res.get('validation_records'), list) else []
    last_val = val_records[-1] if val_records else {}
    scenarios = last_val.get('scenarios') if isinstance(last_val.get('scenarios'), list) else []
    goal_steps = [float(s['episode_length']) for s in scenarios if s.get('outcome') == 'goal']
    goal_returns = [float(s['episode_return']) for s in scenarios if s.get('outcome') == 'goal']
    avg_goal_steps = last_val.get('avg_goal_steps')
    if avg_goal_steps is None and goal_steps:
        avg_goal_steps = round(statistics.mean(goal_steps), 2)
    avg_goal_return = last_val.get('avg_goal_return')
    if avg_goal_return is None and goal_returns:
        avg_goal_return = round(statistics.mean(goal_returns), 2)

    counts = last_val.get('outcome_counts') if isinstance(last_val.get('outcome_counts'), dict) else {}
    goal_count = last_val.get('goal_count')
    if goal_count is None and 'goal' in counts:
        goal_count = int(counts['goal'])
    scenario_count = last_val.get('scenario_count', DEFAULT_SCENARIO_COUNT)
    goal_rate = (float(goal_count) / float(scenario_count)) if (goal_count is not None and scenario_count) else None
    passed = bool(res.get('passed_validation') is True)
    return {
        'model': model,
        'seed': int(seed),
        'stage': stage,
        'passed': passed,
        'steps': res.get('steps') or res.get('stage_steps'),
        'goal_count': goal_count,
        'scenario_count': scenario_count,
        'goal_rate': goal_rate,
        'avg_goal_steps': avg_goal_steps,
        'avg_goal_return': avg_goal_return,
        'collision_count': counts.get('collision', last_val.get('collision_count')),
        'ground_count': counts.get('ground', last_val.get('ground_count')),
        'boundary_count': counts.get('boundary', last_val.get('boundary_count')),
        'timeout_count': counts.get('timeout', last_val.get('timeout_count')),
        'checkpoint': str(ckpt_path) if ckpt_path.is_file() else None,
        'source_summary': f'runs/{stage_dir.name}/{metrics_path.name}',
    }


def _select_batch_winner(
    *,
    winners_dir: Path,
    stage: str,
    model: str,
    candidates: list[dict[str, Any]],
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Select one winner checkpoint for (stage, model) and write selection JSON."""

    winners_dir.mkdir(parents=True, exist_ok=True)
    batch = f'{stage}-{model}'
    passed_cands = [c for c in candidates if c['passed'] and c['checkpoint']]
    passed_cands.sort(
        key=lambda c: (
            -(c['goal_count'] if c['goal_count'] is not None else -1),
            (c['avg_goal_steps'] if c['avg_goal_steps'] is not None else 1e18),
            int(c['seed']),
        )
    )
    selection_path = winners_dir / f'{batch}.selection.json'
    if passed_cands:
        winner = passed_cands[0]
        src_ckpt = Path(winner['checkpoint'])
        dst_ckpt = winners_dir / f'{batch}.pt'
        _link_or_copy(src_ckpt, dst_ckpt)
        ckpt_hash = file_sha256(dst_ckpt)
        selection_payload = {
            'batch': batch,
            'stage': stage,
            'model': model,
            'status': 'promoted',
            'winner_seed': int(winner['seed']),
            'winner_goal_count': winner['goal_count'],
            'winner_goal_rate': winner['goal_rate'],
            'winner_avg_goal_steps': winner['avg_goal_steps'],
            'checkpoint': f'winners/{dst_ckpt.name}',
            'checkpoint_sha256': ckpt_hash,
            'source_checkpoint': str(src_ckpt.relative_to(winners_dir.parent).as_posix())
            if winners_dir.parent in src_ckpt.parents else str(src_ckpt),
            'candidates': [
                {
                    'seed': int(c['seed']),
                    'passed': bool(c['passed']),
                    'goal_count': c['goal_count'],
                    'avg_goal_steps': c['avg_goal_steps'],
                }
                for c in candidates
            ],
        }
        atomic_write_json(selection_path, selection_payload)
        sel_hash = file_sha256(selection_path)
        manifest_entry = {
            'status': 'promoted',
            'winner_seed': int(winner['seed']),
            'selection': f'winners/{selection_path.name}',
            'selection_sha256': sel_hash,
            'checkpoint': f'winners/{dst_ckpt.name}',
            'checkpoint_sha256': ckpt_hash,
        }
        return selection_payload, manifest_entry

    selection_payload = {
        'batch': batch,
        'stage': stage,
        'model': model,
        'status': 'no_formal_pass',
        'winner_seed': None,
        'candidates': [
            {
                'seed': int(c['seed']),
                'passed': bool(c['passed']),
                'goal_count': c['goal_count'],
                'avg_goal_steps': c['avg_goal_steps'],
            }
            for c in candidates
        ],
    }
    atomic_write_json(selection_path, selection_payload)
    sel_hash = file_sha256(selection_path)
    manifest_entry = {
        'status': 'no_formal_pass',
        'selection': f'winners/{selection_path.name}',
        'selection_sha256': sel_hash,
    }
    return None, manifest_entry


def _run_staged_promotion_jobs(
    *,
    root: Path,
    expert_cluster: Path,
    models: Sequence[str],
    seeds: Sequence[int],
    stages: Sequence[str],
    bc_seed: int,
    parent_checkpoints: dict[str, Path | None],
    device: str,
    max_workers: int,
    use_mps: bool,
    session_factory: Callable[[Path], Any] = MPSSession,
    popen_factory: Callable[..., Any] = subprocess.Popen,
    poll_interval_s: float = 2.0,
) -> dict[str, Any]:
    """V2-style staged promotion: 4 seeds/model per wave -> pick best winner -> promote to next stage."""

    logs_dir = root / 'logs'
    runs_dir = root / 'runs'
    winners_dir = root / 'winners'
    logs_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)
    winners_dir.mkdir(parents=True, exist_ok=True)

    records: dict[str, dict[str, Any]] = {}
    results: dict[str, str] = {}
    stage_rows: list[dict[str, Any]] = []
    winners_info: dict[str, dict[str, Any]] = {}
    batches_manifest: dict[str, Any] = {}
    drain = False

    def _handle_signal(_signum, _frame):
        nonlocal drain
        drain = True

    old_handlers: dict[int, Any] = {}
    for sig_name in ('SIGINT', 'SIGTERM', 'SIGHUP'):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                old_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, _handle_signal)
            except (ValueError, OSError):
                pass

    def _save_status() -> None:
        atomic_write_json(
            root / 'status.json',
            {
                'updated_at': datetime.now().isoformat(timespec='seconds'),
                'pipeline_mode': 'staged',
                'use_mps': use_mps,
                'processes': records,
                'results': results,
                'batches': batches_manifest,
            },
        )

    base_env = dict(os.environ)
    src_path = str(REPO_ROOT / 'src')
    prev_py = base_env.get('PYTHONPATH', '')
    base_env['PYTHONPATH'] = src_path if not prev_py else f'{src_path}{os.pathsep}{prev_py}'
    base_env['PYTHONUNBUFFERED'] = '1'
    base_env['PYTHONDONTWRITEBYTECODE'] = '1'

    session = session_factory(root / 'mps') if use_mps else None
    worker_env = dict(base_env)
    mps_info: dict[str, Any] = {'enabled': use_mps, 'stopped': None}

    def _run_wave(wave_name: str, wave_specs: list[dict[str, Any]]) -> dict[str, int]:
        """Run one wave of concurrent subprocesses under the shared MPS session."""

        queue = list(wave_specs)
        active: dict[str, tuple[Any, float, dict[str, Any]]] = {}
        exit_codes: dict[str, int] = {}

        try:
            while queue or active:
                while not drain and queue and len(active) < max_workers:
                    spec = queue.pop(0)
                    key = spec['key']
                    log_path = logs_dir / f'{key}.log'
                    log_file = log_path.open('w', encoding='utf-8')
                    try:
                        popen_kwargs: dict[str, Any] = {
                            'env': worker_env,
                            'stdin': subprocess.DEVNULL,
                            'stdout': log_file,
                            'stderr': subprocess.STDOUT,
                        }
                        if os.name != 'nt':
                            popen_kwargs['start_new_session'] = True
                        proc = popen_factory(spec['cmd'], **popen_kwargs)
                    finally:
                        log_file.close()

                    active[key] = (proc, time.monotonic(), spec)
                    if session is not None:
                        session.register({key: proc})
                    records[key] = {
                        'pid': proc.pid,
                        'wave': wave_name,
                        'model': spec['model'],
                        'seed': spec['seed'],
                        'stage': spec.get('stage', 'bc'),
                        'mps_server': None,
                        'exit_code': None,
                        'log': f'logs/{key}.log',
                    }
                    print(f'[{time.strftime("%H:%M:%S")}] [{wave_name}] START {key} pid={proc.pid}', flush=True)
                    _save_status()

                if session is not None and not drain:
                    unverified = [
                        (key, proc, started_at)
                        for key, (proc, started_at, _) in active.items()
                        if records[key]['mps_server'] is None and proc.poll() is None
                    ]
                    if unverified:
                        clients = session.clients()
                        for key, proc, started_at in unverified:
                            if proc.pid in clients and proc.poll() is None:
                                records[key]['mps_server'] = clients[proc.pid]
                                print(
                                    f'[{time.strftime("%H:%M:%S")}] [{wave_name}] MPS VERIFIED '
                                    f'{key} pid={proc.pid} server={clients[proc.pid]}',
                                    flush=True,
                                )
                                _save_status()
                            elif time.monotonic() - started_at > 180 and not records[key].get('warned'):
                                print(f'[WARN] MPS membership still unconfirmed for {key} pid={proc.pid}', flush=True)
                                records[key]['warned'] = True

                for key, (proc, _started_at, _spec) in list(active.items()):
                    rc = proc.poll()
                    if rc is None:
                        continue
                    del active[key]
                    records[key]['exit_code'] = int(rc)
                    exit_codes[key] = int(rc)
                    print(f'[{time.strftime("%H:%M:%S")}] [{wave_name}] DONE  {key} (rc={rc})', flush=True)
                    _save_status()

                if active:
                    time.sleep(poll_interval_s)
        finally:
            for proc, _started_at, _spec in active.values():
                proc.wait()

        return exit_codes

    active_parents: dict[str, Path | None] = {m: parent_checkpoints.get(m) for m in models}

    try:
        if session is not None:
            session.start()
            worker_env.update({
                'CUDA_MPS_PIPE_DIRECTORY': str(session.pipe),
                'CUDA_MPS_LOG_DIRECTORY': str(session.root / 'logs'),
            })
            mps_info['daemon_pid'] = session.daemon_pid
            mps_info['pipe_directory'] = str(session.pipe)
            print(
                f'[{time.strftime("%H:%M:%S")}] Private MPS started '
                f'daemon_pid={session.daemon_pid} pipe={session.pipe}',
                flush=True,
            )

        # Wave 0: BC initialization (only for models without an external parent checkpoint)
        bc_specs: list[dict[str, Any]] = []
        for model in models:
            if active_parents[model] is not None:
                print(f'[Wave BC] Reusing provided parent for {model}: {active_parents[model]}', flush=True)
                continue
            key = f'bc_{model}_seed{bc_seed}'
            bc_dir = runs_dir / key
            cmd = [
                sys.executable, '-u', '-B', '-m',
                'brain_uav.scripts.train_v2_bc',
                '--trajectory-cluster', str(expert_cluster),
                '--output-dir', str(bc_dir),
                '--model', model,
                '--seed', str(bc_seed),
                '--device', device,
            ]
            bc_specs.append({'key': key, 'model': model, 'seed': bc_seed, 'stage': 'bc', 'cmd': cmd, 'out_dir': bc_dir})

        if bc_specs and not drain:
            bc_rcs = _run_wave('Wave-BC', bc_specs)
            for spec in bc_specs:
                key = spec['key']
                model = spec['model']
                best_ckpt = spec['out_dir'] / f'bc_v2_{model}_best.pt'
                verified = (not use_mps) or (records.get(key, {}).get('mps_server') is not None)
                if bc_rcs.get(key) == 0 and best_ckpt.is_file() and best_ckpt.stat().st_size > 0 and verified:
                    active_parents[model] = best_ckpt
                    results[key] = 'PASS'
                else:
                    active_parents[model] = None
                    results[key] = 'BC_ERROR' if verified else 'BC_MPS_UNVERIFIED'
            _save_status()

        # Wave 1..K: Stage-by-stage promotion (Easy -> Medium -> Hard)
        for stage in stages:
            if drain:
                break
            wave_specs: list[dict[str, Any]] = []
            for model in models:
                parent_ckpt = active_parents.get(model)
                batch = f'{stage}-{model}'
                if parent_ckpt is None:
                    batches_manifest[batch] = {'status': 'blocked_by_no_formal_pass'}
                    print(f'[Wave-{stage}] Skipping {batch}: no promoted parent checkpoint.', flush=True)
                    continue
                for seed in seeds:
                    key = f'{stage}_{model}_seed{seed}'
                    stage_dir = runs_dir / key
                    stage_dir.mkdir(parents=True, exist_ok=True)
                    prefix = 'v2_snn_td3' if model == 'snn' else 'v2_td3'
                    ckpt_path = stage_dir / f'{prefix}_{stage}.pt'
                    metrics_path = stage_dir / f'{prefix}_{stage}_metrics.json'
                    pool_path = root / 'pools' / f'v2_validation_{stage}.json'
                    cmd = [
                        sys.executable, '-u', '-B', '-m',
                        'brain_uav.scripts.train_v2_td3',
                        '--stage', stage,
                        '--init-checkpoint', str(parent_ckpt),
                        '--output', str(ckpt_path),
                        '--metrics-out', str(metrics_path),
                        '--validation-pool', str(pool_path),
                        '--model', model,
                        '--seed', str(seed),
                        '--device', device,
                        '--periodic-snapshot-interval-steps', '150000',
                    ]
                    wave_specs.append({
                        'key': key,
                        'model': model,
                        'seed': int(seed),
                        'stage': stage,
                        'cmd': cmd,
                        'stage_dir': stage_dir,
                        'ckpt_path': ckpt_path,
                        'metrics_path': metrics_path,
                    })

            if not wave_specs:
                continue

            wave_rcs = _run_wave(f'Wave-{stage}', wave_specs)

            # Collect this wave's results and promote the best winner per model
            for model in models:
                model_specs = [s for s in wave_specs if s['model'] == model]
                if not model_specs:
                    continue
                batch = f'{stage}-{model}'
                candidates: list[dict[str, Any]] = []
                for spec in model_specs:
                    key = spec['key']
                    rc = wave_rcs.get(key)
                    verified = (not use_mps) or (records.get(key, {}).get('mps_server') is not None)
                    row = _extract_single_stage_metrics_row(
                        spec['stage_dir'],
                        model=model,
                        seed=spec['seed'],
                        stage=stage,
                        metrics_path=spec['metrics_path'],
                        ckpt_path=spec['ckpt_path'],
                    )
                    if not verified:
                        row['passed'] = False
                        results[key] = 'TD3_MPS_UNVERIFIED'
                    elif rc == 0 and row['passed']:
                        results[key] = 'PASS'
                    elif rc == 1:
                        results[key] = f'NOT_PASSED_{stage}'
                    else:
                        results[key] = 'TD3_ERROR'
                    stage_rows.append(row)
                    candidates.append(row)

                winner_payload, manifest_entry = _select_batch_winner(
                    winners_dir=winners_dir,
                    stage=stage,
                    model=model,
                    candidates=candidates,
                )
                batches_manifest[batch] = manifest_entry
                if winner_payload is not None:
                    winners_info[batch] = winner_payload
                    active_parents[model] = root / winner_payload['checkpoint']
                    print(
                        f'[{time.strftime("%H:%M:%S")}] [PROMOTE] {batch} -> '
                        f'winner=seed{winner_payload["winner_seed"]} '
                        f'(goal={winner_payload["winner_goal_count"]}/100, '
                        f'avg_steps={winner_payload["winner_avg_goal_steps"]})',
                        flush=True,
                    )
                else:
                    active_parents[model] = None
                    print(f'[{time.strftime("%H:%M:%S")}] [NO_PASS] {batch} -> no formal pass.', flush=True)
            _save_status()
    finally:
        if session is not None and session.started:
            cleanup = session.finish()
            mps_info['cleanup'] = cleanup
            mps_info['stopped'] = bool(cleanup.get('stopped'))
            atomic_write_json(root / 'mps' / 'session.json', cleanup)
            if not mps_info['stopped']:
                raise RuntimeError(f'MPS shutdown unconfirmed: {cleanup.get("cleanup_error")}')
            print(f'[{time.strftime("%H:%M:%S")}] Private MPS safely stopped.', flush=True)
        for sig, handler in old_handlers.items():
            try:
                signal.signal(sig, handler)
            except (ValueError, OSError):
                pass

    # Build seed_rows summary table for reporting
    seed_rows: list[dict[str, Any]] = []
    for model in models:
        for seed in seeds:
            per_stage = {
                s: next((r for r in stage_rows if r['model'] == model and r['seed'] == int(seed) and r['stage'] == s), None)
                for s in stages
            }
            final_stage = stages[-1]
            final_row = per_stage.get(final_stage)
            final_key = f'{final_stage}_{model}_seed{seed}'
            seed_rows.append({
                'model': model,
                'seed': int(seed),
                'status': results.get(final_key, 'BLOCKED' if final_row is None else ('PASS' if final_row['passed'] else f'NOT_PASSED_{final_stage}')),
                'passed_curriculum': bool(final_row is not None and final_row['passed']),
                'failed_stage': None if (final_row is not None and final_row['passed']) else next(
                    (s for s in stages if per_stage[s] is None or not per_stage[s]['passed']), final_stage
                ),
                'completed_stages': sum(1 for s in stages if per_stage[s] is not None),
                **{f'{s}_goal_count': (per_stage[s]['goal_count'] if per_stage[s] is not None else None) for s in stages},
            })

    return {
        'processes': records,
        'results': results,
        'mps': mps_info,
        'drained': drain,
        'seed_rows': seed_rows,
        'stage_rows': stage_rows,
        'winners': winners_info,
        'batches_manifest': batches_manifest,
    }


def _extract_stage_row(td3_dir: Path, model: str, seed: int, entry: dict[str, Any]) -> dict[str, Any]:
    val = entry.get('validation_result') or {}
    stage = str(entry['stage'])
    ckpt_name = f'v2_{"snn_" if model == "snn" else ""}td3_{stage}.pt'
    ckpt_path = td3_dir / ckpt_name
    goal_count = val.get('goal_count')
    scenario_count = val.get('scenario_count', DEFAULT_SCENARIO_COUNT)
    goal_rate = (float(goal_count) / float(scenario_count)) if (goal_count is not None and scenario_count) else None
    return {
        'model': model,
        'seed': seed,
        'stage': stage,
        'passed': bool(entry.get('passed')),
        'steps': entry.get('steps'),
        'goal_count': goal_count,
        'scenario_count': scenario_count,
        'goal_rate': goal_rate,
        'avg_goal_steps': val.get('avg_goal_steps'),
        'avg_goal_return': val.get('avg_goal_return'),
        'collision_count': val.get('collision_count'),
        'ground_count': val.get('ground_count'),
        'boundary_count': val.get('boundary_count'),
        'timeout_count': val.get('timeout_count'),
        'checkpoint': str(ckpt_path) if ckpt_path.is_file() else None,
        'source_summary': f'runs/{td3_dir.name}/summary.json',
    }


def collect_and_select_winners(
    root: Path,
    *,
    models: Sequence[str],
    seeds: Sequence[int],
    stages: Sequence[str],
    run_results: dict[str, str],
) -> dict[str, Any]:
    """Collect per-seed/per-stage metrics and select per-(stage, model) winners."""

    runs_dir = root / 'runs'
    winners_dir = root / 'winners'
    winners_dir.mkdir(parents=True, exist_ok=True)

    seed_rows: list[dict[str, Any]] = []
    stage_rows: list[dict[str, Any]] = []
    candidates_by_batch: dict[str, list[dict[str, Any]]] = {
        f'{stage}-{model}': [] for stage in stages for model in models
    }

    for model in models:
        for seed in seeds:
            tag = f'{model}_seed{seed}'
            td3_dir = runs_dir / f'td3_{tag}'
            summary_path = td3_dir / 'summary.json'
            summary: dict[str, Any] = {}
            if summary_path.is_file():
                try:
                    summary = json.loads(summary_path.read_text(encoding='utf-8'))
                except (OSError, ValueError):
                    summary = {}
            stage_entries = summary.get('stages', []) if isinstance(summary.get('stages'), list) else []
            per_stage_goals: dict[str, int | None] = {s: None for s in stages}
            for entry in stage_entries:
                stage = entry.get('stage')
                if stage not in stages:
                    continue
                row = _extract_stage_row(td3_dir, model, int(seed), entry)
                stage_rows.append(row)
                per_stage_goals[stage] = row['goal_count']
                candidates_by_batch[f'{stage}-{model}'].append(row)

            seed_rows.append({
                'model': model,
                'seed': int(seed),
                'status': run_results.get(tag, 'UNKNOWN'),
                'passed_curriculum': bool(summary.get('passed') is True),
                'failed_stage': summary.get('failed_stage'),
                'completed_stages': len(stage_entries),
                **{f'{s}_goal_count': per_stage_goals[s] for s in stages},
            })

    batches_manifest: dict[str, Any] = {}
    winners_info: dict[str, dict[str, Any]] = {}

    for stage in stages:
        for model in models:
            batch = f'{stage}-{model}'
            cands = candidates_by_batch[batch]
            passed_cands = [c for c in cands if c['passed'] and c['checkpoint']]
            passed_cands.sort(
                key=lambda c: (
                    -(c['goal_count'] if c['goal_count'] is not None else -1),
                    (c['avg_goal_steps'] if c['avg_goal_steps'] is not None else 1e18),
                    int(c['seed']),
                )
            )
            selection_path = winners_dir / f'{batch}.selection.json'
            if passed_cands:
                winner = passed_cands[0]
                src_ckpt = Path(winner['checkpoint'])
                dst_ckpt = winners_dir / f'{batch}.pt'
                _link_or_copy(src_ckpt, dst_ckpt)
                ckpt_hash = file_sha256(dst_ckpt)
                selection_payload = {
                    'batch': batch,
                    'stage': stage,
                    'model': model,
                    'status': 'promoted',
                    'winner_seed': int(winner['seed']),
                    'winner_goal_count': winner['goal_count'],
                    'winner_goal_rate': winner['goal_rate'],
                    'winner_avg_goal_steps': winner['avg_goal_steps'],
                    'checkpoint': f'winners/{dst_ckpt.name}',
                    'checkpoint_sha256': ckpt_hash,
                    'source_checkpoint': f'runs/td3_{model}_seed{winner["seed"]}/{src_ckpt.name}',
                    'candidates': [
                        {
                            'seed': int(c['seed']),
                            'passed': bool(c['passed']),
                            'goal_count': c['goal_count'],
                            'avg_goal_steps': c['avg_goal_steps'],
                        }
                        for c in cands
                    ],
                }
                atomic_write_json(selection_path, selection_payload)
                sel_hash = file_sha256(selection_path)
                batches_manifest[batch] = {
                    'status': 'promoted',
                    'winner_seed': int(winner['seed']),
                    'selection': f'winners/{selection_path.name}',
                    'selection_sha256': sel_hash,
                    'checkpoint': f'winners/{dst_ckpt.name}',
                    'checkpoint_sha256': ckpt_hash,
                }
                winners_info[batch] = selection_payload
            else:
                selection_payload = {
                    'batch': batch,
                    'stage': stage,
                    'model': model,
                    'status': 'no_formal_pass',
                    'winner_seed': None,
                    'candidates': [
                        {
                            'seed': int(c['seed']),
                            'passed': bool(c['passed']),
                            'goal_count': c['goal_count'],
                            'avg_goal_steps': c['avg_goal_steps'],
                        }
                        for c in cands
                    ],
                }
                atomic_write_json(selection_path, selection_payload)
                sel_hash = file_sha256(selection_path)
                batches_manifest[batch] = {
                    'status': 'no_formal_pass',
                    'selection': f'winners/{selection_path.name}',
                    'selection_sha256': sel_hash,
                }

    return {
        'seed_rows': seed_rows,
        'stage_rows': stage_rows,
        'winners': winners_info,
        'batches_manifest': batches_manifest,
    }


def run_independent_evaluation(
    root: Path,
    *,
    models: Sequence[str],
    stages: Sequence[str],
    winners: dict[str, dict[str, Any]],
    pools_evidence: dict[str, Any],
    device: str,
) -> list[dict[str, Any]]:
    """Evaluate each model's final-stage winner on the disjoint independent test pools."""

    from brain_uav.scripts.diagnose_v2_policy import load_diagnostic_inputs

    ind_dir = root / 'independent'
    ind_dir.mkdir(parents=True, exist_ok=True)
    promotion_stage = stages[-1]
    rows: list[dict[str, Any]] = []

    for model in models:
        batch = f'{promotion_stage}-{model}'
        winner = winners.get(batch)
        if not winner:
            continue
        ckpt_path = root / winner['checkpoint']
        val_pool_path = root / pools_evidence['validation'][promotion_stage]['path']
        frozen = load_diagnostic_inputs(
            model=model,
            checkpoint=ckpt_path,
            validation_pool=val_pool_path,
            device=device,
        )
        for stage in stages:
            ind_pool_info = pools_evidence['independent'][stage]
            ind_pool = load_v2_validation_pool(root / ind_pool_info['path'], expected_level=stage)
            print(
                f'[INDEPENDENT] Evaluating {model.upper()} (seed{winner["winner_seed"]}) '
                f'on {stage} ({len(ind_pool.scenarios)} scenarios)...',
                flush=True,
            )
            eval_result = evaluate_v2_fixed_validation(
                frozen['actor'],
                ind_pool,
                frozen['rewards'],
                device=frozen['device'],
                cpu_deduplication=True,
            ).to_dict()
            out_json = ind_dir / f'{model}-{stage}.json'
            atomic_write_json(
                out_json,
                {
                    'model': model,
                    'stage': stage,
                    'winner_seed': winner['winner_seed'],
                    'checkpoint_sha256': winner['checkpoint_sha256'],
                    'pool': ind_pool_info,
                    'evaluation': eval_result,
                },
            )
            counts = eval_result.get('outcome_counts', {})
            scenario_count = int(eval_result.get('scenario_count', len(ind_pool.scenarios)))
            goal_count = int(counts.get('goal', 0))
            sc_list = eval_result.get('scenarios') if isinstance(eval_result.get('scenarios'), list) else []
            goal_steps = [float(s['episode_length']) for s in sc_list if s.get('outcome') == 'goal']
            goal_returns = [float(s['episode_return']) for s in sc_list if s.get('outcome') == 'goal']
            term_dists = [float(s['terminal_goal_distance']) for s in sc_list if 'terminal_goal_distance' in s]
            avg_goal_steps = eval_result.get('avg_goal_steps')
            if avg_goal_steps is None and goal_steps:
                avg_goal_steps = round(statistics.mean(goal_steps), 1)
            avg_goal_return = eval_result.get('avg_goal_return')
            if avg_goal_return is None and goal_returns:
                avg_goal_return = round(statistics.mean(goal_returns), 1)
            avg_range_km = round(avg_goal_steps * 2.5, 1) if avg_goal_steps is not None else None
            mean_term_dist_km = round(statistics.mean(term_dists), 1) if term_dists else None
            print(
                f'[INDEPENDENT] {model.upper()} {stage} -> {goal_count}/{scenario_count} '
                f'({(goal_count / scenario_count * 100.0) if scenario_count else 0.0:.1f}%) | '
                f'avg_T={avg_goal_steps}s | avg_range={avg_range_km}km | mean_term_d={mean_term_dist_km}km',
                flush=True,
            )
            rows.append({
                'model': model,
                'stage': stage,
                'winner_seed': winner['winner_seed'],
                'scenario_count': scenario_count,
                'goal_count': goal_count,
                'goal_rate': round(goal_count / scenario_count, 4) if scenario_count else 0.0,
                'collision_count': int(counts.get('collision', 0)),
                'ground_count': int(counts.get('ground', 0)),
                'boundary_count': int(counts.get('boundary', 0)),
                'timeout_count': int(counts.get('timeout', 0)),
                'avg_goal_steps': avg_goal_steps,
                'avg_range_km': avg_range_km,
                'mean_term_dist_km': mean_term_dist_km,
                'avg_goal_return': avg_goal_return,
                'report_file': f'independent/{out_json.name}',
            })

    if rows:
        csv_path = root / 'independent.csv'
        fieldnames = list(rows[0].keys())
        with csv_path.open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    return rows


def _mean_std(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    mean_val = statistics.mean(values)
    std_val = statistics.stdev(values) if len(values) >= 2 else 0.0
    return round(mean_val, 4), round(std_val, 4)


def generate_v3_reports(
    root: Path,
    *,
    plan: dict[str, Any],
    seed_rows: list[dict[str, Any]],
    stage_rows: list[dict[str, Any]],
    winners: dict[str, dict[str, Any]],
    independent_rows: list[dict[str, Any]],
    mps_info: dict[str, Any],
) -> dict[str, Any]:
    """Generate machine-readable CSV/JSON reports and a concise Chinese README.md."""

    report_dir = root / 'report'
    report_dir.mkdir(parents=True, exist_ok=True)

    models = plan['models']
    stages = plan['stages']
    model_summary_rows: list[dict[str, Any]] = []

    for model in models:
        m_seeds = [r for r in seed_rows if r['model'] == model]
        passed_full = sum(1 for r in m_seeds if r['passed_curriculum'])
        row: dict[str, Any] = {
            'model': model,
            'planned_seeds': len(plan['seeds']),
            'observed_seeds': len(m_seeds),
            'passed_curriculum_seeds': passed_full,
        }
        for stage in stages:
            s_rows = [
                r for r in stage_rows
                if r['model'] == model and r['stage'] == stage and r['goal_count'] is not None
            ]
            goals = [float(r['goal_count']) for r in s_rows]
            steps = [float(r['avg_goal_steps']) for r in s_rows if r['avg_goal_steps'] is not None]
            g_mean, g_std = _mean_std(goals)
            st_mean, st_std = _mean_std(steps)
            row[f'{stage}_n'] = len(goals)
            row[f'{stage}_goal_mean'] = g_mean
            row[f'{stage}_goal_std'] = g_std
            row[f'{stage}_avg_steps_mean'] = st_mean
            row[f'{stage}_avg_steps_std'] = st_std
        final_batch = f'{stages[-1]}-{model}'
        row['final_winner_seed'] = winners.get(final_batch, {}).get('winner_seed')
        model_summary_rows.append(row)

    def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
        if not rows:
            path.write_text('', encoding='utf-8')
            return
        with path.open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    _write_csv(report_dir / 'model_summary.csv', model_summary_rows)
    _write_csv(report_dir / 'seed_summary.csv', seed_rows)
    _write_csv(report_dir / 'stage_summary.csv', stage_rows)

    summary_payload = {
        'format': 'v3_pipeline_report',
        'format_version': 1,
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'plan': plan,
        'mps': mps_info,
        'model_summary': model_summary_rows,
        'seed_summary': seed_rows,
        'winners': winners,
        'independent_evaluation': independent_rows,
    }
    atomic_write_json(report_dir / 'summary.json', summary_payload)

    lines = [
        f'# V3 多种子训练与评估汇总报告 ({plan["run_label"]})',
        '',
        f'- 管线模式：`{plan.get("pipeline_mode", "independent")}`（`staged`=V2 波次晋级选优，`independent`=独立全链路）',
        f'- 场景预设：`ScenarioConfig.upgraded_preset()`（目标距离 `2400 km`，上限 `1500 s`，`12g` 物理约束）',
        f'- 模型与种子：`{", ".join(models)}` × `{plan["seeds"]}`，阶段：`{" → ".join(stages)}`',
        f'- 并发与 MPS：`max_workers={plan["max_workers"]}`，私有 MPS=`{mps_info.get("enabled")}`，安全关闭=`{mps_info.get("stopped")}`',
        '',
        '## 一、ANN vs SNN 多种子汇总（固定验证集，100 场景/阶段）',
        '',
        '| 模型 | 全通关种子 | Easy 目标数 (均值±标准差) | Medium 目标数 (均值±标准差) | Hard 目标数 (均值±标准差) | Hard 冠军种子 |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for r in model_summary_rows:
        def _fmt(stage_name: str) -> str:
            m = r.get(f'{stage_name}_goal_mean')
            s = r.get(f'{stage_name}_goal_std')
            n = r.get(f'{stage_name}_n', 0)
            return f'{m:.1f}±{s:.1f} (n={n})' if m is not None else '-'

        lines.append(
            f'| {r["model"].upper()} | {r["passed_curriculum_seeds"]}/{r["planned_seeds"]} | '
            f'{_fmt("easy")} | {_fmt("medium")} | {_fmt("hard")} | {r["final_winner_seed"] or "-"} |'
        )

    lines.extend([
        '',
        '## 二、逐种子结果明细',
        '',
        '| 模型 | Seed | 状态 | 全通关 | Easy | Medium | Hard |',
        '|---|---:|---|---|---:|---:|---:|',
    ])
    for r in seed_rows:
        lines.append(
            f'| {r["model"].upper()} | {r["seed"]} | `{r["status"]}` | '
            f'{"✅" if r["passed_curriculum"] else "❌"} | '
            f'{r.get("easy_goal_count", "-")} | {r.get("medium_goal_count", "-")} | {r.get("hard_goal_count", "-")} |'
        )

    if independent_rows:
        lines.extend([
            '',
            '## 三、独立盲测评估（Disjoint Independent Pools, 100 场景/阶段）',
            '',
            '| 模型 | 冠军 Seed | 评估阶段 | 成功数 | 成功率 | 平均飞行时间 | 平均航程 | 平均末端距目标 | 碰撞 | 触地 | 越界 | 超时 |',
            '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
        ])
        for r in independent_rows:
            avg_st = f'{r["avg_goal_steps"]:.1f}s' if r.get('avg_goal_steps') is not None else '-'
            avg_rg = f'{r["avg_range_km"]:.1f}km' if r.get('avg_range_km') is not None else '-'
            term_d = f'{r["mean_term_dist_km"]:.1f}km' if r.get('mean_term_dist_km') is not None else '-'
            lines.append(
                f'| {r["model"].upper()} | {r["winner_seed"]} | {r["stage"]} | '
                f'{r["goal_count"]}/{r["scenario_count"]} | {r["goal_rate"]*100:.1f}% | {avg_st} | {avg_rg} | {term_d} | '
                f'{r["collision_count"]} | {r["ground_count"]} | {r["boundary_count"]} | {r["timeout_count"]} |'
            )

    atomic_write_text(report_dir / 'README.md', '\n'.join(lines) + '\n')
    return summary_payload


def write_manifest_and_export(
    root: Path,
    *,
    plan: dict[str, Any],
    batches_manifest: dict[str, Any],
    status: str,
    mps_info: dict[str, Any],
    error: str | None = None,
) -> tuple[Path, Path]:
    """Write Archive-Audit-v1.0-compatible manifest.json and export split result/non-result directories."""

    artifact_sha256: dict[str, str] = {}
    for top_file in ('pools.json', 'independent.csv'):
        p = root / top_file
        if p.is_file():
            artifact_sha256[top_file] = file_sha256(p)

    for folder in ('runs', 'winners', 'pools', 'independent'):
        base = root / folder
        if not base.is_dir():
            continue
        for path in sorted(base.rglob('*')):
            if path.is_file():
                rel = path.relative_to(root).as_posix()
                artifact_sha256[rel] = file_sha256(path)

    manifest = {
        'plan': plan,
        'status': status,
        'batches': batches_manifest,
        'mps': mps_info,
        'artifact_sha256': artifact_sha256,
    }
    if error is not None:
        manifest['error'] = error
    atomic_write_json(root / 'manifest.json', manifest)

    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_dir = root / 'exports' / f'{stamp}--实验结果--{plan["run_label"]}'
    archive_dir = root / 'exports' / f'{stamp}--非实验结果--{plan["run_label"]}'
    results_dir.mkdir(parents=True, exist_ok=False)
    archive_dir.mkdir(parents=True, exist_ok=False)

    totals = {results_dir: [0, 0], archive_dir: [0, 0]}

    def _put(path: Path, dest_root: Path) -> None:
        target = dest_root / path.relative_to(root)
        _link_or_copy(path, target)
        totals[dest_root][0] += 1
        totals[dest_root][1] += path.stat().st_size

    for name in ('manifest.json', 'pools.json', 'independent.csv', 'status.json'):
        p = root / name
        if p.is_file():
            _put(p, results_dir)

    for folder, dest in (
        ('report', results_dir),
        ('independent', results_dir),
        ('pools', archive_dir),
        ('mps', archive_dir),
        ('logs', archive_dir),
    ):
        tree = root / folder
        if tree.is_dir():
            for path in sorted(tree.rglob('*')):
                if path.is_file():
                    _put(path, dest)

    runs_dir = root / 'runs'
    if runs_dir.is_dir():
        for path in sorted(runs_dir.rglob('*')):
            if path.is_file():
                _put(path, archive_dir if path.suffix == '.pt' else results_dir)

    winners_dir = root / 'winners'
    if winners_dir.is_dir():
        for path in sorted(winners_dir.glob('*.selection.json')):
            _put(path, results_dir)
        for path in sorted(winners_dir.glob('*.pt')):
            _put(path, archive_dir)
            if plan.get('export_winner_pt'):
                _put(path, results_dir)

    for dest_dir, (count, size_bytes) in totals.items():
        print(f'[EXPORT] {dest_dir} ({count} files, {size_bytes / 1_000_000:.2f} MB)', flush=True)

    return results_dir, archive_dir


def run_archive_self_audit(results_dir: Path, archive_dir: Path) -> dict[str, Any] | None:
    audit_script = REPO_ROOT / 'scripts' / 'audit_result_archive.py'
    if not audit_script.is_file():
        return None
    proc = subprocess.run(
        [sys.executable, '-B', '-X', 'utf8', str(audit_script), str(results_dir), '--companion', str(archive_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    payload: dict[str, Any] = {'exit_code': proc.returncode}
    try:
        payload['report'] = json.loads(proc.stdout)
    except ValueError:
        payload['stdout'] = proc.stdout
        payload['stderr'] = proc.stderr
    return payload


def _launch_in_tmux(args: argparse.Namespace, raw_argv: Sequence[str]) -> int:
    if shutil.which('tmux') is None:
        print('[ERROR] tmux not found on PATH.', file=sys.stderr)
        return 2
    session = args.tmux_session
    has = subprocess.run(['tmux', 'has-session', '-t', f'={session}'], capture_output=True)
    if has.returncode == 0:
        print(f'[ERROR] tmux session "{session}" already exists. Inspect with: tmux attach -t {session}', file=sys.stderr)
        return 1

    # Strip --tmux so the inner command executes directly
    filtered: list[str] = []
    skip_next = False
    for tok in raw_argv:
        if skip_next:
            skip_next = False
            continue
        if tok == '--tmux':
            continue
        if tok == '--tmux-session':
            skip_next = True
            continue
        if tok.startswith('--tmux-session='):
            continue
        filtered.append(tok)

    cmd_parts = [sys.executable, '-u', '-B', str(REPO_ROOT / 'scripts' / 'run_v3_pipeline.py'), *filtered]
    quoted = ' '.join(f"'{p}'" for p in cmd_parts)
    inner = f"cd '{REPO_ROOT}' && {quoted}; rc=$?; echo \"[V3 Pipeline exit=$rc]\"; read -r -p 'Press Enter to close... '"
    subprocess.run(['tmux', 'new-session', '-d', '-s', session, inner], check=True)
    print(f'[OK] Started tmux session: {session}')
    print(f'     Attach: tmux attach -t {session}   (detach: Ctrl+b then d)')
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description='Unified V3 ANN/SNN multi-seed training, MPS concurrency, evaluation, and split-export pipeline.'
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--plan', action='store_true', help='Print execution plan only (no writes).')
    mode.add_argument('--check', action='store_true', help='Run read-only preflight check (no writes).')
    mode.add_argument('--launch', action='store_true', help='Execute the full V3 training pipeline.')
    mode.add_argument('--finalize', action='store_true', help='Finalize an already-trained --root (winner selection, independent eval, report, split export, audit).')

    parser.add_argument('--mode', choices=('staged', 'independent'), default='staged',
                        help='staged: V2-style wave promotion (4 seeds -> pick winner -> next stage); independent: 4 full chains.')
    parser.add_argument('--root', type=Path, default=None, help='Output root directory for this run.')
    parser.add_argument('--run-label', type=str, default='v3_2400km_12g_staged', help='Label used for split export folders.')
    parser.add_argument('--expert-cluster', type=Path, default=DEFAULT_EXPERT_CLUSTER, help='Path to V3 expert_clusters directory.')
    parser.add_argument('--models', nargs='+', choices=('ann', 'snn'), default=list(DEFAULT_MODELS))
    parser.add_argument('--seeds', nargs='+', type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument('--start-stage', choices=ALL_STAGES, default='easy', help='Starting curriculum stage (staged mode).')
    parser.add_argument('--max-stage', choices=ALL_STAGES, default='hard')
    parser.add_argument('--bc-seed', type=int, default=7, help='BC initialization seed for staged mode (when --parent-* not set).')
    parser.add_argument('--parent-ann', type=Path, default=None, help='Optional existing parent checkpoint for ANN (BC or prior stage winner).')
    parser.add_argument('--parent-snn', type=Path, default=None, help='Optional existing parent checkpoint for SNN (BC or prior stage winner).')
    parser.add_argument('--max-workers', type=int, default=8, help='Max concurrent BC/TD3 jobs (default: 8).')
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--mps', action=argparse.BooleanOptionalAction, default=True, help='Use private NVIDIA MPS service (default: on).')
    parser.add_argument('--allow-busy-gpu', action='store_true', help='Skip GPU-idle preflight check.')
    parser.add_argument('--validation-seed', type=int, default=VALIDATION_SEED)
    parser.add_argument('--independent-seed', type=int, default=INDEPENDENT_SEED)
    parser.add_argument('--scenario-count', type=int, default=DEFAULT_SCENARIO_COUNT)
    parser.add_argument('--eval-independent', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--export-winner-pt', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--tmux', action='store_true', help='Launch inside a detached tmux session.')
    parser.add_argument('--tmux-session', type=str, default=DEFAULT_TMUX_SESSION)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(raw_argv)

    if args.root is None:
        args.root = _default_run_root(args.run_label)
    elif not args.root.is_absolute():
        args.root = REPO_ROOT / args.root

    if not args.check and not args.launch and not args.finalize:
        print(json.dumps(build_plan(args), ensure_ascii=False, indent=2))
        return 0

    if args.check:
        report = run_preflight_check(args)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report['ok'] else 1

    if args.finalize:
        root = args.root
        if not root.is_dir():
            print(f'[ERROR] Finalize root does not exist: {root}', file=sys.stderr)
            return 2
        plan = build_plan(args)
        stages = _resolve_stages(args.max_stage)
        pools_evidence = json.loads((root / 'pools.json').read_text(encoding='utf-8'))
        status_path = root / 'status.json'
        status_data = json.loads(status_path.read_text(encoding='utf-8')) if status_path.is_file() else {}
        run_results = status_data.get('results', {})
        mps_session_path = root / 'mps' / 'session.json'
        mps_cleanup = json.loads(mps_session_path.read_text(encoding='utf-8')) if mps_session_path.is_file() else {}
        mps_info = {
            'enabled': bool(status_data.get('use_mps', args.mps)),
            'stopped': bool(mps_cleanup.get('stopped', True)),
            'cleanup': mps_cleanup,
        }
        selection = collect_and_select_winners(
            root,
            models=args.models,
            seeds=args.seeds,
            stages=stages,
            run_results=run_results,
        )
        independent_rows: list[dict[str, Any]] = []
        if args.eval_independent and selection['winners']:
            independent_rows = run_independent_evaluation(
                root,
                models=args.models,
                stages=stages,
                winners=selection['winners'],
                pools_evidence=pools_evidence,
                device=args.device,
            )
        generate_v3_reports(
            root,
            plan=plan,
            seed_rows=selection['seed_rows'],
            stage_rows=selection['stage_rows'],
            winners=selection['winners'],
            independent_rows=independent_rows,
            mps_info=mps_info,
        )
        results_dir, archive_dir = write_manifest_and_export(
            root,
            plan=plan,
            batches_manifest=selection['batches_manifest'],
            status='completed',
            mps_info=mps_info,
        )
        audit_out = run_archive_self_audit(results_dir, archive_dir)
        if audit_out is not None:
            atomic_write_json(results_dir / 'report' / 'archive_audit.json', audit_out)
            print(f'[AUDIT] Archive Audit v1.0 exit_code={audit_out["exit_code"]}', flush=True)
        passed_cnt = sum(1 for v in run_results.values() if v == 'PASS')
        print(f'[V3 Pipeline] Finalized: {passed_cnt}/{len(plan["jobs"])} PASS | results={results_dir}', flush=True)
        return 0

    # --launch
    check = run_preflight_check(args)
    if not check['ok']:
        print(json.dumps(check, ensure_ascii=False, indent=2), file=sys.stderr)
        return 1

    if args.tmux:
        return _launch_in_tmux(args, raw_argv)

    plan = build_plan(args)
    root = args.root
    root.mkdir(parents=True, exist_ok=False)
    stages = _resolve_stages(args.max_stage, args.start_stage)
    pool_stages = _resolve_stages(args.max_stage, 'easy')
    expert_dir = _resolve_expert_cluster(args.expert_cluster)
    cluster = load_v2_bc_trajectory_cluster(expert_dir)
    scenario_cfg = ScenarioConfig.upgraded_preset()

    print(f'[V3 Pipeline] Mode={args.mode} | Root: {root}', flush=True)
    pools_evidence = prepare_v3_pools(
        root,
        scenario_config=scenario_cfg,
        stages=pool_stages,
        validation_seed=args.validation_seed,
        independent_seed=args.independent_seed,
        scenario_count=args.scenario_count,
        uav_collision_radius=float(cluster.uav_collision_radius),
        seed_pool_search_root=expert_dir.parent,
        include_independent=bool(args.eval_independent),
    )

    if args.mode == 'staged':
        parent_ckpts: dict[str, Path | None] = {}
        for m in args.models:
            p_arg = getattr(args, f'parent_{m}', None)
            parent_ckpts[m] = (p_arg if p_arg.is_absolute() else (REPO_ROOT / p_arg)) if p_arg is not None else None
        exec_info = _run_staged_promotion_jobs(
            root=root,
            expert_cluster=expert_dir,
            models=args.models,
            seeds=args.seeds,
            stages=stages,
            bc_seed=args.bc_seed,
            parent_checkpoints=parent_ckpts,
            device=args.device,
            max_workers=args.max_workers,
            use_mps=bool(args.mps),
        )
        selection = {
            'seed_rows': exec_info['seed_rows'],
            'stage_rows': exec_info['stage_rows'],
            'winners': exec_info['winners'],
            'batches_manifest': exec_info['batches_manifest'],
        }
    else:
        exec_info = _run_concurrent_jobs(
            root=root,
            expert_cluster=expert_dir,
            models=args.models,
            seeds=args.seeds,
            max_stage=args.max_stage,
            validation_seed=args.validation_seed,
            device=args.device,
            max_workers=args.max_workers,
            use_mps=bool(args.mps),
        )
        selection = collect_and_select_winners(
            root,
            models=args.models,
            seeds=args.seeds,
            stages=stages,
            run_results=exec_info['results'],
        )

    independent_rows: list[dict[str, Any]] = []
    if args.eval_independent and selection['winners']:
        independent_rows = run_independent_evaluation(
            root,
            models=args.models,
            stages=pool_stages,
            winners=selection['winners'],
            pools_evidence=pools_evidence,
            device=args.device,
        )

    generate_v3_reports(
        root,
        plan=plan,
        seed_rows=selection['seed_rows'],
        stage_rows=selection['stage_rows'],
        winners=selection['winners'],
        independent_rows=independent_rows,
        mps_info=exec_info['mps'],
    )

    final_stage = stages[-1]
    all_models_promoted = all(f'{final_stage}-{m}' in selection['winners'] for m in args.models)
    final_status = 'incomplete' if exec_info['drained'] else 'completed'
    results_dir, archive_dir = write_manifest_and_export(
        root,
        plan=plan,
        batches_manifest=selection['batches_manifest'],
        status=final_status,
        mps_info=exec_info['mps'],
        error='Interrupted by signal' if exec_info['drained'] else None,
    )

    audit_out = run_archive_self_audit(results_dir, archive_dir)
    if audit_out is not None:
        atomic_write_json(results_dir / 'report' / 'archive_audit.json', audit_out)
        print(f'[AUDIT] Archive Audit v1.0 exit_code={audit_out["exit_code"]}', flush=True)

    promoted_list = [m for m in args.models if f'{final_stage}-{m}' in selection['winners']]
    print(
        f'[V3 Pipeline] Completed ({args.mode}): final winners={promoted_list}/{list(args.models)} '
        f'| results={results_dir}',
        flush=True,
    )
    return 0 if all_models_promoted and not exec_info['drained'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
