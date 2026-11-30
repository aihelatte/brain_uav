"""Run configurable V2 formal batches with light trajectory archives and reports."""

import argparse
from copy import copy
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sys
from uuid import uuid4

from brain_uav.scripts import run_v2_formal_course as course
from brain_uav.scripts.build_v2_report import build_report
from brain_uav.trainers.v2_online_research import atomic_json
from brain_uav.trainers.v2_reporting import V2_TRAJECTORY_ARCHIVE_MODES
from brain_uav.v2_curriculum import V2_TD3_STAGES


batch_runner = course.batch_runner


def _selection(value, allowed):
    fields = [item.strip() for item in value.split(',')]
    if len(set(fields)) != len(fields) or not set(fields).issubset(allowed):
        raise argparse.ArgumentTypeError(f'Choose distinct values from {", ".join(allowed)}.')
    return [item for item in allowed if item in fields]


def _positive(value):
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError('Expected a positive integer.') from exc
    if number <= 0:
        raise argparse.ArgumentTypeError('Expected a positive integer.')
    return number


def _seeds(value):
    seeds = [_positive(item) for item in value.split(',')]
    if len(set(seeds)) != len(seeds):
        raise argparse.ArgumentTypeError('Training seeds must be distinct.')
    return seeds


def _waves(args, stage, models):
    queue = [(model, seed) for model in models for seed in args.seeds]
    for offset in range(0, len(queue), args.max_workers):
        groups = {}
        for model, seed in queue[offset:offset + args.max_workers]:
            groups.setdefault(model, []).append(seed)
        mixed = len(groups) > 1
        name = 'mixed' if mixed else next(iter(groups))
        settings = dict(seeds=groups if mixed else groups[name], max_steps=args.max_steps,
                        trajectory_archive=args.trajectory_archive, device=args.device)
        yield f'{stage}-{name}', settings


def _plan(args):
    batches = {}
    waves = {}
    for stage in args.stages:
        waves[stage] = []
        for batch, settings in _waves(args, stage, args.models):
            jobs = batch_runner.jobs(course.EXPERIMENT, batch, course_profile='500k', pipeline=settings)
            waves[stage].append([job['id'] for job in jobs])
            for model in dict.fromkeys(job['model'] for job in jobs):
                batches.setdefault(f'{stage}-{model}', []).append([
                    course.resolve_course_job(job, course_profile='500k', pipeline=settings)[0]
                    for job in jobs if job['model'] == model])
    return dict(format='v2_training_pipeline', models=args.models, stages=args.stages, seeds=args.seeds,
                max_steps=args.max_steps, device=args.device, trajectory_archive=args.trajectory_archive,
                eval_independent=args.eval_independent, batches=batches, waves=waves, max_workers=args.max_workers,
                run_label=args.run_label, export_winner_pt=args.export_winner_pt,
                parents={model: str(path) for model, path in args.parents.items()})


def _run_cpu(args, evidence):
    args.root.mkdir(parents=True, exist_ok=False)
    atomic_json(args.root / 'manifest.json', dict(plan=batch_runner.plan(args), inputs=evidence,
                                                 gate_evidence=None, batch_id=uuid4().hex))
    job, = batch_runner.batch_jobs(args)
    worker = copy(args)
    worker.mode, worker.job = 'worker', job['id']
    batch_runner.worker(worker)
    directory = args.root / job['id']
    atomic_json(directory / 'process.json', dict(pid=os.getpid(), exit_code=0))
    atomic_json(args.root / 'batch_summary.json', dict(execution_completed=True,
        formal_passed={job['id']: course.read_json(directory / 'worker_summary.json')['formal_passed']}))


def _link_or_copy(source, target):
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def _export_results(args):
    root = args.root
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results, archive = [root / 'exports' / f'{stamp}--{kind}--{args.run_label}'
                        for kind in ('实验结果', '非实验结果')]
    totals = {}
    for directory in (results, archive):
        directory.mkdir(parents=True, exist_ok=False)
        totals[directory] = [0, 0]

    def link(path, directory):
        target = directory / path.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        _link_or_copy(path, target)
        totals[directory][0] += 1
        totals[directory][1] += path.stat().st_size

    for name in ('manifest.json', 'pools.json', 'independent.csv'):
        if (root / name).is_file():
            link(root / name, results)
    for name, directory in (('report', results), ('independent', results),
                            ('.batches', archive), ('pools', archive)):
        tree = root / name
        if tree.is_dir():
            (directory / name).mkdir()
            for path in tree.rglob('*'):
                if path.is_dir():
                    (directory / path.relative_to(root)).mkdir(parents=True, exist_ok=True)
                elif path.is_file():
                    link(path, directory)
    for path in (root / 'runs').rglob('*'):
        if path.is_file():
            link(path, archive if path.suffix == '.pt' else results)
    for path in (root / 'winners').glob('*.selection.json'):
        link(path, results)
    for path in (root / 'winners').glob('*.pt'):
        link(path, archive)
        if args.export_winner_pt:
            link(path, results)
    for directory, (count, size) in totals.items():
        print(f'{directory}  ({count} files, {size / 1_000_000:.2f} MB)', flush=True)


def _publish_seed(source, target):
    target.mkdir(parents=True, exist_ok=False)
    for item in source.iterdir():
        if item.name == 'metrics_reports':
            for entry in item.iterdir():
                dest = target / entry.name
                if entry.is_dir():
                    shutil.copytree(entry, dest, copy_function=_link_or_copy)
                else:
                    _link_or_copy(entry, dest)
        elif item.is_dir():
            shutil.copytree(item, target / item.name, copy_function=_link_or_copy)
        else:
            _link_or_copy(item, target / item.name)


def _run_stage(args, stage, pool_info, pool, parents):
    candidates = {model: [] for model in parents}
    for index, (batch, settings) in enumerate(_waves(args, stage, parents), 1):
        chunk = args.root / '.batches' / batch / f'part-{index:06d}'
        model = batch.split('-')[1]
        parent = parents.get(model)
        training = course.batch_args(args, batch, chunk / 'train', pool_info, parent,
                                     gate_report=chunk / 'gate' if args.device == 'cuda' else None)
        training.pipeline = settings
        if model == 'mixed' and stage != 'easy':
            for name, source in parents.items():
                setattr(training, f'parent_{name}', Path(source['checkpoint']))
                setattr(training, f'parent_{name}_sha256', source['checkpoint_sha256'])
        evidence = batch_runner.inputs(training)
        if args.device == 'cuda':
            gate = copy(training)
            gate.root, gate.gate_only, gate.gate_report = chunk / 'gate', True, None
            batch_runner.launch(gate)
            batch_runner.launch(training)
        else:
            _run_cpu(training, evidence)
        for record in course.collect_batch(training, pool, evidence):
            source = Path(record['checkpoint']).parent
            target = args.root / 'runs' / f"{stage}-{record['model']}" / f"seed{record['seed']}"
            _publish_seed(source, target)
            candidates[record['model']].append(dict(record, checkpoint=str(target / Path(record['checkpoint']).name),
                                   terminal_evaluation=str(target / 'terminal_evaluation.json')))
    return {model: _select(args, f'{stage}-{model}', records) for model, records in candidates.items()}


def _select(args, batch, candidates):
    winner = course.select_winner(candidates, seeds=args.seeds)
    selection = args.root / 'winners' / f'{batch}.selection.json'
    if winner is not None:
        checkpoint = args.root / 'winners' / f'{batch}.pt'
        course.seal_copy(Path(winner['checkpoint']), checkpoint, winner['checkpoint_sha256'])
        winner = dict(winner, candidate_checkpoint=winner['checkpoint'], checkpoint=str(checkpoint))
    course.seal_json(selection, dict(candidates=candidates, winner=winner,
                                    status='promoted' if winner else 'no_formal_pass'))
    return winner


def _artifact_hashes(root):
    hashes = {}
    for name in ('pools.json', 'independent.csv'):
        path = root / name
        if path.is_file():
            hashes[name] = batch_runner.file_hash(path)
    for name in ('runs', 'winners', 'pools', 'independent'):
        for path in sorted((root / name).rglob('*')):
            if path.is_file():
                with path.open('rb') as stream:
                    digest = sha256()
                    for block in iter(lambda: stream.read(1024 * 1024), b''):
                        digest.update(block)
                    hashes[path.relative_to(root).as_posix()] = digest.hexdigest()
    return hashes


def run_pipeline(args, plan):
    if args.device == 'cuda' and Path(sys.executable).resolve() != Path(course.provenance.PYTHON).resolve():
        raise ValueError('Use the declared server Python for CUDA batches.')
    identity = batch_runner.identity(course.EXPERIMENT)
    if course.read_json(args.source_manifest)['sha256'] != identity['sha256']:
        raise ValueError('Actual source files differ from the reviewed pipeline manifest.')
    external = {model: dict(checkpoint=str(path), checkpoint_sha256=batch_runner.file_hash(path))
                for model, path in args.parents.items()}
    for stage in args.stages:
        if stage != 'easy' and course.PREDECESSOR[stage] not in args.stages:
            for model, parent in external.items():
                course.parent_steps(stage, model, parent['checkpoint'], parent['checkpoint_sha256'],
                                    {'parent': parent['checkpoint_sha256']}, course_profile='500k',
                                    pipeline=next(_waves(args, stage, [model]))[1])
    args.root.mkdir(parents=True, exist_ok=False)
    (args.root / 'runs').mkdir()
    (args.root / 'winners').mkdir()
    manifest = dict(plan=plan, source=identity, source_manifest_sha256=batch_runner.file_hash(args.source_manifest),
                    external_parents=external, status='running', batches={})
    manifest_path = args.root / 'manifest.json'
    atomic_json(manifest_path, manifest)
    try:
        evidence, pools = course.prepare_pools(args.root, args.validation_pool_dir)
        manifest['pools'] = evidence
        winners = {}
        for stage in args.stages:
            previous = course.PREDECESSOR.get(stage)
            parents = {}
            for model in args.models:
                batch = f'{stage}-{model}'
                parent = None
                if previous in args.stages:
                    parent = winners.get(f'{previous}-{model}')
                    if parent is None:
                        manifest['batches'][batch] = dict(status='blocked_by_no_formal_pass')
                        continue
                elif previous is not None:
                    parent = external[model]
                parents[model] = parent
            for model, winner in _run_stage(args, stage, evidence['validation'][stage], pools['validation'][stage], parents).items():
                batch = f'{stage}-{model}'
                if winner is not None:
                    winners[batch] = winner
                selection = args.root / 'winners' / f'{batch}.selection.json'
                manifest['batches'][batch] = dict(status='promoted' if winner else 'no_formal_pass',
                    selection=str(selection), selection_sha256=batch_runner.file_hash(selection))
            atomic_json(manifest_path, manifest)
            build_report(args.root)
        manifest['independent_evaluations'] = 0
        if args.eval_independent and len(winners) == len(plan['batches']):
            final = args.stages[-1]
            rows = course.evaluate_winners(
                args.root, {model: winners[f'{final}-{model}'] for model in args.models}, evidence, pools,
                promotion_stage=final, device=args.device,
            )
            course.write_table(args.root / 'independent.csv',
                ('model', 'stage', 'winner_seed', *course.OUTCOMES, 'scenarios'), rows)
            manifest['independent_evaluations'] = sum(sum(row[key] for key in course.OUTCOMES) for row in rows)
        manifest.update(status='completed', artifact_sha256=_artifact_hashes(args.root))
    except BaseException as exc:
        manifest.update(status='incomplete', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        atomic_json(manifest_path, manifest)
        if manifest.get('batches'):
            _export_results(args)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', type=lambda value: _selection(value, course.MODELS), required=True)
    parser.add_argument('--stages', type=lambda value: _selection(value, V2_TD3_STAGES), required=True)
    parser.add_argument('--seeds', type=_seeds, required=True)
    parser.add_argument('--max-steps', type=_positive, default=course.COURSE_MAX_STEPS)
    parser.add_argument('--parent-ann', type=Path)
    parser.add_argument('--parent-snn', type=Path)
    parser.add_argument('--trajectory-archive', choices=V2_TRAJECTORY_ARCHIVE_MODES, default='full')
    parser.add_argument('--eval-independent', action='store_true')
    parser.add_argument('--output-root', dest='root', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--max-workers', type=int, choices=range(1,9), default=8)
    parser.add_argument('--run-label')
    parser.add_argument('--export-winner-pt', action='store_true')
    parser.add_argument('--input-root', type=Path, default=Path('/home/zj/projects/my_project'))
    parser.add_argument('--validation-pool-dir', type=Path)
    parser.add_argument('--source-manifest', type=Path, default=course.HARD_ANN_ACC_SOURCE_MANIFEST)
    parser.add_argument('--plan', action='store_true', help='Print all jobs without writing files or running training.')
    args = parser.parse_args(argv)
    if args.device == 'cpu':
        args.max_workers = 1
    if args.run_label is None:
        args.run_label = f"{'-'.join(args.models)}_{'-'.join(args.stages)}_{args.max_workers}w"
    elif not args.run_label.strip() or any(part in args.run_label for part in ('/', '\\', '..')):
        parser.error('--run-label must be nonblank and cannot contain path separators or "..".')
    args.root = args.root.resolve()
    args.input_root = args.input_root.resolve()
    args.source_manifest = args.source_manifest.resolve()
    args.validation_pool_dir = (args.validation_pool_dir or args.input_root / course.provenance.POOL.parent).resolve()
    args.timeout, args.gate_timeout = 1800., 300.
    args.parents = {model: path.resolve() for model in course.MODELS
                    if (path := getattr(args, f'parent_{model}')) is not None}
    needs_parent = any(stage != 'easy' and course.PREDECESSOR[stage] not in args.stages for stage in args.stages)
    if set(args.parents) != (set(args.models) if needs_parent else set()):
        parser.error('Supply one --parent-<model> per selected model exactly when its predecessor stage is skipped.')
    plan = _plan(args)
    if args.plan:
        print(json.dumps(plan, indent=2))
    else:
        print(f'Total result directory: {args.root}', flush=True)
        run_pipeline(args, plan)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
