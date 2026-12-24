"""Unit tests for the unified V3 multi-seed training, MPS, and split-export pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from brain_uav.config import ScenarioConfig
from brain_uav.scripts import run_v3_pipeline as v3


class _FakeProc:
    _next_pid = 50000

    def __init__(self, rc: int = 0, ticks_before_exit: int = 1):
        _FakeProc._next_pid += 1
        self.pid = _FakeProc._next_pid
        self._rc = rc
        self._ticks = ticks_before_exit

    def poll(self):
        if self._ticks > 0:
            self._ticks -= 1
            return None
        return self._rc

    def wait(self):
        self._ticks = 0
        return self._rc


class _FakeMPSSession:
    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / 'logs').mkdir(exist_ok=True)
        self.pipe = self.root / 'pipe'
        self.pipe.mkdir(exist_ok=True)
        self.started = False
        self.stopped = False
        self.daemon_pid = 99999
        self.owned: dict[int, Any] = {}

    def start(self):
        self.started = True

    def register(self, processes: dict[str, Any]):
        for proc in processes.values():
            self.owned[proc.pid] = proc

    def clients(self) -> dict[int, int]:
        return {pid: 88888 for pid, proc in self.owned.items() if proc._ticks > 0}

    def finish(self) -> dict[str, Any]:
        self.stopped = True
        return {'stopped': True, 'daemon_pid': self.daemon_pid}


class TestV3Pipeline(unittest.TestCase):
    def test_plan_mode_has_zero_writes_and_eight_jobs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'v3_plan_out'
            args = v3.build_parser().parse_args(['--plan', '--root', str(root)])
            plan = v3.build_plan(args)
            self.assertFalse(root.exists())
            self.assertEqual(plan['format'], 'v2_training_pipeline')
            self.assertEqual(plan['pipeline_generation'], 'v3')
            self.assertEqual(plan['pipeline_mode'], 'staged')
            self.assertEqual(plan['models'], ['ann', 'snn'])
            self.assertEqual(plan['seeds'], [7, 11, 23, 41])
            self.assertEqual(len(plan['jobs']), 24)
            self.assertEqual(plan['scenario_config']['target_distance'], 2400.0)
            self.assertEqual(plan['scenario_config']['max_normal_overload_g'], 12.0)

            args_ind = v3.build_parser().parse_args(['--plan', '--mode', 'independent', '--root', str(root)])
            plan_ind = v3.build_plan(args_ind)
            self.assertEqual(plan_ind['pipeline_mode'], 'independent')
            self.assertEqual(len(plan_ind['jobs']), 8)

    def test_preflight_check_blocks_busy_gpu_and_missing_expert(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'v3_check_out'
            args = v3.build_parser().parse_args([
                '--check',
                '--root', str(root),
                '--expert-cluster', str(Path(tmp) / 'missing_expert'),
                '--models', 'ann',
                '--device', 'cpu',
                '--no-mps',
            ])
            report = v3.run_preflight_check(
                args,
                check_gpu_idle=lambda: [12345],
                check_mps_running=lambda: [],
            )
            self.assertFalse(report['ok'])
            self.assertTrue(any('Missing expert cluster manifest' in e for e in report['errors']))
            self.assertFalse(root.exists())

    def test_end_to_end_mocked_8way_mps_winner_report_export_and_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'v3_run'
            root.mkdir()
            expert_dir = Path(tmp) / 'expert'
            expert_dir.mkdir()
            (root / 'pools').mkdir()
            (root / 'pools' / 'v2_validation_easy.json').write_text('{"stage":"easy"}\n', encoding='utf-8')
            (root / 'pools' / 'v2_validation_hard.json').write_text('{"stage":"hard"}\n', encoding='utf-8')
            v3.atomic_write_json(root / 'pools.json', {'validation_seed': 20260904})

            goal_scores = {
                ('ann', 7): (96, 1080.0),
                ('ann', 11): (98, 1040.0),
                ('ann', 23): (95, 1100.0),
                ('ann', 41): (98, 1060.0),
                ('snn', 7): (95, 1090.0),
                ('snn', 11): (97, 1050.0),
                ('snn', 23): (94, 1120.0),
                ('snn', 41): (99, 1030.0),
            }

            sessions: list[_FakeMPSSession] = []

            def fake_session_factory(mps_root: Path) -> _FakeMPSSession:
                s = _FakeMPSSession(mps_root)
                sessions.append(s)
                return s

            def fake_popen(cmd, **_kwargs):
                model = cmd[cmd.index('--model') + 1]
                seed = int(cmd[cmd.index('--seed') + 1])
                if 'brain_uav.scripts.train_v2_bc' in cmd:
                    out_dir = Path(cmd[cmd.index('--output-dir') + 1])
                    out_dir.mkdir(parents=True, exist_ok=True)
                    (out_dir / f'bc_v2_{model}_best.pt').write_bytes(f'bc-{model}-{seed}'.encode())
                    return _FakeProc(rc=0, ticks_before_exit=2)

                out_dir = Path(cmd[cmd.index('--output-root') + 1])
                out_dir.mkdir(parents=True, exist_ok=True)
                hard_goals, hard_steps = goal_scores[(model, seed)]
                prefix = 'v2_snn_td3' if model == 'snn' else 'v2_td3'
                (out_dir / f'{prefix}_easy.pt').write_bytes(f'easy-{model}-{seed}'.encode())
                (out_dir / f'{prefix}_hard.pt').write_bytes(f'hard-{model}-{seed}'.encode())
                summary = {
                    'model_type': model,
                    'seed': seed,
                    'passed': True,
                    'failed_stage': None,
                    'stages': [
                        {
                            'stage': 'easy',
                            'passed': True,
                            'steps': 400000,
                            'validation_result': {
                                'goal_count': 99,
                                'scenario_count': 100,
                                'avg_goal_steps': 750.0,
                                'avg_goal_return': 120.0,
                                'collision_count': 1,
                                'ground_count': 0,
                                'boundary_count': 0,
                                'timeout_count': 0,
                            },
                        },
                        {
                            'stage': 'hard',
                            'passed': True,
                            'steps': 600000,
                            'validation_result': {
                                'goal_count': hard_goals,
                                'scenario_count': 100,
                                'avg_goal_steps': hard_steps,
                                'avg_goal_return': 110.0,
                                'collision_count': 100 - hard_goals,
                                'ground_count': 0,
                                'boundary_count': 0,
                                'timeout_count': 0,
                            },
                        },
                    ],
                }
                v3.atomic_write_json(out_dir / 'summary.json', summary)
                return _FakeProc(rc=0, ticks_before_exit=2)

            exec_info = v3._run_concurrent_jobs(
                root=root,
                expert_cluster=expert_dir,
                models=('ann', 'snn'),
                seeds=(7, 11, 23, 41),
                max_stage='hard',
                validation_seed=20260904,
                device='cuda',
                max_workers=8,
                use_mps=True,
                session_factory=fake_session_factory,
                popen_factory=fake_popen,
                poll_interval_s=0.0,
            )

            self.assertEqual(len(sessions), 1)
            self.assertTrue(sessions[0].started)
            self.assertTrue(sessions[0].stopped)
            self.assertEqual(len(exec_info['results']), 8)
            self.assertTrue(all(v == 'PASS' for v in exec_info['results'].values()))
            self.assertTrue(all(rec['mps_server'] == 88888 for rec in exec_info['processes'].values()))

            selection = v3.collect_and_select_winners(
                root,
                models=('ann', 'snn'),
                seeds=(7, 11, 23, 41),
                stages=('easy', 'hard'),
                run_results=exec_info['results'],
            )
            # ANN tie at 98 goals broken by lower avg_goal_steps (seed 11: 1040 vs seed 41: 1060)
            self.assertEqual(selection['winners']['hard-ann']['winner_seed'], 11)
            # SNN highest goal_count is seed 41 (99)
            self.assertEqual(selection['winners']['hard-snn']['winner_seed'], 41)

            args = v3.build_parser().parse_args([
                '--plan',
                '--root', str(root),
                '--run-label', 'unit_test_v3',
                '--export-winner-pt',
            ])
            plan = v3.build_plan(args)
            plan['stages'] = ['easy', 'hard']

            v3.generate_v3_reports(
                root,
                plan=plan,
                seed_rows=selection['seed_rows'],
                stage_rows=selection['stage_rows'],
                winners=selection['winners'],
                independent_rows=[],
                mps_info=exec_info['mps'],
            )
            self.assertTrue((root / 'report' / 'README.md').is_file())
            self.assertTrue((root / 'report' / 'model_summary.csv').is_file())
            self.assertTrue((root / 'report' / 'seed_summary.csv').is_file())

            results_dir, archive_dir = v3.write_manifest_and_export(
                root,
                plan=plan,
                batches_manifest=selection['batches_manifest'],
                status='completed',
                mps_info=exec_info['mps'],
            )
            self.assertIn('--实验结果--unit_test_v3', results_dir.name)
            self.assertIn('--非实验结果--unit_test_v3', archive_dir.name)
            self.assertTrue((results_dir / 'winners' / 'hard-ann.pt').is_file())
            self.assertTrue((archive_dir / 'winners' / 'hard-ann.pt').is_file())
            self.assertFalse((results_dir / 'runs' / 'td3_ann_seed7' / 'v2_td3_hard.pt').exists())
            self.assertTrue((archive_dir / 'runs' / 'td3_ann_seed7' / 'v2_td3_hard.pt').is_file())

            # Verify full compatibility with frozen Archive Audit v1.0
            audit_out = v3.run_archive_self_audit(results_dir, archive_dir)
            self.assertIsNotNone(audit_out)
            self.assertEqual(audit_out['exit_code'], 0, msg=str(audit_out))
            self.assertEqual(audit_out['report']['archive_status'], 'checked')
            self.assertTrue(audit_out['report']['all_listed_files_verified'])

    def test_prepare_v3_pools_real_generation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'v3_pools_real'
            root.mkdir()
            evidence = v3.prepare_v3_pools(
                root,
                scenario_config=ScenarioConfig.upgraded_preset(),
                stages=('easy', 'medium', 'hard'),
                validation_seed=20260904,
                independent_seed=20261121,
                scenario_count=2,
                uav_collision_radius=0.0,
                include_independent=True,
            )
            self.assertEqual(set(evidence['validation'].keys()), {'easy', 'medium', 'hard'})
            self.assertEqual(set(evidence['independent'].keys()), {'easy', 'medium', 'hard'})
            self.assertTrue((root / 'pools.json').is_file())
            for stage in ('easy', 'medium', 'hard'):
                self.assertEqual(evidence['validation'][stage]['scenario_count'], 2)
                self.assertEqual(evidence['independent'][stage]['scenario_count'], 2)

    def test_staged_promotion_waves_promote_winners_and_pass_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'v3_staged'
            root.mkdir()
            expert_dir = Path(tmp) / 'expert'
            expert_dir.mkdir()
            (root / 'pools').mkdir()
            for st in ('easy', 'medium', 'hard'):
                (root / 'pools' / f'v2_validation_{st}.json').write_text(f'{{"stage":"{st}"}}\n', encoding='utf-8')
            v3.atomic_write_json(root / 'pools.json', {'validation_seed': 20260904})

            sessions: list[_FakeMPSSession] = []
            observed_inits: dict[tuple[str, str, int], str] = {}

            def fake_session_factory(mps_root: Path) -> _FakeMPSSession:
                s = _FakeMPSSession(mps_root)
                sessions.append(s)
                return s

            stage_scores = {
                ('easy', 'ann', 7): (97, 720.0), ('easy', 'ann', 11): (99, 710.0),
                ('easy', 'ann', 23): (100, 700.0), ('easy', 'ann', 41): (96, 730.0),
                ('easy', 'snn', 7): (96, 760.0), ('easy', 'snn', 11): (98, 740.0),
                ('easy', 'snn', 23): (95, 780.0), ('easy', 'snn', 41): (97, 750.0),
                ('medium', 'ann', 7): (98, 890.0), ('medium', 'ann', 11): (96, 910.0),
                ('medium', 'ann', 23): (95, 920.0), ('medium', 'ann', 41): (97, 900.0),
                ('medium', 'snn', 7): (99, 910.0), ('medium', 'snn', 11): (97, 930.0),
                ('medium', 'snn', 23): (96, 940.0), ('medium', 'snn', 41): (98, 920.0),
                ('hard', 'ann', 7): (96, 1060.0), ('hard', 'ann', 11): (98, 1040.0),
                ('hard', 'ann', 23): (95, 1090.0), ('hard', 'ann', 41): (97, 1050.0),
                ('hard', 'snn', 7): (97, 1080.0), ('hard', 'snn', 11): (96, 1090.0),
                ('hard', 'snn', 23): (95, 1100.0), ('hard', 'snn', 41): (99, 1030.0),
            }

            def fake_popen(cmd, **_kwargs):
                model = cmd[cmd.index('--model') + 1]
                seed = int(cmd[cmd.index('--seed') + 1])
                if 'brain_uav.scripts.train_v2_bc' in cmd:
                    out_dir = Path(cmd[cmd.index('--output-dir') + 1])
                    out_dir.mkdir(parents=True, exist_ok=True)
                    (out_dir / f'bc_v2_{model}_best.pt').write_bytes(f'bc-{model}-{seed}'.encode())
                    return _FakeProc(rc=0, ticks_before_exit=2)

                stage = cmd[cmd.index('--stage') + 1]
                init_ckpt = cmd[cmd.index('--init-checkpoint') + 1]
                observed_inits[(stage, model, seed)] = init_ckpt
                out_ckpt = Path(cmd[cmd.index('--output') + 1])
                metrics_out = Path(cmd[cmd.index('--metrics-out') + 1])
                out_ckpt.parent.mkdir(parents=True, exist_ok=True)
                out_ckpt.write_bytes(f'{stage}-{model}-{seed}'.encode())
                goals, steps = stage_scores[(stage, model, seed)]
                v3.atomic_write_json(metrics_out, {
                    'result': {
                        'passed_validation': True,
                        'steps': 500000,
                        'validation_records': [{
                            'goal_count': goals,
                            'scenario_count': 100,
                            'avg_goal_steps': steps,
                            'outcome_counts': {'goal': goals, 'collision': 100 - goals, 'ground': 0, 'boundary': 0, 'timeout': 0},
                        }],
                    }
                })
                return _FakeProc(rc=0, ticks_before_exit=2)

            exec_info = v3._run_staged_promotion_jobs(
                root=root,
                expert_cluster=expert_dir,
                models=('ann', 'snn'),
                seeds=(7, 11, 23, 41),
                stages=('easy', 'medium', 'hard'),
                bc_seed=7,
                parent_checkpoints={'ann': None, 'snn': None},
                device='cuda',
                max_workers=8,
                use_mps=True,
                session_factory=fake_session_factory,
                popen_factory=fake_popen,
                poll_interval_s=0.0,
            )

            self.assertEqual(len(sessions), 1)
            self.assertTrue(sessions[0].started)
            self.assertTrue(sessions[0].stopped)
            # Easy winners: ann=seed23 (100), snn=seed11 (98)
            self.assertEqual(exec_info['winners']['easy-ann']['winner_seed'], 23)
            self.assertEqual(exec_info['winners']['easy-snn']['winner_seed'], 11)
            # Medium winners: ann=seed7 (98), snn=seed7 (99)
            self.assertEqual(exec_info['winners']['medium-ann']['winner_seed'], 7)
            self.assertEqual(exec_info['winners']['medium-snn']['winner_seed'], 7)
            # Hard winners: ann=seed11 (98), snn=seed41 (99)
            self.assertEqual(exec_info['winners']['hard-ann']['winner_seed'], 11)
            self.assertEqual(exec_info['winners']['hard-snn']['winner_seed'], 41)

            # Verify every Medium seed initialized from winners/easy-{model}.pt, and Hard from winners/medium-{model}.pt
            for s in (7, 11, 23, 41):
                self.assertTrue(observed_inits[('medium', 'ann', s)].replace('\\', '/').endswith('winners/easy-ann.pt'))
                self.assertTrue(observed_inits[('medium', 'snn', s)].replace('\\', '/').endswith('winners/easy-snn.pt'))
                self.assertTrue(observed_inits[('hard', 'ann', s)].replace('\\', '/').endswith('winners/medium-ann.pt'))
                self.assertTrue(observed_inits[('hard', 'snn', s)].replace('\\', '/').endswith('winners/medium-snn.pt'))

            args = v3.build_parser().parse_args([
                '--plan', '--mode', 'staged', '--root', str(root), '--run-label', 'unit_test_staged', '--export-winner-pt',
            ])
            plan = v3.build_plan(args)
            v3.generate_v3_reports(
                root,
                plan=plan,
                seed_rows=exec_info['seed_rows'],
                stage_rows=exec_info['stage_rows'],
                winners=exec_info['winners'],
                independent_rows=[],
                mps_info=exec_info['mps'],
            )
            results_dir, archive_dir = v3.write_manifest_and_export(
                root,
                plan=plan,
                batches_manifest=exec_info['batches_manifest'],
                status='completed',
                mps_info=exec_info['mps'],
            )
            audit_out = v3.run_archive_self_audit(results_dir, archive_dir)
            self.assertIsNotNone(audit_out)
            self.assertEqual(audit_out['exit_code'], 0, msg=str(audit_out))
            self.assertEqual(audit_out['report']['archive_status'], 'checked')
            self.assertTrue(audit_out['report']['all_listed_files_verified'])

    def test_v2_defaults_untouched(self) -> None:
        cfg = ScenarioConfig()
        self.assertIsNone(cfg.max_normal_overload_g)
        self.assertEqual(cfg.target_distance, 1750.0)


if __name__ == '__main__':
    unittest.main()
