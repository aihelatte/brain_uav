"""Tests for Plan A scenario upgrade preset and training-time kinematic constraints."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

SRC_ROOT = Path(__file__).resolve().parents[1] / 'src'
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from brain_uav.config import RewardConfig, ScenarioConfig
from brain_uav.envs.v2_scenario_generator import V2ScenarioGenerator
from brain_uav.envs.v2_static_no_fly_env import V2StaticNoFlyTrajectoryEnv


class TestScenarioUpgradeAndConstraints(unittest.TestCase):
    def test_legacy_defaults_unchanged(self) -> None:
        cfg = ScenarioConfig()
        self.assertEqual(cfg.target_distance, 1750.0)
        self.assertEqual(cfg.max_steps, 1000)
        self.assertAlmostEqual(cfg.gamma_max, 0.6)
        self.assertAlmostEqual(cfg.delta_gamma_max, 0.14)
        self.assertAlmostEqual(cfg.delta_psi_max, 0.2)
        self.assertIsNone(cfg.max_normal_overload_g)
        self.assertIsNone(cfg.max_angular_accel_gamma)
        self.assertIsNone(cfg.max_angular_accel_psi)
        self.assertIsNone(cfg.v2_stage_distance_ratios)

    def test_upgraded_preset_values(self) -> None:
        cfg = ScenarioConfig.upgraded_preset()
        self.assertEqual(cfg.speed, 2.5)
        self.assertEqual(cfg.dt, 1.0)
        self.assertEqual(cfg.target_distance, 2400.0)
        self.assertEqual(cfg.max_steps, 1500)
        self.assertEqual(cfg.world_xy, 1800.0)
        self.assertEqual(cfg.world_z_max, 450.0)
        self.assertAlmostEqual(cfg.gamma_max, 0.45)
        self.assertAlmostEqual(cfg.delta_gamma_max, 0.040)
        self.assertAlmostEqual(cfg.delta_psi_max, 0.048)
        self.assertAlmostEqual(cfg.max_normal_overload_g, 12.0)
        self.assertAlmostEqual(cfg.max_angular_accel_gamma, 0.025)
        self.assertAlmostEqual(cfg.max_angular_accel_psi, 0.025)
        # No-fly zone radii remain unchanged
        self.assertEqual(cfg.no_fly_radius_curriculum['medium'], (180.0, 220.0))
        self.assertEqual(cfg.no_fly_radius_curriculum['hard'], (200.0, 250.0))

    def test_v2_generator_respects_upgraded_distance_ratios(self) -> None:
        cfg = ScenarioConfig.upgraded_preset()
        expected = {
            'easy': (1320.0, 2040.0),
            'medium': (1920.0, 2448.0),
            'hard': (2352.0, 2760.0),
        }
        for level, (lo, hi) in expected.items():
            gen = V2ScenarioGenerator(scenario=cfg, curriculum_level=level, seed=42)
            for _ in range(5):
                payload = gen.generate()
                start = np.asarray(payload['state'][:3], dtype=np.float64)
                goal = np.asarray(payload['goal'], dtype=np.float64)
                dist = float(np.linalg.norm(goal - start))
                self.assertGreaterEqual(dist, lo - 1e-3, f'{level} dist {dist} < {lo}')
                self.assertLessEqual(dist, hi + 1e-3, f'{level} dist {dist} > {hi}')

    def test_kinematic_constraints_enforced_under_extreme_commands(self) -> None:
        cfg = ScenarioConfig.upgraded_preset()
        rewards = RewardConfig()
        # Open-space fixed scenario so the vehicle never collides during stress test
        scenario_payload = {
            'format': 'v2_static_no_fly_scenario',
            'format_version': 1,
            'state': [0.0, 0.0, 120.0, 0.0, 0.0],
            'goal': [1500.0, 0.0, 120.0],
            'zones': [],
            'curriculum_level': 'easy',
        }
        env = V2StaticNoFlyTrajectoryEnv(
            scenario=cfg,
            rewards=rewards,
            fixed_scenarios=[scenario_payload],
            seed=7,
        )
        env.reset(seed=7)

        prev_exec = np.zeros(2, dtype=np.float32)
        for step in range(80):
            # Alternate full pull-up + full yaw vs full dive + opposite yaw
            sign = 1.0 if (step // 10) % 2 == 0 else -1.0
            cmd = np.array([sign * 0.1, sign * 0.1], dtype=np.float32)
            _, _, terminated, truncated, info = env.step(cmd)
            exec_action = np.asarray(info['executed_action'], dtype=np.float64)
            # 1. Angular acceleration check
            self.assertLessEqual(abs(exec_action[0] - prev_exec[0]), 0.025 + 1e-5)
            self.assertLessEqual(abs(exec_action[1] - prev_exec[1]), 0.025 + 1e-5)
            # 2. Normal overload check
            self.assertLessEqual(info['normal_overload_g'], 12.0 + 1e-5)
            # 3. Pitch angle bound check
            self.assertLessEqual(abs(float(env.state[3])), 0.45 + 1e-5)
            prev_exec = exec_action
            if terminated or truncated:
                break

    def test_minimum_horizontal_turning_radius(self) -> None:
        cfg = ScenarioConfig.upgraded_preset()
        rewards = RewardConfig()
        scenario_payload = {
            'format': 'v2_static_no_fly_scenario',
            'format_version': 1,
            'state': [0.0, 0.0, 120.0, 0.0, 0.0],
            'goal': [1500.0, 0.0, 120.0],
            'zones': [],
            'curriculum_level': 'easy',
        }
        env = V2StaticNoFlyTrajectoryEnv(
            scenario=cfg,
            rewards=rewards,
            fixed_scenarios=[scenario_payload],
            seed=7,
        )
        env.reset(seed=7)
        psi_rates = []
        for _ in range(30):
            _, _, _, _, info = env.step(np.array([0.0, 0.2], dtype=np.float32))
            psi_rates.append(abs(float(info['executed_action'][1])))
        steady_psi_rate = max(psi_rates)
        min_radius_km = cfg.speed / steady_psi_rate
        # At 12 g horizontal turn, R_min = V^2 / (g * sqrt(12^2 - 1)) ~= 53.3 km
        self.assertGreaterEqual(min_radius_km, 52.5)
        self.assertLessEqual(min_radius_km, 56.0)


if __name__ == '__main__':
    unittest.main()
