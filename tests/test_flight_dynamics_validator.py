"""Tests for the flight-dynamics inverse telemetry solver and 5-item validator."""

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
from brain_uav.envs.v2_static_no_fly_env import V2StaticNoFlyTrajectoryEnv
from brain_uav.flight_dynamics import (
    OnlineFlightTelemetrySolver,
    VehicleDynamicsConfig,
    solve_trajectory,
    validate_trajectory,
)


class TestFlightDynamicsValidator(unittest.TestCase):
    def test_straight_level_flight_baseline(self) -> None:
        cfg = VehicleDynamicsConfig()
        t = np.arange(40, dtype=np.float64)
        positions_km = np.stack([2.5 * t, np.zeros_like(t), np.full_like(t, 25.0)], axis=1)

        telemetry = solve_trajectory(positions_km, dt=1.0, config=cfg)
        report = validate_trajectory(positions_km, dt=1.0, config=cfg)

        self.assertTrue(report.passed, report.format_summary())
        mid = slice(5, -5)
        self.assertAlmostEqual(float(np.mean(telemetry.speed_m_s[mid])), 2500.0, delta=1.0)
        self.assertAlmostEqual(float(np.mean(telemetry.mach[mid])), 2500.0 / 298.0, delta=0.05)
        self.assertAlmostEqual(float(np.mean(telemetry.normal_overload_g[mid])), 1.0, delta=0.02)
        self.assertAlmostEqual(float(np.mean(np.rad2deg(telemetry.alpha_rad[mid]))), 1.0, delta=0.15)
        self.assertAlmostEqual(float(np.mean(telemetry.drag_n[mid])) / 1000.0, 6.2, delta=0.3)
        self.assertAlmostEqual(float(np.mean(telemetry.required_thrust_n[mid])) / 1000.0, 6.2, delta=0.3)
        self.assertAlmostEqual(float(np.max(telemetry.tail_accel_norm_g[mid])), 0.0, delta=0.02)

    def test_steady_12g_horizontal_turn_passes(self) -> None:
        cfg = VehicleDynamicsConfig()
        v_km_s = 2.5
        # Target 11.8 g horizontal turn (just inside 12 g limit)
        a_lat_m_s2 = math.sqrt(11.8 ** 2 - 1.0) * cfg.gravity_m_s2
        omega = a_lat_m_s2 / (v_km_s * 1000.0)
        radius_km = v_km_s / omega
        t = np.arange(80, dtype=np.float64)
        positions_km = np.stack(
            [
                radius_km * np.sin(omega * t),
                radius_km * (1.0 - np.cos(omega * t)),
                np.full_like(t, 25.0),
            ],
            axis=1,
        )

        telemetry = solve_trajectory(positions_km, dt=1.0, config=cfg)
        report = validate_trajectory(positions_km, dt=1.0, config=cfg)

        self.assertTrue(report.passed, report.format_summary())
        mid = slice(10, -10)
        self.assertAlmostEqual(float(np.mean(telemetry.normal_overload_g[mid])), 11.8, delta=0.2)
        self.assertLess(report.checks['aoa_sideslip'].peak_value, 15.0)
        self.assertAlmostEqual(float(np.mean(telemetry.required_thrust_n[mid])) / 1000.0, 20.1, delta=1.5)
        self.assertLess(report.checks['required_thrust'].peak_value, 40.0)
        self.assertLess(report.checks['fin_deflection'].peak_value, 25.0)
        # Tail axial acceleration should exceed CG axial acceleration by +l_tail * (wy^2 + wz^2)
        self.assertGreater(
            float(np.mean(telemetry.tail_accel_body_m_s2[mid, 0] - telemetry.cg_accel_body_m_s2[mid, 0])),
            0.0,
        )

    def test_legacy_sharp_turn_fails_validation(self) -> None:
        # Simulate legacy 0.20 rad/s (~51g) turn
        v_km_s = 2.5
        omega = 0.20
        radius_km = v_km_s / omega
        t = np.arange(40, dtype=np.float64)
        positions_km = np.stack(
            [
                radius_km * np.sin(omega * t),
                radius_km * (1.0 - np.cos(omega * t)),
                np.full_like(t, 25.0),
            ],
            axis=1,
        )

        report = validate_trajectory(positions_km, dt=1.0)
        self.assertFalse(report.passed)
        self.assertFalse(report.checks['normal_overload'].passed)
        self.assertFalse(report.checks['aoa_sideslip'].passed)
        self.assertFalse(report.checks['required_thrust'].passed)
        self.assertFalse(report.checks['fin_deflection'].passed)

    def test_end_to_end_constrained_env_rollout_passes_validator(self) -> None:
        cfg = ScenarioConfig.upgraded_preset()
        rewards = RewardConfig()
        scenario_payload = {
            'format': 'v2_static_no_fly_scenario',
            'format_version': 1,
            'state': [0.0, 0.0, 120.0, 0.0, 0.0],
            'goal': [1600.0, 0.0, 120.0],
            'zones': [],
            'curriculum_level': 'medium',
        }
        env = V2StaticNoFlyTrajectoryEnv(
            scenario=cfg,
            rewards=rewards,
            fixed_scenarios=[scenario_payload],
            seed=11,
        )
        env.reset(seed=11)
        for step in range(120):
            # Aggressive command sequence that relies on env constraints to stay physical
            cmd = np.array(
                [
                    0.06 * math.sin(step * 0.08),
                    0.08 * math.cos(step * 0.05),
                ],
                dtype=np.float32,
            )
            _, _, terminated, truncated, _ = env.step(cmd)
            if terminated or truncated:
                break

        positions_km = np.asarray(env.trajectory, dtype=np.float64)
        report = validate_trajectory(positions_km, dt=cfg.dt)
        self.assertTrue(report.passed, report.format_summary())

    def test_online_solver_matches_batch_tail(self) -> None:
        t = np.arange(30, dtype=np.float64)
        positions_km = np.stack(
            [2.5 * t, 0.01 * (t ** 2), 25.0 + 0.05 * t],
            axis=1,
        )
        batch = solve_trajectory(positions_km, dt=1.0)
        online = OnlineFlightTelemetrySolver(dt=1.0)
        last_frame = None
        for pt in positions_km:
            last_frame = online.update(pt)
        self.assertIsNotNone(last_frame)
        batch_last = batch.frame_at(-1)
        self.assertAlmostEqual(last_frame.time_s, batch_last.time_s, delta=1e-6)
        self.assertAlmostEqual(last_frame.normal_overload_g, batch_last.normal_overload_g, delta=1e-4)
        self.assertAlmostEqual(last_frame.required_thrust_kn, batch_last.required_thrust_kn, delta=1e-4)
        self.assertAlmostEqual(last_frame.tail_accel_norm_g, batch_last.tail_accel_norm_g, delta=1e-4)


if __name__ == '__main__':
    unittest.main()
