"""CLI tool to validate a 3D trajectory file or a demo upgraded-env rollout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / 'src'
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from brain_uav.config import RewardConfig, ScenarioConfig
from brain_uav.envs.v2_scenario_generator import V2ScenarioGenerator
from brain_uav.envs.v2_static_no_fly_env import V2StaticNoFlyTrajectoryEnv
from brain_uav.flight_dynamics import VehicleDynamicsConfig, validate_trajectory


def _load_positions(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == '.npz':
        data = np.load(path)
        for key in ('positions_km', 'trajectory', 'positions'):
            if key in data:
                return np.asarray(data[key], dtype=np.float64)
        raise KeyError(f'No trajectory array found in {path} (expected positions_km/trajectory/positions).')
    if suffix == '.json':
        payload = json.loads(path.read_text(encoding='utf-8'))
        if isinstance(payload, list):
            return np.asarray(payload, dtype=np.float64)
        for key in ('positions_km', 'trajectory', 'positions'):
            if key in payload:
                return np.asarray(payload[key], dtype=np.float64)
        raise KeyError(f'No trajectory field found in {path}.')
    raise ValueError(f'Unsupported trajectory file format: {path.suffix}')


def _run_demo_rollout(steps: int, seed: int) -> np.ndarray:
    scenario = ScenarioConfig.upgraded_preset()
    rewards = RewardConfig()
    gen = V2ScenarioGenerator(scenario=scenario, curriculum_level='medium', seed=seed)
    env = V2StaticNoFlyTrajectoryEnv(scenario=scenario, rewards=rewards, seed=seed, scenario_generator=gen)
    env.reset(seed=seed)
    for idx in range(steps):
        # Smooth sinusoidal turning and climb maneuver
        action = np.array(
            [
                0.015 * np.sin(idx * 0.05),
                0.035 * np.cos(idx * 0.04),
            ],
            dtype=np.float32,
        )
        _, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break
    return np.asarray(env.trajectory, dtype=np.float64)


def main() -> int:
    parser = argparse.ArgumentParser(description='Validate 3D flight trajectory physical compliance.')
    parser.add_argument('--input', type=Path, default=None, help='Path to trajectory .json or .npz file.')
    parser.add_argument('--dt', type=float, default=1.0, help='Time step in seconds (default: 1.0).')
    parser.add_argument('--demo-steps', type=int, default=120, help='Steps for demo rollout when --input is omitted.')
    parser.add_argument('--seed', type=int, default=7, help='Random seed for demo rollout.')
    parser.add_argument('--output-json', type=Path, default=None, help='Optional path to write JSON report.')
    args = parser.parse_args()

    positions = _load_positions(args.input) if args.input is not None else _run_demo_rollout(args.demo_steps, args.seed)
    report = validate_trajectory(positions, dt=args.dt, config=VehicleDynamicsConfig())
    print(report.format_summary())
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report.to_dict(), indent=2), encoding='utf-8')
    return 0 if report.passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
