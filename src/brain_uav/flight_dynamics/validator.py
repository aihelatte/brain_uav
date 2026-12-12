"""5-item physical compliance validator for 3D flight trajectories."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import VehicleDynamicsConfig
from .inverse_dynamics import TrajectoryTelemetry, solve_trajectory


@dataclass(frozen=True, slots=True)
class CheckResult:
    """Single compliance check summary."""

    name: str
    unit: str
    peak_value: float
    limit_value: float
    peak_step: int
    violation_steps: int
    margin_pct: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            'name': self.name,
            'unit': self.unit,
            'peak_value': self.peak_value,
            'limit_value': self.limit_value,
            'peak_step': self.peak_step,
            'violation_steps': self.violation_steps,
            'margin_pct': self.margin_pct,
            'passed': self.passed,
        }


@dataclass(frozen=True, slots=True)
class TrajectoryValidationReport:
    """Complete physical compliance report + tail acceleration summary."""

    num_steps: int
    dt: float
    passed: bool
    checks: dict[str, CheckResult]
    max_tail_accel_g: float
    max_tail_accel_step: int
    tail_accel_axis_peaks_m_s2: tuple[float, float, float]
    min_required_thrust_kn: float

    def to_dict(self) -> dict[str, Any]:
        return {
            'num_steps': self.num_steps,
            'dt': self.dt,
            'passed': self.passed,
            'checks': {k: v.to_dict() for k, v in self.checks.items()},
            'max_tail_accel_g': self.max_tail_accel_g,
            'max_tail_accel_step': self.max_tail_accel_step,
            'tail_accel_axis_peaks_m_s2': list(self.tail_accel_axis_peaks_m_s2),
            'min_required_thrust_kn': self.min_required_thrust_kn,
        }

    def format_summary(self) -> str:
        status = 'PASS' if self.passed else 'FAIL'
        lines = [
            f'=== Trajectory Flight-Dynamics Validation ({status}) ===',
            f'Steps: {self.num_steps} | dt: {self.dt:.2f} s',
        ]
        for item in self.checks.values():
            tag = 'PASS' if item.passed else 'FAIL'
            lines.append(
                f'  [{tag}] {item.name}: peak={item.peak_value:.3f} {item.unit} '
                f'(limit={item.limit_value:.3f} {item.unit}, margin={item.margin_pct:+.1f}%, '
                f'peak_step={item.peak_step}, violations={item.violation_steps})'
            )
        lines.append(
            f'  [INFO] tail_accel_norm: peak={self.max_tail_accel_g:.3f} g '
            f'(step={self.max_tail_accel_step}, axis_peaks_m_s2='
            f'{[round(v, 2) for v in self.tail_accel_axis_peaks_m_s2]})'
        )
        return '\n'.join(lines)


def _build_upper_check(
    *,
    name: str,
    unit: str,
    values: np.ndarray,
    limit: float,
    extra_violation_mask: np.ndarray | None = None,
) -> CheckResult:
    peak_idx = int(np.argmax(values))
    peak_val = float(values[peak_idx])
    viol_mask = values > limit
    if extra_violation_mask is not None:
        viol_mask = viol_mask | extra_violation_mask
    viol_count = int(np.sum(viol_mask))
    margin_pct = ((limit - peak_val) / limit) * 100.0 if limit > 0.0 else 0.0
    return CheckResult(
        name=name,
        unit=unit,
        peak_value=peak_val,
        limit_value=float(limit),
        peak_step=peak_idx,
        violation_steps=viol_count,
        margin_pct=float(margin_pct),
        passed=(viol_count == 0),
    )


def validate_telemetry(
    telemetry: TrajectoryTelemetry,
    *,
    config: VehicleDynamicsConfig | None = None,
) -> TrajectoryValidationReport:
    """Validate reconstructed telemetry against the 5 compliance thresholds."""
    cfg = config or VehicleDynamicsConfig()
    n = int(telemetry.time_s.shape[0])
    dt = float(telemetry.time_s[1] - telemetry.time_s[0]) if n >= 2 else 1.0

    # 1. Total normal load factor <= 12 g
    check_overload = _build_upper_check(
        name='normal_overload',
        unit='g',
        values=telemetry.normal_overload_g,
        limit=cfg.max_normal_overload_g,
    )

    # 2. AoA & sideslip <= 15 deg
    aoa_deg = np.abs(np.rad2deg(telemetry.alpha_rad))
    beta_deg = np.abs(np.rad2deg(telemetry.beta_rad))
    aoa_limit = min(cfg.max_aoa_deg, cfg.max_sideslip_deg)
    max_flow_angle_deg = np.maximum(aoa_deg, beta_deg)
    check_flow_angle = _build_upper_check(
        name='aoa_sideslip',
        unit='deg',
        values=max_flow_angle_deg,
        limit=aoa_limit,
    )

    # 3. Required thrust in [0, 40 kN]
    thrust_kn = telemetry.required_thrust_n / 1000.0
    max_thrust_kn = cfg.max_thrust_n / 1000.0
    check_thrust = _build_upper_check(
        name='required_thrust',
        unit='kN',
        values=thrust_kn,
        limit=max_thrust_kn,
        extra_violation_mask=(thrust_kn < 0.0),
    )

    # 4. Pitch / yaw angular acceleration <= 0.15 rad/s^2
    ang_accel = np.maximum(
        np.abs(telemetry.omega_dot_body_rad_s2[:, 1]),
        np.abs(telemetry.omega_dot_body_rad_s2[:, 2]),
    )
    check_ang_accel = _build_upper_check(
        name='angular_accel',
        unit='rad/s^2',
        values=ang_accel,
        limit=cfg.max_angular_accel_rad_s2,
    )

    # 5. Fin deflection <= 25 deg
    fin_deg = np.maximum(
        np.abs(np.rad2deg(telemetry.delta_z_rad)),
        np.abs(np.rad2deg(telemetry.delta_y_rad)),
    )
    check_fin = _build_upper_check(
        name='fin_deflection',
        unit='deg',
        values=fin_deg,
        limit=cfg.max_fin_deflection_deg,
    )

    checks = {
        'normal_overload': check_overload,
        'aoa_sideslip': check_flow_angle,
        'required_thrust': check_thrust,
        'angular_accel': check_ang_accel,
        'fin_deflection': check_fin,
    }

    tail_peak_idx = int(np.argmax(telemetry.tail_accel_norm_g))
    tail_axis_peaks = tuple(
        float(v) for v in np.max(np.abs(telemetry.tail_accel_body_m_s2), axis=0)
    )
    return TrajectoryValidationReport(
        num_steps=n,
        dt=dt,
        passed=all(item.passed for item in checks.values()),
        checks=checks,
        max_tail_accel_g=float(telemetry.tail_accel_norm_g[tail_peak_idx]),
        max_tail_accel_step=tail_peak_idx,
        tail_accel_axis_peaks_m_s2=tail_axis_peaks,
        min_required_thrust_kn=float(np.min(thrust_kn)),
    )


def validate_trajectory(
    positions_km: np.ndarray,
    *,
    dt: float = 1.0,
    config: VehicleDynamicsConfig | None = None,
) -> TrajectoryValidationReport:
    """Solve inverse dynamics and run all 5 physical compliance checks."""
    cfg = config or VehicleDynamicsConfig()
    telemetry = solve_trajectory(positions_km, dt=dt, config=cfg)
    return validate_telemetry(telemetry, config=cfg)
