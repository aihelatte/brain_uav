"""Trajectory-driven 3-layer inverse flight-dynamics telemetry solver.

Converts discrete 3D ENU trajectory points (in km) into Qian Xingfang's ground
frame Axyz (x forward, y UP, z right; in meters) and computes:
  Layer 1: Velocity, Mach, dynamic pressure, flight-path angles, 3-axis & normal load factors.
  Layer 2: Aerodynamic trim AoA/sideslip, drag/lift/side forces, required thrust, body attitude.
  Layer 3: Body angular rates & accelerations, aerodynamic moments, fin deflections, and tail
           3-axis acceleration.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import VehicleDynamicsConfig


def _poly_derivative_weights(
    window: int,
    eval_index: int,
    degree: int,
    dt: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return least-squares FIR weights for 0th, 1st, and 2nd derivatives at eval_index."""
    t = (np.arange(window, dtype=np.float64) - float(eval_index)) * dt
    # Vandermonde matrix: columns are 1, t, t^2, ..., t^degree
    vander = np.vander(t, N=degree + 1, increasing=True)
    pinv = np.linalg.pinv(vander)
    w0 = pinv[0]
    w1 = pinv[1] if degree >= 1 else np.zeros(window, dtype=np.float64)
    w2 = 2.0 * pinv[2] if degree >= 2 else np.zeros(window, dtype=np.float64)
    return w0, w1, w2


def _smooth_012(
    values: np.ndarray,
    dt: float,
    smooth_window: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute smoothed 0th, 1st, and 2nd derivatives along axis 0 without SciPy."""
    arr = np.asarray(values, dtype=np.float64)
    n = arr.shape[0]
    if n < 2:
        zeros = np.zeros_like(arr)
        return arr.copy(), zeros, zeros.copy()
    if n < 5 or smooth_window < 5:
        d1 = np.gradient(arr, dt, axis=0, edge_order=1 if n < 3 else 2)
        d2 = np.gradient(d1, dt, axis=0, edge_order=1 if n < 3 else 2)
        return arr.copy(), d1, d2

    w = min(int(smooth_window), n if n % 2 == 1 else n - 1)
    if w % 2 == 0:
        w -= 1
    w = max(5, w)
    half = w // 2
    degree = min(3, w - 1)

    out0 = np.empty_like(arr)
    out1 = np.empty_like(arr)
    out2 = np.empty_like(arr)

    # Interior points (symmetric window)
    w0_c, w1_c, w2_c = _poly_derivative_weights(w, half, degree, dt)
    for idx in range(half, n - half):
        seg = arr[idx - half : idx + half + 1]
        out0[idx] = np.tensordot(w0_c, seg, axes=([0], [0]))
        out1[idx] = np.tensordot(w1_c, seg, axes=([0], [0]))
        out2[idx] = np.tensordot(w2_c, seg, axes=([0], [0]))

    # Left boundary (degree 2 avoids cubic boundary ringing on sudden ramps)
    left_seg = arr[:w]
    b_degree = min(2, degree)
    for idx in range(half):
        w0_b, w1_b, w2_b = _poly_derivative_weights(w, idx, b_degree, dt)
        out0[idx] = np.tensordot(w0_b, left_seg, axes=([0], [0]))
        out1[idx] = np.tensordot(w1_b, left_seg, axes=([0], [0]))
        out2[idx] = np.tensordot(w2_b, left_seg, axes=([0], [0]))

    # Right boundary
    right_seg = arr[n - w :]
    for offset in range(w - half, w):
        idx = n - w + offset
        w0_b, w1_b, w2_b = _poly_derivative_weights(w, offset, b_degree, dt)
        out0[idx] = np.tensordot(w0_b, right_seg, axes=([0], [0]))
        out1[idx] = np.tensordot(w1_b, right_seg, axes=([0], [0]))
        out2[idx] = np.tensordot(w2_b, right_seg, axes=([0], [0]))

    return out0, out1, out2


def enu_km_to_book_m(positions_km: np.ndarray) -> np.ndarray:
    """Map ENU (x east, y north, z up) in km to Qian Xingfang Axyz (x fwd, y up, z right) in m."""
    pos = np.asarray(positions_km, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ValueError(f'positions_km must have shape (N, 3), got {pos.shape}.')
    out = np.empty_like(pos)
    out[:, 0] = pos[:, 0] * 1000.0
    out[:, 1] = pos[:, 2] * 1000.0
    out[:, 2] = -pos[:, 1] * 1000.0
    return out


@dataclass(slots=True)
class TrajectoryTelemetry:
    """Full time-series telemetry reconstructed from a 3D trajectory."""

    time_s: np.ndarray
    speed_m_s: np.ndarray
    mach: np.ndarray
    dynamic_pressure_pa: np.ndarray
    theta_rad: np.ndarray
    psi_v_rad: np.ndarray
    n_x2_g: np.ndarray
    n_y2_g: np.ndarray
    n_z2_g: np.ndarray
    normal_overload_g: np.ndarray
    alpha_rad: np.ndarray
    beta_rad: np.ndarray
    vartheta_rad: np.ndarray
    psi_rad: np.ndarray
    drag_n: np.ndarray
    lift_n: np.ndarray
    side_force_n: np.ndarray
    required_thrust_n: np.ndarray
    throttle_ratio: np.ndarray
    omega_body_rad_s: np.ndarray        # (N, 3): [wx, wy, wz]
    omega_dot_body_rad_s2: np.ndarray   # (N, 3): [wx_dot, wy_dot, wz_dot]
    moment_body_nm: np.ndarray          # (N, 3): [Mx, My, Mz]
    delta_z_rad: np.ndarray
    delta_y_rad: np.ndarray
    cg_accel_body_m_s2: np.ndarray      # (N, 3)
    tail_accel_body_m_s2: np.ndarray    # (N, 3)
    tail_accel_norm_g: np.ndarray

    def frame_at(self, index: int) -> 'TelemetryFrame':
        i = int(index)
        return TelemetryFrame(
            time_s=float(self.time_s[i]),
            speed_m_s=float(self.speed_m_s[i]),
            mach=float(self.mach[i]),
            dynamic_pressure_pa=float(self.dynamic_pressure_pa[i]),
            theta_deg=float(np.rad2deg(self.theta_rad[i])),
            psi_v_deg=float(np.rad2deg(self.psi_v_rad[i])),
            n_x2_g=float(self.n_x2_g[i]),
            n_y2_g=float(self.n_y2_g[i]),
            n_z2_g=float(self.n_z2_g[i]),
            normal_overload_g=float(self.normal_overload_g[i]),
            alpha_deg=float(np.rad2deg(self.alpha_rad[i])),
            beta_deg=float(np.rad2deg(self.beta_rad[i])),
            vartheta_deg=float(np.rad2deg(self.vartheta_rad[i])),
            psi_deg=float(np.rad2deg(self.psi_rad[i])),
            drag_kn=float(self.drag_n[i] / 1000.0),
            lift_kn=float(self.lift_n[i] / 1000.0),
            side_force_kn=float(self.side_force_n[i] / 1000.0),
            required_thrust_kn=float(self.required_thrust_n[i] / 1000.0),
            throttle_ratio=float(self.throttle_ratio[i]),
            omega_body_rad_s=tuple(float(v) for v in self.omega_body_rad_s[i]),
            omega_dot_body_rad_s2=tuple(float(v) for v in self.omega_dot_body_rad_s2[i]),
            moment_body_nm=tuple(float(v) for v in self.moment_body_nm[i]),
            delta_z_deg=float(np.rad2deg(self.delta_z_rad[i])),
            delta_y_deg=float(np.rad2deg(self.delta_y_rad[i])),
            tail_accel_body_m_s2=tuple(float(v) for v in self.tail_accel_body_m_s2[i]),
            tail_accel_norm_g=float(self.tail_accel_norm_g[i]),
        )


@dataclass(frozen=True, slots=True)
class TelemetryFrame:
    """Single-step telemetry snapshot ready for UI display or JSON export."""

    time_s: float
    speed_m_s: float
    mach: float
    dynamic_pressure_pa: float
    theta_deg: float
    psi_v_deg: float
    n_x2_g: float
    n_y2_g: float
    n_z2_g: float
    normal_overload_g: float
    alpha_deg: float
    beta_deg: float
    vartheta_deg: float
    psi_deg: float
    drag_kn: float
    lift_kn: float
    side_force_kn: float
    required_thrust_kn: float
    throttle_ratio: float
    omega_body_rad_s: tuple[float, float, float]
    omega_dot_body_rad_s2: tuple[float, float, float]
    moment_body_nm: tuple[float, float, float]
    delta_z_deg: float
    delta_y_deg: float
    tail_accel_body_m_s2: tuple[float, float, float]
    tail_accel_norm_g: float

    def to_dict(self) -> dict[str, Any]:
        return {
            'time_s': self.time_s,
            'speed_m_s': self.speed_m_s,
            'mach': self.mach,
            'dynamic_pressure_pa': self.dynamic_pressure_pa,
            'theta_deg': self.theta_deg,
            'psi_v_deg': self.psi_v_deg,
            'n_x2_g': self.n_x2_g,
            'n_y2_g': self.n_y2_g,
            'n_z2_g': self.n_z2_g,
            'normal_overload_g': self.normal_overload_g,
            'alpha_deg': self.alpha_deg,
            'beta_deg': self.beta_deg,
            'vartheta_deg': self.vartheta_deg,
            'psi_deg': self.psi_deg,
            'drag_kn': self.drag_kn,
            'lift_kn': self.lift_kn,
            'side_force_kn': self.side_force_kn,
            'required_thrust_kn': self.required_thrust_kn,
            'throttle_ratio': self.throttle_ratio,
            'omega_body_rad_s': list(self.omega_body_rad_s),
            'omega_dot_body_rad_s2': list(self.omega_dot_body_rad_s2),
            'moment_body_nm': list(self.moment_body_nm),
            'delta_z_deg': self.delta_z_deg,
            'delta_y_deg': self.delta_y_deg,
            'tail_accel_body_m_s2': list(self.tail_accel_body_m_s2),
            'tail_accel_norm_g': self.tail_accel_norm_g,
        }


def solve_trajectory(
    positions_km: np.ndarray,
    *,
    dt: float = 1.0,
    config: VehicleDynamicsConfig | None = None,
) -> TrajectoryTelemetry:
    """Reconstruct full 3-layer flight-dynamics telemetry from ENU trajectory points (km)."""
    cfg = config or VehicleDynamicsConfig()
    if dt <= 0.0:
        raise ValueError('dt must be positive.')

    pos_m = enu_km_to_book_m(positions_km)
    n = pos_m.shape[0]
    if n < 2:
        raise ValueError('positions_km must contain at least 2 points.')

    time_s = np.arange(n, dtype=np.float64) * float(dt)
    _, vel, acc = _smooth_012(pos_m, float(dt), cfg.smooth_window)

    # --- Layer 1: Trajectory kinematics & load factors (Qian Xingfang §2-2, §2-7) ---
    speed = np.maximum(np.linalg.norm(vel, axis=1), 1e-3)
    sin_theta = np.clip(vel[:, 1] / speed, -0.999999, 0.999999)
    theta = np.arcsin(sin_theta)
    cos_theta = np.cos(theta)
    psi_v = np.unwrap(np.arctan2(-vel[:, 2], vel[:, 0]))
    cos_psiv = np.cos(psi_v)
    sin_psiv = np.sin(psi_v)

    # Trajectory-frame unit vectors in ground frame Axyz
    a_x2 = acc[:, 0] * (cos_theta * cos_psiv) + acc[:, 1] * sin_theta - acc[:, 2] * (cos_theta * sin_psiv)
    a_y2 = -acc[:, 0] * (sin_theta * cos_psiv) + acc[:, 1] * cos_theta + acc[:, 2] * (sin_theta * sin_psiv)
    a_z2 = acc[:, 0] * sin_psiv + acc[:, 2] * cos_psiv

    g0 = cfg.gravity_m_s2
    n_x2 = a_x2 / g0 + sin_theta
    n_y2 = a_y2 / g0 + cos_theta
    n_z2 = a_z2 / g0
    normal_overload = np.hypot(n_y2, n_z2)

    # --- Layer 2: Constant-atmosphere aerodynamic trim & body attitude (§1-4, §2-6) ---
    mach = speed / cfg.sound_speed_m_s
    q = 0.5 * cfg.rho_kg_m3 * (speed ** 2)
    q_s = np.maximum(q * cfg.ref_area_m2, 1e-6)
    q_s_l = q_s * cfg.length_m

    mg = cfg.mass_kg * g0
    thrust = cfg.cx0 * q_s + mg * n_x2
    alpha = np.zeros(n, dtype=np.float64)
    beta = np.zeros(n, dtype=np.float64)
    drag = np.zeros(n, dtype=np.float64)

    for _ in range(3):
        p_eff = np.maximum(thrust, 0.0)
        alpha = (mg * n_y2) / (cfg.cy_alpha * q_s + p_eff)
        beta = (mg * n_z2) / (cfg.cz_beta * q_s - p_eff)
        drag = (cfg.cx0 + cfg.induced_drag_k * (alpha ** 2 + beta ** 2)) * q_s
        denom = np.maximum(np.cos(alpha) * np.cos(beta), 0.1)
        thrust = (drag + mg * n_x2) / denom

    lift = cfg.cy_alpha * alpha * q_s
    side_force = cfg.cz_beta * beta * q_s
    throttle_ratio = thrust / cfg.max_thrust_n

    # Body attitude (STT: gamma == 0)
    vartheta = theta + alpha
    cos_vt = np.cos(vartheta)
    sin_vt = np.sin(vartheta)
    psi = psi_v - beta / np.where(np.abs(cos_vt) > 0.1, cos_vt, 0.1)

    # --- Layer 3: Rigid-body angular motion, fin deflections & tail acceleration (§1-6, §2-3) ---
    _, vt_dot, vt_ddot = _smooth_012(vartheta, float(dt), cfg.smooth_window)
    _, psi_dot, psi_ddot = _smooth_012(psi, float(dt), cfg.smooth_window)

    wx = psi_dot * sin_vt
    wy = psi_dot * cos_vt
    wz = vt_dot

    wx_dot = psi_ddot * sin_vt + psi_dot * vt_dot * cos_vt
    wy_dot = psi_ddot * cos_vt - psi_dot * vt_dot * sin_vt
    wz_dot = vt_ddot

    omega_body = np.stack([wx, wy, wz], axis=1)
    omega_dot_body = np.stack([wx_dot, wy_dot, wz_dot], axis=1)

    # Euler rigid-body moments (Eq. 2-44, principal axes)
    mx = cfg.jx_kg_m2 * wx_dot + (cfg.jz_kg_m2 - cfg.jy_kg_m2) * wy * wz
    my = cfg.jy_kg_m2 * wy_dot + (cfg.jx_kg_m2 - cfg.jz_kg_m2) * wx * wz
    mz = cfg.jz_kg_m2 * wz_dot + (cfg.jy_kg_m2 - cfg.jx_kg_m2) * wx * wy
    moment_body = np.stack([mx, my, mz], axis=1)

    # Fin deflections (including inertial + static stability + aerodynamic damping)
    delta_z = (
        mz / q_s_l
        - cfg.mz_alpha * alpha
        - cfg.mz_omega_z * (wz * cfg.length_m / speed)
    ) / cfg.mz_delta_z
    delta_y = (
        my / q_s_l
        - cfg.my_beta * beta
        - cfg.my_omega_y * (wy * cfg.length_m / speed)
    ) / cfg.my_delta_y

    # Project CG acceleration into body frame Ox1y1z1 using L(gamma=0, vartheta, psi)
    cos_psi = np.cos(psi)
    sin_psi = np.sin(psi)
    a_cg_x1 = acc[:, 0] * (cos_vt * cos_psi) + acc[:, 1] * sin_vt - acc[:, 2] * (cos_vt * sin_psi)
    a_cg_y1 = -acc[:, 0] * (sin_vt * cos_psi) + acc[:, 1] * cos_vt + acc[:, 2] * (sin_vt * sin_psi)
    a_cg_z1 = acc[:, 0] * sin_psi + acc[:, 2] * cos_psi
    cg_accel_body = np.stack([a_cg_x1, a_cg_y1, a_cg_z1], axis=1)

    # Tail acceleration at r_tail = [-l_tail, 0, 0]^T in body frame:
    # a_tail = a_CG + omega_dot x r_tail + omega x (omega x r_tail)
    lt = cfg.tail_offset_m
    a_tail_x1 = a_cg_x1 + lt * (wy ** 2 + wz ** 2)
    a_tail_y1 = a_cg_y1 - lt * wz_dot - lt * wx * wy
    a_tail_z1 = a_cg_z1 + lt * wy_dot - lt * wx * wz
    tail_accel_body = np.stack([a_tail_x1, a_tail_y1, a_tail_z1], axis=1)
    tail_accel_norm_g = np.linalg.norm(tail_accel_body, axis=1) / g0

    return TrajectoryTelemetry(
        time_s=time_s,
        speed_m_s=speed,
        mach=mach,
        dynamic_pressure_pa=q,
        theta_rad=theta,
        psi_v_rad=psi_v,
        n_x2_g=n_x2,
        n_y2_g=n_y2,
        n_z2_g=n_z2,
        normal_overload_g=normal_overload,
        alpha_rad=alpha,
        beta_rad=beta,
        vartheta_rad=vartheta,
        psi_rad=psi,
        drag_n=drag,
        lift_n=lift,
        side_force_n=side_force,
        required_thrust_n=thrust,
        throttle_ratio=throttle_ratio,
        omega_body_rad_s=omega_body,
        omega_dot_body_rad_s2=omega_dot_body,
        moment_body_nm=moment_body,
        delta_z_rad=delta_z,
        delta_y_rad=delta_y,
        cg_accel_body_m_s2=cg_accel_body,
        tail_accel_body_m_s2=tail_accel_body,
        tail_accel_norm_g=tail_accel_norm_g,
    )


class OnlineFlightTelemetrySolver:
    """Streaming sliding-window solver for real-time UI telemetry display."""

    def __init__(
        self,
        *,
        dt: float = 1.0,
        config: VehicleDynamicsConfig | None = None,
        buffer_size: int | None = None,
    ) -> None:
        self.dt = float(dt)
        self.config = config or VehicleDynamicsConfig()
        min_buf = max(self.config.smooth_window + 4, 15)
        self.buffer_size = max(int(buffer_size or min_buf), self.config.smooth_window)
        self._points: deque[np.ndarray] = deque(maxlen=self.buffer_size)
        self._step_count = 0

    def reset(self) -> None:
        self._points.clear()
        self._step_count = 0

    def update(self, position_km: np.ndarray | list[float] | tuple[float, float, float]) -> TelemetryFrame | None:
        """Push one ENU position (km) and return the latest TelemetryFrame (None on first point)."""
        pt = np.asarray(position_km, dtype=np.float64).reshape(3)
        self._points.append(pt)
        self._step_count += 1
        if len(self._points) < 2:
            return None
        arr = np.vstack(list(self._points))
        telemetry = solve_trajectory(arr, dt=self.dt, config=self.config)
        frame = telemetry.frame_at(-1)
        # Adjust timestamp to global elapsed time
        elapsed = float((self._step_count - 1) * self.dt)
        return TelemetryFrame(
            time_s=elapsed,
            speed_m_s=frame.speed_m_s,
            mach=frame.mach,
            dynamic_pressure_pa=frame.dynamic_pressure_pa,
            theta_deg=frame.theta_deg,
            psi_v_deg=frame.psi_v_deg,
            n_x2_g=frame.n_x2_g,
            n_y2_g=frame.n_y2_g,
            n_z2_g=frame.n_z2_g,
            normal_overload_g=frame.normal_overload_g,
            alpha_deg=frame.alpha_deg,
            beta_deg=frame.beta_deg,
            vartheta_deg=frame.vartheta_deg,
            psi_deg=frame.psi_deg,
            drag_kn=frame.drag_kn,
            lift_kn=frame.lift_kn,
            side_force_kn=frame.side_force_kn,
            required_thrust_kn=frame.required_thrust_kn,
            throttle_ratio=frame.throttle_ratio,
            omega_body_rad_s=frame.omega_body_rad_s,
            omega_dot_body_rad_s2=frame.omega_dot_body_rad_s2,
            moment_body_nm=frame.moment_body_nm,
            delta_z_deg=frame.delta_z_deg,
            delta_y_deg=frame.delta_y_deg,
            tail_accel_body_m_s2=frame.tail_accel_body_m_s2,
            tail_accel_norm_g=frame.tail_accel_norm_g,
        )
