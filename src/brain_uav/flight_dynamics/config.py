"""Configuration for axisymmetric STT flight-dynamics inverse telemetry and validation."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class VehicleDynamicsConfig:
    """Baseline rigid-body, aerodynamic, and compliance-envelope parameters.

    Follows the constant-dynamic-pressure (25 km near-space reference) axisymmetric
    skid-to-turn (STT, roll angle gamma == 0) model documented in
    ``research_notes/scenario_upgrade_plan_20261208.md``.
    """

    # Mass & geometry
    mass_kg: float = 1000.0
    length_m: float = 6.0
    diameter_m: float = 0.5
    tail_offset_m: float = 2.6
    jx_kg_m2: float = 30.0
    jy_kg_m2: float = 2200.0
    jz_kg_m2: float = 2200.0

    # Constant 25 km near-space atmospheric reference
    rho_kg_m3: float = 0.040
    sound_speed_m_s: float = 298.0
    gravity_m_s2: float = 9.80665

    # Aerodynamic force & moment derivatives (axisymmetric "+" tail-controlled STT)
    cx0: float = 0.25
    induced_drag_k: float = 12.0
    cy_alpha: float = 22.0
    cz_beta: float = -22.0
    mz_alpha: float = -18.0
    mz_delta_z: float = -12.0
    mz_omega_z: float = -45.0
    my_beta: float = -18.0
    my_delta_y: float = -12.0
    my_omega_y: float = -45.0

    # 5 compliance validation thresholds
    max_normal_overload_g: float = 12.0
    max_aoa_deg: float = 15.0
    max_sideslip_deg: float = 15.0
    max_thrust_n: float = 40_000.0
    max_angular_accel_rad_s2: float = 0.15
    max_fin_deflection_deg: float = 25.0

    # Smoothing window for discrete trajectory differentiation (odd >= 5)
    smooth_window: int = 7

    @property
    def ref_area_m2(self) -> float:
        return math.pi * (self.diameter_m ** 2) / 4.0
