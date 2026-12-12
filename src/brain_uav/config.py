"""Central configuration definitions for the whole project."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from math import isfinite
from pathlib import Path


@dataclass(slots=True)
class ScenarioConfig:
    """Environment-side parameters with distance values expressed in km."""

    dt: float = 1.0
    speed: float = 2.5
    gamma_max: float = 0.6
    delta_gamma_max: float = 0.14
    delta_psi_max: float = 0.2
    target_distance: float = 1750.0
    curriculum_distance_ratios: dict[str, tuple[float, float]] = field(
        default_factory=lambda: {
            'easy': (0.55, 0.70),
            'easy_two_zone': (0.70, 0.85),
            'medium': (0.80, 0.95),
            'hard': (0.90, 1.10),
            'benchmark': (0.90, 1.10),
        }
    )
    world_xy_margin_ratio: float = 0.75
    goal_radius: float = 5.0
    goal_radius_curriculum_enabled: bool = False
    goal_radius_curriculum: dict[str, float] = field(
        default_factory=lambda: {
            'easy': 10.0,
            'easy_two_zone': 8.0,
            'medium': 6.5,
            'hard': 5.0,
            'benchmark': 5.0,
        }
    )
    world_xy: float | None = None
    world_z_min: float = 0.1
    world_z_max: float | None = None
    max_steps: int = 1000
    min_no_fly_zones: int = 1
    max_no_fly_zones: int = 3
    no_fly_radius_range: tuple[float, float] = (200.0, 250.0)
    no_fly_radius_curriculum: dict[str, tuple[float, float]] = field(
        default_factory=lambda: {
            'easy': (120.0, 160.0),
            'easy_two_zone': (150.0, 190.0),
            'medium': (180.0, 220.0),
            'hard': (200.0, 250.0),
            'benchmark': (200.0, 250.0),
        }
    )
    warning_distance: float = 100.0
    boundary_warning_distance: float = 10.0
    ground_warning_height: float = 4.0
    descent_penalty_height: float = 12.0
    descent_gamma_threshold: float = 0.08
    nearest_zone_count: int = 3
    scenario_max_sampling_attempts: int = 80
    start_zone_clearance: float = 60.0
    zone_overlap_ratio_limit: float = 0.55
    corridor_blocking_margin: float = 40.0
    max_corridor_blockers: int = 2
    max_start_goal_height_gap: float = 11.0
    dual_zone_min_margin: float = 110.0
    easy_two_zone_min_gap: float = 130.0
    easy_two_zone_blocker_probability: float = 0.5
    max_normal_overload_g: float | None = None
    max_angular_accel_gamma: float | None = None
    max_angular_accel_psi: float | None = None
    v2_stage_distance_ratios: dict[str, tuple[float, float]] | None = None

    def __post_init__(self) -> None:
        if self.world_xy is None:
            object.__setattr__(self, 'world_xy', self.target_distance * self.world_xy_margin_ratio)
        if self.world_z_max is None:
            object.__setattr__(self, 'world_z_max', self.world_xy / 3.0)
        for name in (
            'max_normal_overload_g',
            'max_angular_accel_gamma',
            'max_angular_accel_psi',
        ):
            value = getattr(self, name)
            if value is not None:
                if isinstance(value, bool) or not isfinite(float(value)) or float(value) <= 0.0:
                    raise ValueError(f'{name} must be a positive finite number when set.')
                object.__setattr__(self, name, float(value))
        if self.max_normal_overload_g is not None and self.max_normal_overload_g <= 1.0:
            raise ValueError('max_normal_overload_g must exceed 1.0 g for level flight.')

    @classmethod
    def upgraded_preset(cls) -> 'ScenarioConfig':
        """Return Plan A (2400 km / 1500 s) + 3 training-time kinematic constraints."""
        return cls(
            dt=1.0,
            speed=2.5,
            gamma_max=0.45,
            delta_gamma_max=0.040,
            delta_psi_max=0.048,
            target_distance=2400.0,
            curriculum_distance_ratios={
                'easy': (0.55, 0.85),
                'easy_two_zone': (0.70, 0.85),
                'medium': (0.80, 1.02),
                'hard': (0.98, 1.15),
                'benchmark': (0.98, 1.15),
            },
            v2_stage_distance_ratios={
                'easy': (0.55, 0.85),
                'medium': (0.80, 1.02),
                'hard': (0.98, 1.15),
            },
            world_xy=1800.0,
            world_z_max=450.0,
            max_steps=1500,
            max_normal_overload_g=12.0,
            max_angular_accel_gamma=0.025,
            max_angular_accel_psi=0.025,
        )

    def distance_ratio_range_for_level(self, level: str) -> tuple[float, float]:
        try:
            ratio_range = self.curriculum_distance_ratios[level]
        except KeyError as exc:
            raise ValueError(f'Unsupported curriculum level: {level}') from exc
        return float(ratio_range[0]), float(ratio_range[1])

    def distance_range_for_level(self, level: str) -> tuple[float, float]:
        ratio_min, ratio_max = self.distance_ratio_range_for_level(level)
        return self.target_distance * ratio_min, self.target_distance * ratio_max

    def radius_range_for_level(self, level: str) -> tuple[float, float]:
        try:
            radius_range = self.no_fly_radius_curriculum[level]
        except KeyError as exc:
            raise ValueError(f'Unsupported curriculum level: {level}') from exc
        return float(radius_range[0]), float(radius_range[1])


@dataclass(slots=True)
class RewardConfig:
    """Reward weights used by reinforcement learning."""

    progress_weight: float = 2.0
    goal_reward: float = 5000.0
    zone_penalty_weight: float = 450.0
    zone_penalty_cap: float = 1200.0
    zone_secondary_penalty_ratio: float = 0.2
    boundary_soft_penalty_weight: float = 180.0
    boundary_soft_penalty_cap: float = 240.0
    ground_soft_penalty_weight: float = 180.0
    ground_soft_penalty_cap: float = 300.0
    descent_trend_penalty_weight: float = 120.0
    descent_trend_penalty_cap: float = 260.0
    inefficiency_penalty_weight: float = 14.0
    inefficiency_penalty_cap: float = 30.0
    progress_window_size: int = 10
    min_progress_per_window: float = 2.0
    action_delta_gamma_weight: float = 12.0
    action_delta_psi_weight: float = 8.0
    smoothness_weight: float = 1.0
    collision_penalty: float = 24000.0
    step_penalty: float = 2.5
    boundary_penalty: float = 24000.0
    timeout_penalty: float = 5000.0
    breakthrough_reward_distance: float = 120.0
    breakthrough_progress_threshold: float = 2.2
    breakthrough_reward_weight: float = 0.35
    breakthrough_reward_cap: float = 10.0
    terminal_guidance_radius: float = 250.0
    terminal_los_weight: float = 45.0
    terminal_los_penalty_weight: float = 70.0
    terminal_los_reward_cap: float = 80.0
    terminal_tangential_radius: float = 250.0
    terminal_radial_weight: float = 45.0
    terminal_tangential_penalty_weight: float = 60.0
    terminal_tangential_penalty_cap: float = 80.0
    breakthrough_clearance_gate_enabled: bool = False
    descent_three_band_enabled: bool = False
    descent_low_height: float = 20.0
    descent_high_height: float = 60.0
    descent_transition_factor: float = 0.35
    boundary_directional_warning_enabled: bool = False
    boundary_directional_warning_distance: float = 60.0
    boundary_directional_penalty_weight: float = 90.0
    upper_boundary_directional_warning_distance: float | None = None
    ground_directional_warning_enabled: bool = False
    ground_directional_warning_height: float = 60.0
    ground_directional_penalty_weight: float = 180.0
    upper_boundary_directional_penalty_weight: float | None = None

    def __post_init__(self) -> None:
        for name in ('breakthrough_clearance_gate_enabled', 'descent_three_band_enabled',
                     'boundary_directional_warning_enabled', 'ground_directional_warning_enabled'):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f'{name} must be a bool.')
        numeric_fields = ('descent_low_height', 'descent_high_height', 'descent_transition_factor',
                          'boundary_directional_warning_distance', 'boundary_directional_penalty_weight',
                          'ground_directional_warning_height', 'ground_directional_penalty_weight')
        if self.upper_boundary_directional_penalty_weight is not None:
            numeric_fields += ('upper_boundary_directional_penalty_weight',)
        for name in numeric_fields:
            value = getattr(self, name)
            if type(value) not in (int, float):
                raise ValueError(f'{name} must be a finite number.')
            try:
                value = float(value)
            except OverflowError as exc:
                raise ValueError(f'{name} must be a finite number.') from exc
            if not isfinite(value):
                raise ValueError(f'{name} must be a finite number.')
            setattr(self, name, value)
        if not 0 <= self.descent_low_height < self.descent_high_height:
            raise ValueError('descent heights must satisfy 0 <= low < high.')
        if not 0 <= self.descent_transition_factor <= 1:
            raise ValueError('descent_transition_factor must be in [0, 1].')
        if self.boundary_directional_warning_distance <= 0:
            raise ValueError('boundary_directional_warning_distance must be positive.')
        upper = self.upper_boundary_directional_warning_distance
        if upper is not None and (type(upper) not in (int, float) or not isfinite(upper) or upper <= 0):
            raise ValueError('Upper directional boundary warning distance must be finite and positive.')
        if self.boundary_directional_penalty_weight < 0:
            raise ValueError('boundary_directional_penalty_weight must be nonnegative.')
        if self.ground_directional_warning_height <= 0:
            raise ValueError('ground_directional_warning_height must be positive.')
        if self.ground_directional_penalty_weight < 0:
            raise ValueError('ground_directional_penalty_weight must be nonnegative.')
        upper_weight = self.upper_boundary_directional_penalty_weight
        if upper_weight is not None and upper_weight < 0:
            raise ValueError('upper_boundary_directional_penalty_weight must be nonnegative.')
        try:
            ratio = float(self.zone_secondary_penalty_ratio)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                'zone_secondary_penalty_ratio must be finite and in [0, 1].'
            ) from exc
        if not isfinite(ratio) or ratio < 0.0 or ratio > 1.0:
            raise ValueError(
                'zone_secondary_penalty_ratio must be finite and in [0, 1].'
            )
        self.zone_secondary_penalty_ratio = ratio

    def validate_scenario(self, scenario: ScenarioConfig) -> None:
        if self.boundary_directional_warning_enabled and not (
            min(self.boundary_directional_warning_distance, self.upper_boundary_directional_warning_distance
                or self.boundary_directional_warning_distance) > scenario.boundary_warning_distance
        ):
            raise ValueError('Directional boundary warning requires a distance above boundary_warning_distance.')
        if self.ground_directional_warning_enabled and not (
            self.ground_directional_warning_height > min(scenario.ground_warning_height, 8.0)
            and self.ground_directional_warning_height > scenario.world_z_min
        ):
            raise ValueError('ground_directional_warning_height must exceed the soft warning height and world_z_min.')
        if self.descent_three_band_enabled and not (
            isfinite(scenario.world_z_min)
            and scenario.world_z_min < self.descent_low_height < self.descent_high_height
        ):
            raise ValueError('Three-band descent requires world_z_min < low < high.')


def reward_config_snapshot(config: RewardConfig) -> dict:
    values = asdict(config)
    if config.upper_boundary_directional_warning_distance is None:
        values.pop('upper_boundary_directional_warning_distance')
    if config.upper_boundary_directional_penalty_weight is None:
        values.pop('upper_boundary_directional_penalty_weight')
    if not config.ground_directional_warning_enabled:
        values.pop('ground_directional_warning_enabled')
        if config.ground_directional_warning_height == 60.0:
            values.pop('ground_directional_warning_height')
        if config.ground_directional_penalty_weight == 180.0:
            values.pop('ground_directional_penalty_weight')
    return values


def reward_config_from_snapshot(snapshot: dict) -> RewardConfig:
    """Fill optional reward fields introduced after the original snapshot format."""
    added = ('breakthrough_clearance_gate_enabled', 'descent_three_band_enabled',
             'descent_low_height', 'descent_high_height', 'descent_transition_factor',
             'boundary_directional_warning_enabled', 'boundary_directional_warning_distance',
             'boundary_directional_penalty_weight', 'upper_boundary_directional_warning_distance',
             'ground_directional_warning_enabled', 'ground_directional_warning_height',
             'ground_directional_penalty_weight', 'upper_boundary_directional_penalty_weight')
    names = {item.name for item in fields(RewardConfig)}
    if not isinstance(snapshot, dict) or set(snapshot) - names or (names - set(snapshot)) - set(added):
        raise ValueError('RewardConfig snapshot has missing or unknown fields.')
    effective = dict(snapshot)
    defaults = RewardConfig()
    for name in added:
        effective.setdefault(name, getattr(defaults, name))
    restored = RewardConfig(**effective)
    if asdict(restored) != effective:
        raise ValueError('RewardConfig snapshot does not round-trip.')
    return restored


@dataclass(slots=True)
class TrainingConfig:
    """Model and optimizer settings."""

    seed: int = 7
    actor_lr: float = 1e-3
    critic_lr: float = 1e-3
    batch_size: int = 64
    gamma: float = 0.99
    tau: float = 0.005
    policy_noise: float = 0.015
    noise_clip: float = 0.03
    policy_delay: int = 2
    exploration_noise: float = 0.02
    replay_size: int = 500_000
    warmup_steps: int = 1280
    actor_freeze_steps: int = 25_000
    success_sample_bias: float = 4.0
    success_replay_min_zone_clearance: float = 30.0
    success_primary_min_zone_clearance: float = 80.0
    success_min_zone_clearance: float = 30.0
    near_goal_sample_bias: float = 2.0
    near_goal_radius: float = 250.0
    success_replay_fraction: float = 0.25
    success_batch_fraction: float = 0.25
    actor_grad_clip_norm: float | None = 1.0
    actor_rl_scale_alpha: float = 2.5
    terminal_geo_regularization_enabled: bool = True
    terminal_geo_radius: float = 250.0
    terminal_geo_lambda: float = 3000.0
    terminal_geo_safe_clearance: float = 40.0
    noise_decay_fraction: float = 0.5
    exploration_noise_final: float = 0.005
    policy_noise_final: float = 0.006
    noise_clip_final: float = 0.012
    bc_epochs: int = 10
    snn_time_window: int = 4
    snn_backend: str = 'torch'
    hidden_dim: int = 128
    critic_grad_clip_norm: float | None = None
    device: str = 'cpu'


@dataclass(slots=True)
class ExperimentConfig:
    """Top-level config container."""

    scenario: ScenarioConfig = field(default_factory=ScenarioConfig)
    rewards: RewardConfig = field(default_factory=RewardConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    output_dir: Path = Path('outputs')
    data_dir: Path = Path('data')

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload['output_dir'] = str(self.output_dir)
        payload['data_dir'] = str(self.data_dir)
        return payload
