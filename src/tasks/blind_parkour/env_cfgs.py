"""Environment configurations for Stage 3A pure-proprioceptive atomic parkour tasks."""

from __future__ import annotations

from copy import deepcopy
import math
from typing import Any, Callable, Sequence

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import (
  ContactMatch,
  ContactSensorCfg,
  GridPatternCfg,
  ObjRef,
  RayCastSensorCfg,
  RingPatternCfg,
  TerrainHeightSensorCfg,
)
from mjlab.terrains import TerrainEntityCfg

from src.experiment_control.blind_training import validate_blind_actor_config
import src.tasks.velocity.mdp as vel_mdp
from src.tasks.velocity.config.go2.env_cfgs import HIMloco_Go2_env_cfg

from . import crawl_mdp
from . import drop_mdp
from . import fall_mdp
from . import gauntlet_mdp
from . import jump_mdp
from . import mdp as climb_mdp
from .crawl_terrains import (
  make_blind_crawl_terrain_generator_cfg,
  make_eval_crawl_terrain_generator_cfg,
)
from .drop_terrains import (
  make_blind_drop_terrain_generator_cfg,
  make_eval_drop_terrain_generator_cfg,
)
from .fall_terrains import (
  DEFAULT_FALL_PATCH_SIZE,
  DEFAULT_FALL_SPAWN_X_M,
  make_blind_fall_recovery_terrain_generator_cfg,
  make_eval_fall_recovery_terrain_generator_cfg,
)
from .gauntlet_terrains import (
  DEFAULT_GAUNTLET_PATCH_SIZE,
  DEFAULT_GAUNTLET_SPAWN_X_M,
  make_eval_gauntlet_terrain_generator_cfg,
)
from .jump_terrains import (
  make_blind_jump_terrain_generator_cfg,
  make_eval_jump_terrain_generator_cfg,
)
from .terrains import (
  DEFAULT_PATCH_SIZE,
  DEFAULT_SPAWN_X_M,
  make_blind_platform_terrain_generator_cfg,
  make_eval_platform_terrain_generator_cfg,
)


def _configure_shared_parkour_sensors_and_obs(
  cfg: ManagerBasedRlEnvCfg,
  *,
  play: bool,
  deterministic_spawn: bool,
  privileged_obs_term_name: str,
  privileged_obs_func: Callable[..., Any],
  base_contact_threshold_n: float = 2.0,
) -> dict[str, RewardTermCfg]:
  """Attach shared aux/crash sensors, strict 47x24 actor + 273D critic obs, events, and base rewards."""
  sensor_names = {s.name for s in (cfg.scene.sensors or ())}
  extra_sensors = []
  if "him_base_height_scan" not in sensor_names:
    extra_sensors.append(
      RayCastSensorCfg(
        name="him_base_height_scan",
        frame=ObjRef(type="body", name="base_link", entity="robot"),
        ray_alignment="yaw",
        pattern=GridPatternCfg(size=(0.625, 0.50), resolution=0.0625),
        max_distance=5.0,
        exclude_parent_body=True,
        include_geom_groups=(0,),
      )
    )
  if "knee_height_scan" not in sensor_names:
    extra_sensors.append(
      TerrainHeightSensorCfg(
        name="knee_height_scan",
        frame=tuple(
          ObjRef(type="body", name=f"{leg}_calf", entity="robot")
          for leg in ("FR", "FL", "RR", "RL")
        ),
        ray_alignment="yaw",
        pattern=RingPatternCfg.single_ring(radius=0.05, num_samples=4),
        max_distance=1.0,
        exclude_parent_body=True,
        include_geom_groups=(0,),
        reduction="min",
      )
    )
  if "base_ground_touch" not in sensor_names:
    extra_sensors.append(
      ContactSensorCfg(
        name="base_ground_touch",
        primary=ContactMatch(
          mode="geom",
          entity="robot",
          pattern=(r"base\d*_collision", r".*_hip_collision"),
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="none",
        num_slots=1,
        history_length=4,
      )
    )
  if extra_sensors:
    cfg.scene.sensors = tuple(cfg.scene.sensors or ()) + tuple(extra_sensors)

  cfg.observations = deepcopy(cfg.observations)
  phase_params = {"period": 0.6, "command_name": "twist"}
  for group_name, group_cfg in cfg.observations.items():
    if "phase" in group_cfg.terms and group_cfg.terms["phase"] is not None:
      group_cfg.terms["phase"].func = vel_mdp.phase_for_commanded_motion
      group_cfg.terms["phase"].params = dict(phase_params)
  cfg.observations["actor"].history_length = 24
  cfg.observations["actor"].enable_corruption = not play

  knee_height_term = ObservationTermCfg(
    func=vel_mdp.scaled_terrain_height,
    params={"sensor_name": "knee_height_scan", "max_height": 0.5},
  )
  terrain_plane_term = ObservationTermCfg(
    func=vel_mdp.body_terrain_plane_features,
    params={"sensor_name": "him_base_height_scan"},
  )
  cfg.observations["critic"].terms["knee_height_scaled"] = deepcopy(knee_height_term)
  cfg.observations["critic"].terms["terrain_plane_body"] = deepcopy(terrain_plane_term)
  cfg.observations["critic"].terms[privileged_obs_term_name] = ObservationTermCfg(
    func=privileged_obs_func,
    params={"command_name": "twist"},
  )
  cfg.observations["aux_state"] = ObservationGroupCfg(
    terms={
      "foot_contact": ObservationTermCfg(
        func=vel_mdp.foot_contact,
        params={"sensor_name": "feet_ground_contact"},
      ),
      "foot_height_scaled": ObservationTermCfg(
        func=vel_mdp.scaled_terrain_height,
        params={"sensor_name": "foot_height_scan", "max_height": 0.5},
      ),
      "knee_height_scaled": deepcopy(knee_height_term),
      "terrain_plane_body": deepcopy(terrain_plane_term),
    },
    concatenate_terms=True,
    enable_corruption=False,
    history_length=0,
  )

  # Enforce strict pure-proprioceptive actor contract immediately on construction.
  validate_blind_actor_config(cfg)

  cfg.events = deepcopy(cfg.events)
  if play or deterministic_spawn:
    cfg.events["reset_base"].params["pose_range"] = {
      "x": (0.0, 0.0),
      "y": (0.0, 0.0),
      "z": (0.0, 0.0),
      "yaw": (0.0, 0.0),
    }
    cfg.events.pop("push_robot", None)
    cfg.events.pop("randomize_terrain", None)
  else:
    cfg.events["reset_base"].params["pose_range"] = {
      "x": (-0.30, 0.30),
      "y": (-0.25, 0.25),
      "z": (0.0, 0.0),
      "yaw": (-0.18, 0.18),
    }
    if "push_robot" in cfg.events:
      cfg.events["push_robot"].interval_range_s = (8.0, 12.0)
      cfg.events["push_robot"].params["velocity_range"] = {
        "x": (-0.35, 0.35),
        "y": (-0.35, 0.35),
        "z": (0.0, 0.0),
        "roll": (0.0, 0.0),
        "pitch": (0.0, 0.0),
        "yaw": (0.0, 0.0),
      }
  if "foot_friction" in cfg.events:
    cfg.events["foot_friction"].params["ranges"] = (0.50, 0.80)

  kept_base_rewards: dict[str, RewardTermCfg] = {}
  for name, weight in (
    ("track_angular_velocity", 0.6),
    ("body_ang_vel", -0.05),
    ("joint_acc_l2", -2.5e-7),
    ("joint_pos_limits", -0.5),
    ("action_rate_l2", -0.015),
    ("foot_slip", -0.15),
    ("soft_landing", -0.001),
    ("is_terminated", -200.0),
  ):
    if name in cfg.rewards:
      term = deepcopy(cfg.rewards[name])
      term.weight = weight
      kept_base_rewards[name] = term

  cfg.terminations = {
    "time_out": TerminationTermCfg(func=envs_mdp.time_out, time_out=True),
    "fell_over": TerminationTermCfg(
      func=envs_mdp.bad_orientation,
      params={"limit_angle": math.radians(75.0)},
    ),
    "base_ground_contact": TerminationTermCfg(
      func=vel_mdp.illegal_contact,
      params={"sensor_name": "base_ground_touch", "force_threshold": base_contact_threshold_n},
    ),
    "thigh_ground_contact": TerminationTermCfg(
      func=vel_mdp.illegal_contact,
      params={"sensor_name": "thigh_ground_touch", "force_threshold": 1.0},
    ),
    "leg_self_collision": TerminationTermCfg(
      func=vel_mdp.illegal_contact,
      params={"sensor_name": "leg_self_contact", "force_threshold": 0.0},
    ),
  }

  cfg.episode_length_s = 12.0
  cfg.sim.nconmax = max(int(cfg.sim.nconmax or 0), 45)
  cfg.sim.njmax = max(int(cfg.sim.njmax or 0), 1500)
  return kept_base_rewards


def unitree_go2_blind_platform_climb_env_cfg(
  play: bool = False,
  *,
  eval_heights_m: Sequence[float] | None = None,
  num_rows: int = 10,
  num_cols: int = 4,
  min_height_m: float = 0.15,
  max_height_m: float = 0.40,
  seed: int = 42,
) -> ManagerBasedRlEnvCfg:
  """Create the 100% pure-proprioceptive Unitree Go2 commanded sequential platform climb env config (Skill #1)."""
  cfg = HIMloco_Go2_env_cfg(play=play, reward_profile="paper_stable_rest_laplace_v37")

  if eval_heights_m is not None:
    terrain_gen = make_eval_platform_terrain_generator_cfg(
      eval_heights_m,
      patch_size=DEFAULT_PATCH_SIZE,
      seed=seed,
    )
    max_init_level = 0
  else:
    terrain_gen = make_blind_platform_terrain_generator_cfg(
      curriculum=True,
      num_rows=num_rows,
      num_cols=num_cols,
      min_height_m=min_height_m,
      max_height_m=max_height_m,
      target_band_start=0.60,
      target_band_low_m=min(0.28, max_height_m),
      patch_size=DEFAULT_PATCH_SIZE,
      seed=seed,
    )
    max_init_level = 2

  cfg.scene.terrain = TerrainEntityCfg(
    terrain_type="generator",
    terrain_generator=terrain_gen,
    max_init_terrain_level=max_init_level,
  )
  eval_mode = play or (eval_heights_m is not None)
  cfg.commands = {
    "twist": climb_mdp.PlatformClimbCommandCfg(
      entity_name="robot",
      foot_site_names=climb_mdp.DEFAULT_FOOT_SITE_NAMES,
      patch_size=DEFAULT_PATCH_SIZE,
      spawn_x_m=DEFAULT_SPAWN_X_M,
      deterministic_trigger=eval_mode,
      resampling_time_range=(20.0, 20.0),
      debug_vis=False,
    )
  }

  kept_base_rewards = _configure_shared_parkour_sensors_and_obs(
    cfg,
    play=play,
    deterministic_spawn=eval_heights_m is not None,
    privileged_obs_term_name="platform_privileged_state",
    privileged_obs_func=climb_mdp.platform_privileged_state,
  )

  # Dedicated per-part climb contact sensors (keep shared base_ground_touch & thigh_ground_touch intact).
  sensor_names = {s.name for s in (cfg.scene.sensors or ())}
  climb_sensors = []
  for name, pattern in (
    ("hip_ground_touch", r".*_hip_collision"),
    ("head_lidar_touch", (r"base2_collision", r"base3_collision")),
    ("base_torso_touch", r"base1_collision"),
  ):
    if name not in sensor_names:
      climb_sensors.append(
        ContactSensorCfg(
          name=name,
          primary=ContactMatch(mode="geom", entity="robot", pattern=pattern),
          secondary=ContactMatch(mode="body", pattern="terrain"),
          fields=("found", "force"),
          reduce="none",
          num_slots=1,
          history_length=4,
        )
      )
  if climb_sensors:
    cfg.scene.sensors = tuple(cfg.scene.sensors or ()) + tuple(climb_sensors)

  if "track_angular_velocity" in kept_base_rewards:
    kept_base_rewards["track_angular_velocity"].weight = 1.2

  cfg.rewards = {
    **kept_base_rewards,
    "climb_forward_velocity": RewardTermCfg(
      func=climb_mdp.climb_forward_velocity,
      weight=2.4,
      params={"command_name": "twist", "std": 0.25},
    ),
    "climb_elevation_progress": RewardTermCfg(
      func=climb_mdp.climb_elevation_progress,
      weight=2.5,
      params={"command_name": "twist", "approach_window_m": 0.80},
    ),
    "front_leg_lift_at_wall": RewardTermCfg(
      func=climb_mdp.front_leg_lift_at_wall,
      weight=2.2,
      params={"command_name": "twist", "pre_step_window_m": 0.80, "post_step_window_m": 0.35},
    ),
    "rear_leg_pullup_clearance": RewardTermCfg(
      func=climb_mdp.rear_leg_pullup_clearance,
      weight=1.6,
      params={"command_name": "twist"},
    ),
    "platform_mounted_hold": RewardTermCfg(
      func=climb_mdp.platform_mounted_hold,
      weight=3.0,
      params={"command_name": "twist"},
    ),
    "post_mount_flat_recovery": RewardTermCfg(
      func=climb_mdp.post_mount_flat_recovery,
      weight=1.5,
      params={"command_name": "twist"},
    ),
    "lateral_corridor_centering": RewardTermCfg(
      func=climb_mdp.lateral_corridor_centering,
      weight=-2.0,
    ),
    "wall_yaw_alignment": RewardTermCfg(
      func=climb_mdp.wall_yaw_alignment,
      weight=-1.5,
      params={"command_name": "twist"},
    ),
    "climb_shell_contact_penalty": RewardTermCfg(
      func=climb_mdp.climb_shell_contact_penalty,
      weight=-1.0,
      params={
        "torso_sensor_name": "base_torso_touch",
        "head_sensor_name": "head_lidar_touch",
        "force_deadzone_n": 10.0,
        "force_scale_n": 50.0,
        "rebound_vx_thresh": -0.35,
      },
    ),
  }

  if not eval_mode:
    cfg.events["reset_base"] = EventTermCfg(
      func=climb_mdp.reset_platform_approach_pose,
      mode="reset",
      params={},
    )

  cfg.terminations["hip_ground_contact"] = TerminationTermCfg(
    func=vel_mdp.illegal_contact,
    params={"sensor_name": "hip_ground_touch", "force_threshold": 2.0},
  )
  cfg.terminations["thigh_ground_contact"] = TerminationTermCfg(
    func=climb_mdp.illegal_climb_post_mount_contact,
    params={
      "command_name": "twist",
      "sensor_name": "thigh_ground_touch",
      "force_threshold": 1.0,
    },
  )
  cfg.terminations["base_ground_contact"] = TerminationTermCfg(
    func=climb_mdp.illegal_climb_base_contact,
    params={
      "command_name": "twist",
      "base_sensor_name": "base_ground_touch",
      "torso_sensor_name": "base_torso_touch",
      "head_sensor_name": "head_lidar_touch",
      "force_threshold": 2.0,
      "climb_torso_force_threshold": 80.0,
      "climb_head_force_threshold": 40.0,
    },
  )
  cfg.terminations["climb_completed"] = TerminationTermCfg(
    func=climb_mdp.climb_completed_timeout,
    time_out=True,
    params={"command_name": "twist", "runout_hold_s": 6.0 if eval_mode else 1.50},
  )
  cfg.terminations["out_of_climb_corridor"] = TerminationTermCfg(
    func=climb_mdp.out_of_climb_corridor,
    params={"command_name": "twist"},
  )
  cfg.episode_length_s = 14.0 if eval_mode else 12.0
  cfg.sim.nconmax = max(int(cfg.sim.nconmax or 0), 80)

  if play or eval_heights_m is not None:
    cfg.curriculum = {}
  else:
    cfg.curriculum = {
      "terrain_levels": CurriculumTermCfg(
        func=climb_mdp.platform_climb_terrain_levels,
        params={
          "command_name": "twist",
          "replay_prob": 0.20,
          "top_stay_prob": 0.65,
        },
      )
    }
  return cfg


def unitree_go2_blind_drop_recovery_env_cfg(
  play: bool = False,
  *,
  eval_heights_m: Sequence[float] | None = None,
  num_rows: int = 10,
  num_cols: int = 4,
  max_height_m: float = 0.50,
  seed: int = 42,
) -> ManagerBasedRlEnvCfg:
  """Create the 100% pure-proprioceptive Unitree Go2 blind drop recovery env config (Skill #2)."""
  cfg = HIMloco_Go2_env_cfg(play=play, reward_profile="paper_stable_rest_laplace_v37")

  if eval_heights_m is not None:
    terrain_gen = make_eval_drop_terrain_generator_cfg(
      eval_heights_m,
      patch_size=DEFAULT_PATCH_SIZE,
      seed=seed,
    )
    max_init_level = 0
  else:
    terrain_gen = make_blind_drop_terrain_generator_cfg(
      curriculum=True,
      num_rows=num_rows,
      num_cols=num_cols,
      min_height_m=0.12,
      max_height_m=max_height_m,
      patch_size=DEFAULT_PATCH_SIZE,
      seed=seed,
    )
    max_init_level = 1

  cfg.scene.terrain = TerrainEntityCfg(
    terrain_type="generator",
    terrain_generator=terrain_gen,
    max_init_terrain_level=max_init_level,
  )
  cfg.commands = {
    "twist": drop_mdp.DropRecoveryCommandCfg(
      entity_name="robot",
      foot_site_names=drop_mdp.DEFAULT_FOOT_SITE_NAMES,
      patch_size=DEFAULT_PATCH_SIZE,
      spawn_x_m=DEFAULT_SPAWN_X_M,
      resampling_time_range=(20.0, 20.0),
      debug_vis=False,
    )
  }

  kept_base_rewards = _configure_shared_parkour_sensors_and_obs(
    cfg,
    play=play,
    deterministic_spawn=eval_heights_m is not None,
    privileged_obs_term_name="drop_privileged_state",
    privileged_obs_func=drop_mdp.drop_privileged_state,
  )

  cfg.rewards = {
    **kept_base_rewards,
    "drop_forward_velocity": RewardTermCfg(
      func=drop_mdp.drop_forward_velocity,
      weight=2.0,
      params={"command_name": "twist", "std": 0.35},
    ),
    "edge_commit_progress": RewardTermCfg(
      func=drop_mdp.edge_commit_progress,
      weight=2.2,
      params={"command_name": "twist"},
    ),
    "airborne_pitch_leveling": RewardTermCfg(
      func=drop_mdp.airborne_pitch_leveling,
      weight=1.6,
      params={"command_name": "twist"},
    ),
    "proactive_foot_reach_airborne": RewardTermCfg(
      func=drop_mdp.proactive_foot_reach_airborne,
      weight=1.4,
      params={"command_name": "twist"},
    ),
    "landing_impact_absorption": RewardTermCfg(
      func=drop_mdp.landing_impact_absorption,
      weight=-1.4,
    ),
    "post_landing_stabilization_hold": RewardTermCfg(
      func=drop_mdp.post_landing_stabilization_hold,
      weight=3.0,
      params={"command_name": "twist"},
    ),
    "lateral_drop_corridor_centering": RewardTermCfg(
      func=drop_mdp.lateral_drop_corridor_centering,
      weight=-0.5,
    ),
    "post_landing_soft_rebound": RewardTermCfg(
      func=drop_mdp.post_landing_soft_rebound,
      weight=1.5,
      params={"command_name": "twist"},
    ),
  }

  eval_mode = play or (eval_heights_m is not None)
  cfg.terminations["drop_completed"] = TerminationTermCfg(
    func=drop_mdp.drop_completed_timeout,
    time_out=True,
    params={"command_name": "twist", "runout_hold_s": 6.0 if eval_mode else 1.50},
  )
  cfg.terminations["out_of_drop_corridor"] = TerminationTermCfg(
    func=drop_mdp.out_of_drop_corridor,
    params={"command_name": "twist"},
  )

  if play or eval_heights_m is not None:
    cfg.curriculum = {}
  else:
    cfg.curriculum = {
      "terrain_levels": CurriculumTermCfg(
        func=drop_mdp.drop_recovery_terrain_levels,
        params={"command_name": "twist"},
      )
    }
  return cfg


def unitree_go2_blind_command_jump_env_cfg(
  play: bool = False,
  *,
  eval_widths_m: Sequence[float] | None = None,
  num_rows: int = 10,
  num_cols: int = 4,
  max_width_m: float = 0.60,
  seed: int = 42,
) -> ManagerBasedRlEnvCfg:
  """Create the 100% pure-proprioceptive Unitree Go2 blind commanded jump env config (Skill #3)."""
  cfg = HIMloco_Go2_env_cfg(play=play, reward_profile="paper_stable_rest_laplace_v37")

  if eval_widths_m is not None:
    terrain_gen = make_eval_jump_terrain_generator_cfg(
      eval_widths_m,
      patch_size=DEFAULT_PATCH_SIZE,
      seed=seed,
    )
    max_init_level = 0
  else:
    terrain_gen = make_blind_jump_terrain_generator_cfg(
      curriculum=True,
      num_rows=num_rows,
      num_cols=num_cols,
      min_width_m=0.18,
      max_width_m=max_width_m,
      patch_size=DEFAULT_PATCH_SIZE,
      seed=seed,
    )
    max_init_level = 1

  cfg.scene.terrain = TerrainEntityCfg(
    terrain_type="generator",
    terrain_generator=terrain_gen,
    max_init_terrain_level=max_init_level,
  )
  eval_mode = play or (eval_widths_m is not None)
  cfg.commands = {
    "twist": jump_mdp.CommandJumpCommandCfg(
      entity_name="robot",
      foot_site_names=jump_mdp.DEFAULT_FOOT_SITE_NAMES,
      patch_size=DEFAULT_PATCH_SIZE,
      spawn_x_m=DEFAULT_SPAWN_X_M,
      deterministic_trigger=eval_mode,
      resampling_time_range=(20.0, 20.0),
      debug_vis=False,
    )
  }

  kept_base_rewards = _configure_shared_parkour_sensors_and_obs(
    cfg,
    play=play,
    deterministic_spawn=eval_widths_m is not None,
    privileged_obs_term_name="jump_privileged_state",
    privileged_obs_func=jump_mdp.jump_privileged_state,
  )

  cfg.rewards = {
    **kept_base_rewards,
    "jump_forward_velocity": RewardTermCfg(
      func=jump_mdp.jump_forward_velocity,
      weight=2.0,
      params={"command_name": "twist", "std": 0.35},
    ),
    "jump_takeoff_impulse": RewardTermCfg(
      func=jump_mdp.jump_takeoff_impulse,
      weight=1.8,
      params={"command_name": "twist"},
    ),
    "jump_airborne_clearance": RewardTermCfg(
      func=jump_mdp.jump_airborne_clearance,
      weight=1.6,
      params={"command_name": "twist"},
    ),
    "jump_gap_cross_progress": RewardTermCfg(
      func=jump_mdp.jump_gap_cross_progress,
      weight=2.4,
      params={"command_name": "twist"},
    ),
    "jump_landing_impact_absorption": RewardTermCfg(
      func=drop_mdp.landing_impact_absorption,
      weight=-1.4,
    ),
    "post_jump_landing_hold": RewardTermCfg(
      func=jump_mdp.post_jump_landing_hold,
      weight=3.0,
      params={"command_name": "twist"},
    ),
    "lateral_jump_corridor_centering": RewardTermCfg(
      func=jump_mdp.lateral_jump_corridor_centering,
      weight=-0.5,
    ),
    "post_jump_soft_rebound": RewardTermCfg(
      func=jump_mdp.post_jump_soft_rebound,
      weight=1.5,
      params={"command_name": "twist"},
    ),
  }

  cfg.terminations["fell_into_gap"] = TerminationTermCfg(
    func=jump_mdp.fell_into_gap,
    params={"command_name": "twist"},
  )
  cfg.terminations["jump_completed"] = TerminationTermCfg(
    func=jump_mdp.jump_completed_timeout,
    time_out=True,
    params={"command_name": "twist", "runout_hold_s": 6.0 if eval_mode else 1.50},
  )
  cfg.terminations["out_of_jump_corridor"] = TerminationTermCfg(
    func=jump_mdp.out_of_jump_corridor,
    params={"command_name": "twist"},
  )

  if eval_mode:
    cfg.curriculum = {}
  else:
    cfg.curriculum = {
      "terrain_levels": CurriculumTermCfg(
        func=jump_mdp.jump_terrain_levels,
        params={"command_name": "twist"},
      )
    }
  return cfg


def unitree_go2_blind_crawl_env_cfg(
  play: bool = False,
  *,
  eval_clearances_m: Sequence[float] | None = None,
  num_rows: int = 10,
  num_cols: int = 4,
  min_clearance_m: float = 0.26,
  seed: int = 42,
) -> ManagerBasedRlEnvCfg:
  """Create the 100% pure-proprioceptive Unitree Go2 blind overhead crawl env config (Skill #4)."""
  cfg = HIMloco_Go2_env_cfg(play=play, reward_profile="paper_stable_rest_laplace_v37")

  if eval_clearances_m is not None:
    terrain_gen = make_eval_crawl_terrain_generator_cfg(
      eval_clearances_m,
      patch_size=DEFAULT_PATCH_SIZE,
      seed=seed,
    )
    max_init_level = 0
  else:
    terrain_gen = make_blind_crawl_terrain_generator_cfg(
      curriculum=True,
      num_rows=num_rows,
      num_cols=num_cols,
      max_clearance_m=0.40,
      min_clearance_m=min_clearance_m,
      patch_size=DEFAULT_PATCH_SIZE,
      seed=seed,
    )
    max_init_level = 1

  cfg.scene.terrain = TerrainEntityCfg(
    terrain_type="generator",
    terrain_generator=terrain_gen,
    max_init_terrain_level=max_init_level,
  )
  eval_mode = play or (eval_clearances_m is not None)
  cfg.commands = {
    "twist": crawl_mdp.CommandCrawlCommandCfg(
      entity_name="robot",
      foot_site_names=crawl_mdp.DEFAULT_FOOT_SITE_NAMES,
      patch_size=DEFAULT_PATCH_SIZE,
      spawn_x_m=DEFAULT_SPAWN_X_M,
      deterministic_trigger=eval_mode,
      resampling_time_range=(20.0, 20.0),
      debug_vis=False,
    )
  }

  kept_base_rewards = _configure_shared_parkour_sensors_and_obs(
    cfg,
    play=play,
    deterministic_spawn=eval_clearances_m is not None,
    privileged_obs_term_name="crawl_privileged_state",
    privileged_obs_func=crawl_mdp.crawl_privileged_state,
  )

  cfg.rewards = {
    **kept_base_rewards,
    "crawl_forward_velocity": RewardTermCfg(
      func=crawl_mdp.crawl_forward_velocity,
      weight=2.0,
      params={"command_name": "twist", "std": 0.25},
    ),
    "crawl_target_height_tracking": RewardTermCfg(
      func=crawl_mdp.crawl_target_height_tracking,
      weight=2.6,
      params={"command_name": "twist", "std": 0.045},
    ),
    "crawl_tunnel_progress": RewardTermCfg(
      func=crawl_mdp.crawl_tunnel_progress,
      weight=2.2,
      params={"command_name": "twist"},
    ),
    "crawl_posture_leveling": RewardTermCfg(
      func=crawl_mdp.crawl_posture_leveling,
      weight=1.4,
    ),
    "crawl_overhead_clearance_margin": RewardTermCfg(
      func=crawl_mdp.crawl_overhead_clearance_margin,
      weight=-6.0,
      params={"command_name": "twist"},
    ),
    "post_crawl_standup_hold": RewardTermCfg(
      func=crawl_mdp.post_crawl_standup_hold,
      weight=2.5,
      params={"command_name": "twist"},
    ),
    "lateral_crawl_corridor_centering": RewardTermCfg(
      func=crawl_mdp.lateral_crawl_corridor_centering,
      weight=-0.5,
    ),
  }

  cfg.terminations["crawl_completed"] = TerminationTermCfg(
    func=crawl_mdp.crawl_completed_timeout,
    time_out=True,
    params={"command_name": "twist", "runout_hold_s": 6.0 if eval_mode else 1.50},
  )
  cfg.terminations["out_of_crawl_corridor"] = TerminationTermCfg(
    func=crawl_mdp.out_of_crawl_corridor,
    params={"command_name": "twist"},
  )

  if eval_mode:
    cfg.episode_length_s = 16.5
    cfg.curriculum = {}
  else:
    cfg.curriculum = {
      "terrain_levels": CurriculumTermCfg(
        func=crawl_mdp.crawl_terrain_levels,
        params={"command_name": "twist"},
      )
    }
  return cfg


def unitree_go2_blind_fall_recovery_env_cfg(
  play: bool = False,
  *,
  eval_roll_deg: Sequence[float] | None = None,
  num_rows: int = 10,
  num_cols: int = 4,
  seed: int = 42,
) -> ManagerBasedRlEnvCfg:
  """Create the 100% pure-proprioceptive Unitree Go2 blind fall-recovery env config (Skill #5)."""
  cfg = HIMloco_Go2_env_cfg(play=play, reward_profile="paper_stable_rest_laplace_v37")

  if eval_roll_deg is not None:
    eval_roll_tuple: tuple[float, ...] | None = tuple(float(x) for x in eval_roll_deg)
    terrain_gen = make_eval_fall_recovery_terrain_generator_cfg(
      eval_roll_tuple,
      patch_size=DEFAULT_FALL_PATCH_SIZE,
      seed=seed,
    )
    max_init_level = 0
  else:
    eval_roll_tuple = None
    terrain_gen = make_blind_fall_recovery_terrain_generator_cfg(
      curriculum=True,
      num_rows=num_rows,
      num_cols=num_cols,
      patch_size=DEFAULT_FALL_PATCH_SIZE,
      seed=seed,
    )
    max_init_level = 1

  cfg.scene.terrain = TerrainEntityCfg(
    terrain_type="generator",
    terrain_generator=terrain_gen,
    max_init_terrain_level=max_init_level,
  )
  eval_mode = play or (eval_roll_tuple is not None)
  cfg.commands = {
    "twist": fall_mdp.FallRecoveryCommandCfg(
      entity_name="robot",
      foot_sensor_name="feet_ground_contact",
      patch_size=DEFAULT_FALL_PATCH_SIZE,
      spawn_x_m=DEFAULT_FALL_SPAWN_X_M,
      eval_roll_deg=eval_roll_tuple,
      deterministic_command=eval_mode,
      resampling_time_range=(20.0, 20.0),
      debug_vis=False,
    )
  }

  kept_base_rewards = _configure_shared_parkour_sensors_and_obs(
    cfg,
    play=play,
    deterministic_spawn=eval_mode,
    privileged_obs_term_name="fall_recovery_privileged_state",
    privileged_obs_func=fall_mdp.fall_recovery_privileged_state,
  )

  cfg.events.pop("reset_robot_joints", None)
  cfg.events["reset_base"] = EventTermCfg(
    func=fall_mdp.reset_fallen_pose,
    mode="reset",
    params={
      "eval_roll_deg": eval_roll_tuple,
      "deterministic": eval_mode,
    },
  )

  if "body_ang_vel" in kept_base_rewards:
    kept_base_rewards["body_ang_vel"].weight = -0.015

  cfg.rewards = {
    **kept_base_rewards,
    "recovery_upright_orientation": RewardTermCfg(
      func=fall_mdp.recovery_upright_orientation,
      weight=3.0,
    ),
    "recovery_base_height": RewardTermCfg(
      func=fall_mdp.recovery_base_height,
      weight=2.5,
      params={"command_name": "twist", "target_height_m": 0.32, "std": 0.06},
    ),
    "recovery_foot_support": RewardTermCfg(
      func=fall_mdp.recovery_foot_support,
      weight=1.5,
      params={"command_name": "twist"},
    ),
    "recovery_stand_nominal_pose": RewardTermCfg(
      func=fall_mdp.recovery_stand_nominal_pose,
      weight=1.2,
    ),
    "recovery_post_stand_velocity": RewardTermCfg(
      func=fall_mdp.recovery_post_stand_velocity,
      weight=2.0,
      params={"command_name": "twist", "std": 0.25},
    ),
    "recovery_upper_contact_penalty": RewardTermCfg(
      func=fall_mdp.recovery_upper_contact_penalty,
      weight=-3.0,
    ),
    "recovery_leg_self_collision_penalty": RewardTermCfg(
      func=fall_mdp.recovery_leg_self_collision_penalty,
      weight=-3.0,
    ),
  }

  for name in (
    "fell_over",
    "base_ground_contact",
    "thigh_ground_contact",
    "leg_self_collision",
  ):
    cfg.terminations.pop(name, None)

  cfg.terminations["recovery_completed"] = TerminationTermCfg(
    func=fall_mdp.fall_recovery_completed_timeout,
    time_out=True,
    params={"command_name": "twist", "runout_hold_s": 10.0 if eval_mode else 1.50},
  )
  cfg.terminations["out_of_recovery_arena"] = TerminationTermCfg(
    func=fall_mdp.out_of_recovery_arena,
    params={"command_name": "twist"},
  )

  if eval_mode:
    cfg.episode_length_s = 13.5
    cfg.curriculum = {}
  else:
    cfg.curriculum = {
      "terrain_levels": CurriculumTermCfg(
        func=fall_mdp.fall_recovery_terrain_levels,
        params={"command_name": "twist"},
      )
    }

  validate_blind_actor_config(cfg)
  return cfg


def unitree_go2_blind_parkour_gauntlet_env_cfg(
  play: bool = False,
  *,
  courses: Sequence[str] = ("easy", "hard"),
  seed: int = 42,
) -> ManagerBasedRlEnvCfg:
  """Create the compiled 6-skill Stage II-A blind parkour gauntlet env config."""
  cfg = HIMloco_Go2_env_cfg(play=play, reward_profile="paper_stable_rest_laplace_v37")
  resolved_courses = gauntlet_mdp.resolve_gauntlet_courses(courses)
  course_names = tuple(spec.name for spec in resolved_courses)
  terrain_gen = make_eval_gauntlet_terrain_generator_cfg(
    course_names,
    patch_size=DEFAULT_GAUNTLET_PATCH_SIZE,
    seed=seed,
  )
  cfg.scene.terrain = TerrainEntityCfg(
    terrain_type="generator",
    terrain_generator=terrain_gen,
    max_init_terrain_level=0,
  )

  cfg.commands = {
    "twist": gauntlet_mdp.GauntletCommandCfg(
      entity_name="robot",
      foot_sensor_name="feet_ground_contact",
      patch_size=DEFAULT_GAUNTLET_PATCH_SIZE,
      spawn_x_m=DEFAULT_GAUNTLET_SPAWN_X_M,
      courses=resolved_courses,
      runout_done_s=5.0,
      resampling_time_range=(120.0, 120.0),
      debug_vis=False,
    )
  }

  kept_base_rewards = _configure_shared_parkour_sensors_and_obs(
    cfg,
    play=play,
    deterministic_spawn=True,
    privileged_obs_term_name="gauntlet_privileged_state",
    privileged_obs_func=gauntlet_mdp.gauntlet_privileged_state,
  )

  cfg.events.pop("reset_robot_joints", None)
  cfg.events["reset_base"] = EventTermCfg(
    func=gauntlet_mdp.reset_gauntlet_fallen_pose,
    mode="reset",
    params={"courses": course_names},
  )
  cfg.rewards = kept_base_rewards

  for name in (
    "fell_over",
    "base_ground_contact",
    "thigh_ground_contact",
    "leg_self_collision",
  ):
    cfg.terminations.pop(name, None)

  cfg.terminations["gauntlet_completed"] = TerminationTermCfg(
    func=gauntlet_mdp.gauntlet_completed_timeout,
    time_out=True,
    params={"command_name": "twist", "runout_hold_s": 5.0},
  )
  cfg.terminations["out_of_gauntlet_corridor"] = TerminationTermCfg(
    func=gauntlet_mdp.out_of_gauntlet_corridor,
    params={"command_name": "twist"},
  )

  cfg.episode_length_s = 70.0
  cfg.sim.nconmax = max(int(cfg.sim.nconmax or 0), 64)
  cfg.curriculum = {}
  validate_blind_actor_config(cfg)
  return cfg
