"""Explicit HIM reward variants for training and controlled ablations.

Profiles change rewards and provision their required terrain-height sensor.
They never alter observations, actuators, terminations, terrain, or commands.
"""

import math
from copy import deepcopy
from typing import Literal

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.sensor import GridPatternCfg, ObjRef, RayCastSensorCfg, RingPatternCfg, TerrainHeightSensorCfg

from . import observations, rewards

RewardProfile = Literal[
  "legacy", "standing_pose", "split_tracking", "revised", "revised_strong_action", "baseline_v2",
  "paper_aligned", "paper_stable_rest", "paper_stable_rest_laplace", "paper_stable_rest_laplace_v2",
  "paper_stable_rest_laplace_v3", "paper_stable_rest_laplace_v4", "paper_stable_rest_laplace_v5",
  "paper_stable_rest_laplace_v6", "paper_stable_rest_laplace_v7", "paper_stable_rest_laplace_v8",
  "paper_stable_rest_laplace_v9", "paper_stable_rest_laplace_v10", "paper_stable_rest_laplace_v11",
  "paper_stable_rest_laplace_v12", "paper_stable_rest_laplace_v13", "paper_stable_rest_laplace_v14",
  "paper_stable_rest_laplace_v15", "paper_stable_rest_laplace_v16", "paper_stable_rest_laplace_v17",
  "paper_stable_rest_laplace_v18", "paper_stable_rest_laplace_v19", "paper_stable_rest_laplace_v20",
  "paper_stable_rest_laplace_v21", "paper_stable_rest_laplace_v22", "paper_stable_rest_laplace_v23",
  "paper_stable_rest_laplace_v24", "paper_stable_rest_laplace_v25", "paper_stable_rest_laplace_v26",
  "paper_stable_rest_laplace_v27",
  "paper_stable_rest_laplace_v28",
  "paper_stable_rest_laplace_v29",
  "paper_stable_rest_laplace_v30",
  "paper_stable_rest_laplace_v31",
  "paper_stable_rest_laplace_v32",
  "paper_stable_rest_laplace_v33",
  "paper_stable_rest_laplace_v34",
  "paper_stable_rest_laplace_v35",
  "paper_stable_rest_laplace_v36",
  "paper_stable_rest_laplace_v37",
  "paper_stable_rest_laplace_v38",
  "natural_physics_v1",
  "natural_physics_v2",
  "natural_physics_v3",
  "adaptive_phase_v1",
  "clean_base_v1",
  "planar_v3", "planar_v3_balanced_yaw", "planar_v3_balanced_yaw_reciprocal_xy", "planar_v3_balanced_yaw_swing_limit",
]

# Go2 FK at the configured nominal joints gives a ground-to-base distance of
# 0.295 m (foot centres at -0.273 m, foot radius 0.022 m). A 0.30 m base target
# fits that stance; the -0.20 m body-frame foot target retains HIM's 0.10 m offset.
GO2_HIM_BASE_HEIGHT_TARGET = 0.30
GO2_HIM_FOOT_BODY_HEIGHT_TARGET = -0.20

_LOCAL_HIM_REWARD_WEIGHTS = {
  "track_linear_velocity": 1.0,
  "track_angular_velocity": 1.0,
  "body_orientation_l2": -1.0,
  "pose": 1.0,
  "body_ang_vel": -0.05,
  "angular_momentum": -0.025,
  "is_terminated": -200.0,
  "joint_acc_l2": -2.5e-7,
  "joint_pos_limits": -0.1,
  "action_rate_l2": -0.1,
  "foot_slip": -0.25,
  "soft_landing": -1e-3,
  "stand_still": -1.0,
  "terrain_progress": 0.1,
}
_PAPER_ONLY_REWARDS = ("joint_power", "base_height_l2", "smoothness_l2")


def _apply_paper_aligned_rewards(cfg: ManagerBasedRlEnvCfg) -> None:
  """HIM paper Table 5 and author equations, with Go2 stance geometry."""
  for term in cfg.rewards.values():
    term.weight = 0.0
  linear = cfg.rewards["track_linear_velocity"]
  linear.func = rewards.track_planar_velocity
  linear.params = {"command_name": "twist", "std": 0.5}
  linear.weight = 1.0
  angular = cfg.rewards["track_angular_velocity"]
  angular.func = rewards.track_yaw_velocity
  angular.params = {"command_name": "twist", "std": 0.5}
  angular.weight = 0.5
  cfg.rewards["body_orientation_l2"].weight = -0.2
  cfg.rewards["body_ang_vel"].func = rewards.roll_pitch_velocity_l2
  cfg.rewards["body_ang_vel"].weight = -0.05
  cfg.rewards["joint_acc_l2"].func = rewards.him_joint_acceleration_l2
  cfg.rewards["joint_acc_l2"].weight = -2.5e-7
  cfg.rewards["action_rate_l2"].weight = -0.01
  cfg.rewards["vertical_velocity_l2"] = RewardTermCfg(
    func=rewards.vertical_velocity_l2, weight=-2.0,
  )
  cfg.rewards["joint_power"] = RewardTermCfg(func=rewards.joint_power_l1, weight=-2e-5)
  cfg.rewards["base_height_l2"] = RewardTermCfg(
    func=rewards.base_height_above_terrain_l2, weight=-1.0,
    params={"target_height": GO2_HIM_BASE_HEIGHT_TARGET, "sensor_name": "him_base_height_scan"},
  )
  cfg.rewards["foot_clearance"] = RewardTermCfg(
    func=rewards.feet_clearance_body_frame, weight=-0.01,
    params={
      "target_height": GO2_HIM_FOOT_BODY_HEIGHT_TARGET,
      "asset_cfg": deepcopy(cfg.rewards["foot_slip"].params["asset_cfg"]),
    },
  )
  cfg.rewards["smoothness_l2"] = RewardTermCfg(func=envs_mdp.action_acc_l2, weight=-0.01)


def apply_him_reward_profile(cfg: ManagerBasedRlEnvCfg, profile: RewardProfile) -> None:
  """Apply a complete, repeatable profile, including restoration of old weights."""
  required = (
    "pose", "track_linear_velocity", "track_angular_velocity", "body_ang_vel",
    "angular_momentum", "body_orientation_l2", "action_rate_l2", "stand_still",
    "joint_acc_l2", "foot_slip",
  )
  if any(name not in cfg.rewards for name in required):
    raise ValueError("HIM reward profiles require the Go2 velocity reward configuration.")
  if profile == "clean_base_v1":
    # Clean standalone blind-locomotion base: pure physics-driven rewards/penalties,
    # zero clamps, zero deadzones, zero conditional gating switches, and symmetric L4 geometry.
    foot_slip_asset_cfg = deepcopy(cfg.rewards["foot_slip"].params["asset_cfg"])
    foot_clearance_asset_cfg = deepcopy(foot_slip_asset_cfg)
    body_orient_asset_cfg = deepcopy(cfg.rewards["body_orientation_l2"].params["asset_cfg"])
    body_ang_asset_cfg = deepcopy(cfg.rewards["body_ang_vel"].params["asset_cfg"])
    stand_still_asset_cfg = deepcopy(cfg.rewards["stand_still"].params["asset_cfg"])

    apply_him_reward_profile(cfg, "legacy")

    base_scan = RayCastSensorCfg(
      name="him_base_height_scan",
      frame=ObjRef(type="body", name="base_link", entity="robot"),
      ray_alignment="yaw",
      pattern=GridPatternCfg(size=(0.625, 0.50), resolution=0.0625),
      max_distance=5.0,
      exclude_parent_body=True,
      include_geom_groups=(0,),
    )
    knee_scan = TerrainHeightSensorCfg(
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
    sensors = tuple(
      s
      for s in (cfg.scene.sensors or ())
      if s.name not in ("him_base_height_scan", "knee_height_scan")
    ) + (base_scan, knee_scan)
    cfg.scene.sensors = sensors

    phase_params = {
      "command_name": "twist",
      "freq_base": 1.80,
      "freq_vel_gain": 0.80,
      "freq_min": 1.80,
      "freq_max": 3.50,
      "yaw_speed_radius": 0.30,
    }
    if hasattr(cfg, "observations") and isinstance(cfg.observations, dict):
      for group in ("actor", "critic"):
        grp = cfg.observations.get(group)
        if grp is not None and "phase" in grp.terms:
          grp.terms["phase"].func = observations.adaptive_gait_phase
          grp.terms["phase"].params = dict(phase_params)

    for term in cfg.rewards.values():
      term.weight = 0.0

    cfg.rewards["track_linear_velocity"].func = rewards.track_planar_velocity_laplace
    cfg.rewards["track_linear_velocity"].weight = 2.50
    cfg.rewards["track_linear_velocity"].params = {"command_name": "twist", "std": 0.45}

    cfg.rewards["planar_vel_error_norm"] = RewardTermCfg(
      func=rewards.planar_velocity_error_norm,
      weight=-0.80,
      params={"command_name": "twist"},
    )
    cfg.rewards["terrain_progress"] = RewardTermCfg(
      func=rewards.terrain_progress,
      weight=0.50,
      params={"command_name": "twist", "command_threshold": 0.0},
    )

    cfg.rewards["track_angular_velocity"].func = rewards.track_yaw_velocity_laplace
    cfg.rewards["track_angular_velocity"].weight = 1.50
    cfg.rewards["track_angular_velocity"].params = {"command_name": "twist", "std": 0.30}

    cfg.rewards["yaw_vel_error_abs"] = RewardTermCfg(
      func=rewards.yaw_velocity_error_abs,
      weight=-0.45,
      params={"command_name": "twist"},
    )

    cfg.rewards["foot_gait"] = RewardTermCfg(
      func=rewards.feet_gait_adaptive_phase,
      weight=0.75,
      params={
        "sensor_name": "feet_ground_contact",
        **phase_params,
        "duty_base": 0.58,
        "duty_vel_gain": 0.065,
        "duty_min": 0.46,
        "duty_max": 0.58,
        "transition_sigma": 0.05,
      },
    )
    cfg.rewards["foot_clearance"] = RewardTermCfg(
      func=rewards.feet_min_terrain_clearance,
      weight=-1.40,
      params={
        "target_height": 0.10,
        "height_sensor_name": "foot_height_scan",
        "command_name": "twist",
        "command_threshold": 0.0,
        "asset_cfg": foot_clearance_asset_cfg,
      },
    )
    cfg.rewards["knee_terrain_clearance"] = RewardTermCfg(
      func=rewards.knee_terrain_clearance_penalty,
      weight=-18.0,
      params={
        "min_clearance": 0.085,
        "sensor_name": "knee_height_scan",
        "command_name": None,
        "linear_weight": 0.0,
      },
    )

    cfg.rewards["base_height_l2"] = RewardTermCfg(
      func=rewards.base_normal_height_above_terrain_l2,
      weight=-1.50,
      params={
        "target_height": 0.315,
        "sensor_name": "him_base_height_scan",
        "max_slope": 0.85,
      },
    )
    cfg.rewards["body_orientation_l2"].func = rewards.terrain_orientation_l2
    cfg.rewards["body_orientation_l2"].weight = -0.60
    cfg.rewards["body_orientation_l2"].params = {
      "asset_cfg": body_orient_asset_cfg,
      "sensor_name": "him_base_height_scan",
      "max_slope": 0.85,
    }
    cfg.rewards["vertical_velocity_l2"] = RewardTermCfg(
      func=rewards.vertical_velocity_l2,
      weight=-0.60,
      params={},
    )
    cfg.rewards["body_ang_vel"].func = rewards.roll_pitch_velocity_l2
    cfg.rewards["body_ang_vel"].weight = -0.08
    cfg.rewards["body_ang_vel"].params = {"asset_cfg": body_ang_asset_cfg}

    cfg.rewards["soft_landing"] = RewardTermCfg(
      func=rewards.soft_landing,
      weight=-1.5e-3,
      params={
        "sensor_name": "feet_ground_contact",
        "command_name": "twist",
        "command_threshold": 0.0,
      },
    )
    cfg.rewards["foot_slip"].func = rewards.feet_slip
    cfg.rewards["foot_slip"].weight = -0.35
    cfg.rewards["foot_slip"].params = {
      "sensor_name": "feet_ground_contact",
      "command_name": "twist",
      "command_threshold": 0.0,
      "asset_cfg": foot_slip_asset_cfg,
    }
    cfg.rewards["joint_torques_l2"] = RewardTermCfg(
      func=envs_mdp.joint_torques_l2,
      weight=-1.5e-4,
      params={},
    )
    cfg.rewards["joint_power"] = RewardTermCfg(
      func=rewards.joint_power_l1,
      weight=-5.0e-4,
      params={},
    )
    cfg.rewards["joint_acc_l2"].func = rewards.him_joint_acceleration_l2
    cfg.rewards["joint_acc_l2"].weight = -5.0e-7
    cfg.rewards["joint_acc_l2"].params = {}

    cfg.rewards["action_rate_l2"].func = envs_mdp.action_rate_l2
    cfg.rewards["action_rate_l2"].weight = -0.012
    cfg.rewards["action_rate_l2"].params = {}

    cfg.rewards["smoothness_l2"] = RewardTermCfg(
      func=envs_mdp.action_acc_l2,
      weight=-0.004,
      params={},
    )
    cfg.rewards["joint_pos_limits"].func = envs_mdp.joint_pos_limits
    cfg.rewards["joint_pos_limits"].weight = -0.5
    cfg.rewards["joint_pos_limits"].params = {}

    cfg.rewards["stand_still"].func = rewards.stand_still_on_zero_command
    cfg.rewards["stand_still"].weight = -1.0
    cfg.rewards["stand_still"].params = {
      "command_name": "twist",
      "asset_cfg": stand_still_asset_cfg,
    }
    cfg.rewards["is_terminated"].func = envs_mdp.is_terminated
    cfg.rewards["is_terminated"].weight = -250.0
    cfg.rewards["is_terminated"].params = {}
    return
  if profile == "adaptive_phase_v1":
    # Speed-adaptive smooth continuous phase + deadzone-free tracking/anti-U-turn/clearance:
    # addresses v8_2@700's pronk/bound basin, forward onset flip, yaw scrubbing,
    # uphill 180-deg U-turns, and stairs stalling while keeping LP-ACRL aux sensors.
    apply_him_reward_profile(cfg, "natural_physics_v3")
    foot_clearance_asset_cfg = deepcopy(cfg.rewards["foot_slip"].params["asset_cfg"])
    stand_still_asset_cfg = deepcopy(cfg.rewards["stand_still"].params["asset_cfg"])

    phase_params = {
      "command_name": "twist",
      "freq_base": 1.80,
      "freq_vel_gain": 0.80,
      "freq_min": 1.80,
      "freq_max": 3.50,
      "yaw_speed_radius": 0.30,
    }
    if hasattr(cfg, "observations") and isinstance(cfg.observations, dict):
      for group in ("actor", "critic"):
        grp = cfg.observations.get(group)
        if grp is not None and "phase" in grp.terms:
          grp.terms["phase"].func = observations.adaptive_gait_phase
          grp.terms["phase"].params = dict(phase_params)

    cfg.rewards["track_linear_velocity"].func = rewards.track_planar_velocity_laplace
    cfg.rewards["track_linear_velocity"].weight = 2.40
    cfg.rewards["track_linear_velocity"].params = {"command_name": "twist", "std": 0.45}

    cfg.rewards["planar_velocity_error_l2"] = RewardTermCfg(
      func=rewards.planar_velocity_error_l2,
      weight=-0.85,
      params={"command_name": "twist", "max_error": 2.5},
    )
    cfg.rewards["terrain_progress"].weight = 0.60

    cfg.rewards["track_angular_velocity"].func = rewards.track_yaw_velocity_laplace
    cfg.rewards["track_angular_velocity"].weight = 1.40
    cfg.rewards["track_angular_velocity"].params = {"command_name": "twist", "std": 0.30}

    cfg.rewards["yaw_vel_error_l1norm"] = RewardTermCfg(
      func=rewards.yaw_vel_error_l1norm,
      weight=-0.50,
      params={"command_name": "twist", "max_error": 2.5},
    )
    cfg.rewards["heading_drift_penalty"] = RewardTermCfg(
      func=rewards.heading_drift_penalty,
      weight=-0.35,
      params={
        "command_name": "twist",
        "command_threshold": 0.10,
        "yaw_cmd_threshold": 0.05,
        "heading_deadzone": 0.0,
        "heading_scale": 1.0,
        "max_excess": 3.15,
      },
    )
    cfg.rewards["foot_gait"] = RewardTermCfg(
      func=rewards.feet_gait_adaptive_phase,
      weight=0.75,
      params={
        "sensor_name": "feet_ground_contact",
        **phase_params,
        "duty_base": 0.58,
        "duty_vel_gain": 0.065,
        "duty_min": 0.46,
        "duty_max": 0.58,
        "transition_sigma": 0.05,
      },
    )
    cfg.rewards["foot_clearance"] = RewardTermCfg(
      func=rewards.feet_min_terrain_clearance,
      weight=-1.50,
      params={
        "target_height": 0.085,
        "height_sensor_name": "foot_height_scan",
        "command_name": "twist",
        "command_threshold": 0.05,
        "asset_cfg": foot_clearance_asset_cfg,
      },
    )
    cfg.rewards["soft_landing"].weight = -1.5e-3
    cfg.rewards["joint_torques_l2"].weight = -1.5e-4
    cfg.rewards["joint_power"].weight = -5.0e-4
    cfg.rewards["joint_acc_l2"].weight = -5.0e-7
    cfg.rewards["action_rate_l2"].weight = -0.012
    cfg.rewards["smoothness_l2"].weight = -0.004
    cfg.rewards["foot_slip"].weight = -0.35
    cfg.rewards["foot_slip"].params["command_threshold"] = 0.01
    cfg.rewards["base_height_l2"].weight = -1.0
    cfg.rewards["base_height_l2"].params["target_height"] = 0.305
    cfg.rewards["vertical_velocity_l2"].weight = -0.60
    cfg.rewards["body_orientation_l2"].weight = -0.60
    cfg.rewards["body_ang_vel"].weight = -0.08
    cfg.rewards["joint_pos_limits"].weight = -0.5
    cfg.rewards["stand_still"].func = rewards.stand_still_on_zero_command
    cfg.rewards["stand_still"].weight = -1.0
    cfg.rewards["stand_still"].params = {
      "command_name": "twist",
      "asset_cfg": stand_still_asset_cfg,
    }
    cfg.rewards["is_terminated"].weight = -200.0
    return
  if profile == "natural_physics_v3":
    # Pure deadzone-free tracking + physical costs without standing freebies:
    # eliminates v8_1's coarse_std free reward at v=0 by combining Laplace tracking
    # with dense continuous planar_velocity_error_l2 and yaw_vel_error_l1norm.
    apply_him_reward_profile(cfg, "natural_physics_v2")
    cfg.rewards["track_linear_velocity"].func = rewards.track_planar_velocity_laplace
    cfg.rewards["track_linear_velocity"].weight = 2.0
    cfg.rewards["track_linear_velocity"].params = {"command_name": "twist", "std": 0.50}
    cfg.rewards["planar_velocity_error_l2"] = RewardTermCfg(
      func=rewards.planar_velocity_error_l2,
      weight=-0.65,
      params={"command_name": "twist", "max_error": 2.5},
    )
    cfg.rewards["terrain_progress"].weight = 0.50
    cfg.rewards["track_angular_velocity"].func = rewards.track_yaw_velocity_laplace
    cfg.rewards["track_angular_velocity"].weight = 0.80
    cfg.rewards["track_angular_velocity"].params = {"command_name": "twist", "std": 0.40}
    cfg.rewards["yaw_vel_error_l1norm"] = RewardTermCfg(
      func=rewards.yaw_vel_error_l1norm,
      weight=-0.25,
      params={"command_name": "twist", "max_error": 2.5},
    )
    return
  if profile == "natural_physics_v2":
    # Recalibrated clean physical-cost profile: keep zero clocks, zero deadzones,
    # and zero air-time windows from natural_physics_v1 while restoring smooth
    # multiscale/Laplace launch gradients and v7_0 action-jitter exploration budget.
    apply_him_reward_profile(cfg, "natural_physics_v1")
    cfg.rewards["track_linear_velocity"].func = rewards.track_planar_velocity_multiscale
    cfg.rewards["track_linear_velocity"].weight = 2.5
    cfg.rewards["track_linear_velocity"].params = {
      "command_name": "twist",
      "fine_std": 0.45,
      "coarse_std": 1.20,
      "fine_weight": 0.50,
    }
    cfg.rewards["track_angular_velocity"].func = rewards.track_yaw_velocity_laplace
    cfg.rewards["track_angular_velocity"].weight = 1.0
    cfg.rewards["track_angular_velocity"].params = {"command_name": "twist", "std": 0.40}
    cfg.rewards["terrain_progress"].weight = 0.50
    cfg.rewards["action_rate_l2"].weight = -0.01
    cfg.rewards["smoothness_l2"].weight = -0.0035
    cfg.rewards["joint_power"].weight = -6.0e-4
    return
  if profile == "natural_physics_v1":
    # Clean first-principles physical-cost reward profile: zero gait clocks,
    # zero deadzones, zero air-time windows. Preserve existing knee_height_scan
    # and entity asset configs while resetting all v38 artificial terms.
    knee_scan_existing = next(
      (deepcopy(s) for s in (cfg.scene.sensors or ()) if s.name == "knee_height_scan"),
      None,
    )
    foot_slip_asset_cfg = deepcopy(cfg.rewards["foot_slip"].params["asset_cfg"])
    body_orient_asset_cfg = deepcopy(cfg.rewards["body_orientation_l2"].params["asset_cfg"])
    body_ang_asset_cfg = deepcopy(cfg.rewards["body_ang_vel"].params["asset_cfg"])
    stand_still_asset_cfg = deepcopy(cfg.rewards["stand_still"].params["asset_cfg"])

    apply_him_reward_profile(cfg, "paper_aligned")

    base_scan = RayCastSensorCfg(
      name="him_base_height_scan",
      frame=ObjRef(type="body", name="base_link", entity="robot"),
      ray_alignment="yaw",
      pattern=GridPatternCfg(size=(0.625, 0.50), resolution=0.0625),
      max_distance=5.0,
      exclude_parent_body=True,
      include_geom_groups=(0,),
    )
    sensors = tuple(
      s
      for s in (cfg.scene.sensors or ())
      if s.name not in ("him_base_height_scan", "knee_height_scan")
    ) + (base_scan,)
    if knee_scan_existing is not None:
      sensors = sensors + (knee_scan_existing,)
    cfg.scene.sensors = sensors

    cfg.rewards.pop("foot_clearance", None)

    cfg.rewards["track_linear_velocity"].func = rewards.track_planar_velocity
    cfg.rewards["track_linear_velocity"].weight = 1.5
    cfg.rewards["track_linear_velocity"].params = {"command_name": "twist", "std": 0.5}

    cfg.rewards["track_angular_velocity"].func = rewards.track_yaw_velocity
    cfg.rewards["track_angular_velocity"].weight = 0.75
    cfg.rewards["track_angular_velocity"].params = {"command_name": "twist", "std": 0.5}

    cfg.rewards["terrain_progress"] = RewardTermCfg(
      func=rewards.terrain_progress,
      weight=0.25,
      params={"command_name": "twist", "command_threshold": 0.1},
    )
    cfg.rewards["soft_landing"] = RewardTermCfg(
      func=rewards.soft_landing,
      weight=-2.0e-3,
      params={
        "sensor_name": "feet_ground_contact",
        "command_name": "twist",
        "command_threshold": 0.1,
      },
    )
    cfg.rewards["joint_torques_l2"] = RewardTermCfg(
      func=envs_mdp.joint_torques_l2,
      weight=-1.5e-4,
      params={},
    )
    cfg.rewards["joint_power"] = RewardTermCfg(
      func=rewards.joint_power_l1,
      weight=-5.0e-4,
      params={},
    )
    cfg.rewards["joint_acc_l2"].func = rewards.him_joint_acceleration_l2
    cfg.rewards["joint_acc_l2"].weight = -5.0e-7
    cfg.rewards["joint_acc_l2"].params = {}

    cfg.rewards["action_rate_l2"].func = envs_mdp.action_rate_l2
    cfg.rewards["action_rate_l2"].weight = -0.03
    cfg.rewards["action_rate_l2"].params = {}

    cfg.rewards["smoothness_l2"] = RewardTermCfg(
      func=envs_mdp.action_acc_l2,
      weight=-0.01,
      params={},
    )
    cfg.rewards["foot_slip"].func = rewards.feet_slip
    cfg.rewards["foot_slip"].weight = -0.15
    cfg.rewards["foot_slip"].params = {
      "sensor_name": "feet_ground_contact",
      "command_name": "twist",
      "command_threshold": 0.1,
      "asset_cfg": foot_slip_asset_cfg,
    }
    cfg.rewards["body_orientation_l2"].func = rewards.anisotropic_terrain_orientation_l2
    cfg.rewards["body_orientation_l2"].weight = -0.3
    cfg.rewards["body_orientation_l2"].params = {
      "asset_cfg": body_orient_asset_cfg,
      "sensor_name": "him_base_height_scan",
      "max_pitch_slope": 0.80,
      "max_roll_slope": 0.58,
      "roughness_roll_scale": 0.065,
    }
    cfg.rewards["body_ang_vel"].func = rewards.roll_pitch_velocity_l2
    cfg.rewards["body_ang_vel"].weight = -0.05
    cfg.rewards["body_ang_vel"].params = {"asset_cfg": body_ang_asset_cfg}

    cfg.rewards["vertical_velocity_l2"] = RewardTermCfg(
      func=rewards.vertical_velocity_l2,
      weight=-0.15,
      params={},
    )
    cfg.rewards["base_height_l2"] = RewardTermCfg(
      func=rewards.base_height_above_terrain_l2,
      weight=-0.6,
      params={"target_height": 0.305, "sensor_name": "him_base_height_scan"},
    )
    cfg.rewards["joint_pos_limits"].func = envs_mdp.joint_pos_limits
    cfg.rewards["joint_pos_limits"].weight = -0.5
    cfg.rewards["joint_pos_limits"].params = {}

    cfg.rewards["stand_still"].func = rewards.stand_still_damped_contact_on_zero_command
    cfg.rewards["stand_still"].weight = -1.0
    cfg.rewards["stand_still"].params = {
      "command_name": "twist",
      "asset_cfg": stand_still_asset_cfg,
      "contact_sensor_name": "feet_ground_contact",
      "vel_weight": 0.04,
      "air_weight": 0.3,
      "min_episode_time": 1.6,
    }
    cfg.rewards["is_terminated"].func = envs_mdp.is_terminated
    cfg.rewards["is_terminated"].weight = -200.0
    cfg.rewards["is_terminated"].params = {}
    return
  if profile == "paper_stable_rest_laplace_v38":
    # 7.1: surgical survival polish atop v37's aux-state supervised TCN backbone
    # targeting L4 s-1 stairs/slopes/rough thigh_contact without altering tracking,
    # gait, stall, U-turn gate, or damping terms.
    apply_him_reward_profile(cfg, "paper_stable_rest_laplace_v37")
    cfg.rewards["knee_terrain_clearance"].weight = -24.0
    cfg.rewards["knee_terrain_clearance"].params.update({
      "min_clearance": 0.062,
      "front_min_clearance": 0.062,
      "front_linear_weight": 0.02,
      "rear_min_clearance": 0.095,
      "rear_linear_weight": 0.15,
    })
    cfg.rewards["base_height_l2"].weight = -2.5
    cfg.rewards["base_height_l2"].params["target_height"] = 0.312
    cfg.rewards["foot_clearance"].weight = -0.12
    cfg.rewards["foot_clearance"].params.update({
      "target_height": 0.105,
      "step_clearance_gain": 0.88,
    })
    cfg.rewards["is_terminated"].weight = -280.0
    return
  if profile == "paper_stable_rest_laplace_v37":
    # 7.0: relieve triple-stacked quadratic damping tax, sharpen linear/angular tracking and
    # combined-mode yaw deadzones, raise rear-only knee wedge clearance without front hesitation,
    # and slightly raise base/foot posture clearance atop the aux-state supervised TCN backbone.
    apply_him_reward_profile(cfg, "paper_stable_rest_laplace_v36")
    cfg.rewards["action_rate_l2"].weight = -0.008
    cfg.rewards["smoothness_l2"].weight = -0.0035
    cfg.rewards["joint_acc_l2"].weight = -1.5e-7
    cfg.rewards["track_linear_velocity"].weight = 3.15
    cfg.rewards["track_linear_velocity"].params.update({
      "fine_std": 0.14,
      "mid_std": 0.42,
      "coarse_std": 1.15,
      "fine_weight": 0.45,
      "mid_weight": 0.35,
      "yaw_err_deadzone": 0.12,
      "yaw_cmd_rate_gain": 0.06,
      "min_yaw_gate": 0.25,
    })
    cfg.rewards["terrain_progress"].weight = 0.60
    cfg.rewards["terrain_progress"].params.update({
      "yaw_err_deadzone": 0.12,
      "yaw_cmd_rate_gain": 0.06,
      "min_yaw_gate": 0.25,
    })
    cfg.rewards["planar_vel_error_l2norm"].weight = -0.60
    cfg.rewards["track_angular_velocity"].weight = 1.48
    cfg.rewards["track_angular_velocity"].params.update({
      "std": 0.19,
      "stall_yaw_floor": 0.18,
    })
    cfg.rewards["yaw_vel_error_l1norm"].weight = -0.32
    cfg.rewards["planar_stall_penalty"].weight = -0.78
    cfg.rewards["planar_stall_penalty"].params.update({
      "target_speed_cap": 0.92,
      "target_speed_frac": 0.60,
    })
    cfg.rewards["knee_terrain_clearance"].weight = -20.0
    cfg.rewards["knee_terrain_clearance"].params.update({
      "min_clearance": 0.058,
      "front_min_clearance": 0.058,
      "front_linear_weight": 0.0,
      "rear_min_clearance": 0.090,
      "rear_linear_weight": 0.10,
    })
    cfg.rewards["base_height_l2"].weight = -2.2
    cfg.rewards["base_height_l2"].params["target_height"] = 0.308
    cfg.rewards["foot_clearance"].weight = -0.115
    cfg.rewards["foot_clearance"].params.update({
      "target_height": 0.103,
      "step_clearance_gain": 0.85,
    })
    cfg.rewards["foot_gait"].weight = 0.20
    cfg.rewards["foot_gait"].params.update({
      "diag_reward": 1.0,
      "non_diag_pair_penalty": -0.80,
      "flight_penalty": -0.38,
      "flight_speed_fade_start": 1.00,
      "flight_speed_fade_end": 1.85,
      "flight_speed_fade_min": 0.28,
      "all4_penalty": -0.35,
    })
    cfg.rewards["is_terminated"].weight = -240.0
    return
  if profile == "paper_stable_rest_laplace_v36":
    # 6.31: cap extreme stuck-leg excess_swing_time violation (max_violation=3.0) to
    # eliminate 4x-concentrated Loss/value spikes and premature LR drops under virtual-batch
    # chunking, while restoring tracking/gait sharpness atop v35's split knee base.
    apply_him_reward_profile(cfg, "paper_stable_rest_laplace_v35")
    cfg.rewards["excess_swing_time"].params["max_violation"] = 3.0
    cfg.rewards["track_linear_velocity"].weight = 3.05
    cfg.rewards["terrain_progress"].weight = 0.58
    cfg.rewards["planar_vel_error_l2norm"].weight = -0.48
    cfg.rewards["yaw_vel_error_l1norm"].weight = -0.22
    cfg.rewards["planar_stall_penalty"].weight = -0.75
    cfg.rewards["planar_stall_penalty"].params.update({
      "target_speed_cap": 0.88,
      "target_speed_frac": 0.60,
    })
    cfg.rewards["foot_gait"].weight = 0.22
    cfg.rewards["foot_gait"].params.update({
      "non_diag_pair_penalty": -0.80,
      "flight_penalty": -0.40,
      "flight_speed_fade_start": 1.00,
      "flight_speed_fade_end": 1.85,
      "flight_speed_fade_min": 0.30,
      "all4_penalty": -0.30,
    })
    cfg.rewards["knee_terrain_clearance"].params.update({
      "rear_min_clearance": 0.084,
      "rear_linear_weight": 0.03,
    })
    cfg.rewards["base_height_l2"].weight = -2.0
    cfg.rewards["base_height_l2"].params["target_height"] = 0.305
    return
  if profile == "paper_stable_rest_laplace_v35":
    # 6.30: calibrated for A800-equivalent virtual-batch accumulation (4 x 4096 = 16384,
    # 49,152 logical minibatches, 5 epochs), keeping split front/rear knee clearance and
    # 99.2% crash-cut base with balanced tracking, gait, and stall weights between v31/v33.
    apply_him_reward_profile(cfg, "paper_stable_rest_laplace_v31")
    cfg.rewards["track_linear_velocity"].weight = 2.95
    cfg.rewards["track_angular_velocity"].weight = 1.35
    cfg.rewards["track_angular_velocity"].params.update({
      "std": 0.22,
      "stall_yaw_floor": 0.18,
    })
    cfg.rewards["terrain_progress"].weight = 0.56
    cfg.rewards["planar_vel_error_l2norm"].weight = -0.35
    cfg.rewards["yaw_vel_error_l1norm"].weight = -0.20
    cfg.rewards["planar_stall_penalty"].weight = -0.72
    cfg.rewards["planar_stall_penalty"].params.update({
      "target_speed_cap": 0.85,
      "target_speed_frac": 0.60,
    })
    cfg.rewards["foot_gait"].weight = 0.20
    cfg.rewards["foot_gait"].params.update({
      "diag_reward": 1.0,
      "non_diag_pair_penalty": -0.78,
      "flight_penalty": -0.38,
      "flight_speed_fade_start": 1.00,
      "flight_speed_fade_end": 1.80,
      "flight_speed_fade_min": 0.28,
      "all4_penalty": -0.30,
      "symmetry_penalty_scale": 20.0,
      "symmetry_deadzone": 0.03,
      "ema_alpha": 0.02,
    })
    cfg.rewards["knee_terrain_clearance"].weight = -18.0
    cfg.rewards["knee_terrain_clearance"].params.update({
      "min_clearance": 0.058,
      "front_min_clearance": 0.058,
      "rear_min_clearance": 0.082,
      "linear_weight": 0.0,
      "front_linear_weight": 0.0,
      "rear_linear_weight": 0.05,
    })
    cfg.rewards["base_height_l2"].weight = -2.2
    cfg.rewards["base_height_l2"].params["target_height"] = 0.308
    cfg.rewards["foot_clearance"].weight = -0.11
    cfg.rewards["foot_clearance"].params.update({
      "target_height": 0.102,
      "step_clearance_gain": 0.82,
    })
    return
  if profile == "paper_stable_rest_laplace_v34":
    # 6.29: retain 6.28/6.27's front/rear split knee protection and 99.2% crash-cut
    # base while unstacking over-constrained tracking/gait penalties that starved
    # exploration (mean_std=0.3499) and raised foot_slip (-0.0559) in 6.28@1400:
    # (1) lighten planar_vel_error_l2norm (-0.30 vs -0.50), yaw_vel_error_l1norm
    #     (-0.18 vs -0.25), and planar_stall_penalty (-0.68, cap=0.90, frac=0.60);
    # (2) keep front=0.058m/0.0, rear=0.082m/0.05 knee clearance (-18.0) and
    #     moderate base_height_l2 (-2.2, 0.308m) + foot_clearance (-0.11, 0.102m, 0.82);
    # (3) relax foot_gait=0.16 (non_diag=-0.75, flight=-0.35, all4=-0.25, fade
    #     [1.00, 1.80] min=0.25) so v=0 stall stays negative without leg suppression.
    apply_him_reward_profile(cfg, "paper_stable_rest_laplace_v31")
    cfg.rewards["track_linear_velocity"].weight = 3.00
    cfg.rewards["track_angular_velocity"].weight = 1.35
    cfg.rewards["track_angular_velocity"].params.update({
      "std": 0.22,
      "stall_yaw_floor": 0.16,
    })
    cfg.rewards["terrain_progress"].weight = 0.58
    cfg.rewards["planar_vel_error_l2norm"].weight = -0.30
    cfg.rewards["yaw_vel_error_l1norm"].weight = -0.18
    cfg.rewards["planar_stall_penalty"].weight = -0.68
    cfg.rewards["planar_stall_penalty"].params.update({
      "target_speed_cap": 0.90,
      "target_speed_frac": 0.60,
    })
    cfg.rewards["foot_gait"].weight = 0.16
    cfg.rewards["foot_gait"].params.update({
      "diag_reward": 1.0,
      "non_diag_pair_penalty": -0.75,
      "flight_penalty": -0.35,
      "flight_speed_fade_start": 1.00,
      "flight_speed_fade_end": 1.80,
      "flight_speed_fade_min": 0.25,
      "all4_penalty": -0.25,
      "symmetry_penalty_scale": 20.0,
      "symmetry_deadzone": 0.03,
      "ema_alpha": 0.02,
    })
    cfg.rewards["knee_terrain_clearance"].weight = -18.0
    cfg.rewards["knee_terrain_clearance"].params.update({
      "min_clearance": 0.058,
      "front_min_clearance": 0.058,
      "rear_min_clearance": 0.082,
      "linear_weight": 0.0,
      "front_linear_weight": 0.0,
      "rear_linear_weight": 0.05,
    })
    cfg.rewards["base_height_l2"].weight = -2.2
    cfg.rewards["base_height_l2"].params["target_height"] = 0.308
    cfg.rewards["foot_clearance"].weight = -0.11
    cfg.rewards["foot_clearance"].params.update({
      "target_height": 0.102,
      "step_clearance_gain": 0.82,
    })
    return
  if profile == "paper_stable_rest_laplace_v33":
    # 6.28: preserve v32's 99.2% crash-cut base while curing the three failure modes
    # exposed by 6.27@3001 video + SQLite + A800 causal probes:
    # (1) split front vs rear knee linear wedge (front=0.058m/front_linear_weight=0.0,
    #     rear=0.080m/rear_linear_weight=0.05, weight=-18.0) and moderate base_height_l2
    #     (-2.2, target=0.308m) + foot_clearance (-0.11, 0.102m, gain=0.82) to eliminate
    #     stairs_A bottom-step hesitation while preserving bwd/lat rear-thigh safety;
    # (2) add flight_speed_fade_min=0.35 over [1.00, 1.85] m/s, restore foot_gait=0.21
    #     (diag=1.0, non_diag=-0.80, flight=-0.42), and deepen all4_penalty=-0.45 to
    #     punish stairs_A 4-foot ground freeze while curbing high-speed bounding;
    # (3) rebalance planar vs angular tracking (3.00 / progress=0.58 / l2norm=-0.50 /
    #     stall=-0.82 cap=0.95 frac=0.62; angular=1.38 std=0.22 stall_yaw_floor=0.16;
    #     yaw_l1=-0.25) to recover all 12 angular cells and stair climbing speed.
    apply_him_reward_profile(cfg, "paper_stable_rest_laplace_v31")
    cfg.rewards["track_linear_velocity"].weight = 3.00
    cfg.rewards["track_angular_velocity"].weight = 1.38
    cfg.rewards["track_angular_velocity"].params.update({
      "std": 0.22,
      "stall_yaw_floor": 0.16,
    })
    cfg.rewards["terrain_progress"].weight = 0.58
    cfg.rewards["planar_vel_error_l2norm"].weight = -0.50
    cfg.rewards["yaw_vel_error_l1norm"].weight = -0.25
    cfg.rewards["planar_stall_penalty"].weight = -0.82
    cfg.rewards["planar_stall_penalty"].params.update({
      "target_speed_cap": 0.95,
      "target_speed_frac": 0.62,
    })
    cfg.rewards["foot_gait"].weight = 0.21
    cfg.rewards["foot_gait"].params.update({
      "diag_reward": 1.0,
      "non_diag_pair_penalty": -0.80,
      "flight_penalty": -0.42,
      "flight_speed_fade_start": 1.00,
      "flight_speed_fade_end": 1.85,
      "flight_speed_fade_min": 0.35,
      "all4_penalty": -0.45,
      "symmetry_penalty_scale": 20.0,
      "symmetry_deadzone": 0.03,
      "ema_alpha": 0.02,
    })
    cfg.rewards["knee_terrain_clearance"].weight = -18.0
    cfg.rewards["knee_terrain_clearance"].params.update({
      "min_clearance": 0.058,
      "front_min_clearance": 0.058,
      "rear_min_clearance": 0.080,
      "linear_weight": 0.0,
      "front_linear_weight": 0.0,
      "rear_linear_weight": 0.05,
    })
    cfg.rewards["base_height_l2"].weight = -2.2
    cfg.rewards["base_height_l2"].params["target_height"] = 0.308
    cfg.rewards["foot_clearance"].weight = -0.11
    cfg.rewards["foot_clearance"].params.update({
      "target_height": 0.102,
      "step_clearance_gain": 0.82,
    })
    return
  if profile == "paper_stable_rest_laplace_v32":
    # 6.27: preserve v31's clean unclocked diagonal trot + tightened yaw gating +
    # asymmetric front=0.065m/rear-protected 16-ray knee scan while fixing the three
    # late-stage regressions observed in 6.26: (1) speed-fade flight_penalty across
    # [0.80, 1.40] m/s and rebalance foot_gait=0.14 (diag=0.85, non_diag=-0.85,
    # flight=-0.35, all4=-0.15) so high-speed r2 flight & launch accel are unlocked;
    # (2) add linear_weight=0.15 + rear_min_clearance=0.092m (-22.0) and raise
    # symmetric base_height_l2 (-2.5, target_height=0.312m) + foot_clearance (-0.12,
    # target=0.104m, step_clearance_gain=0.85) to stop late bh_p10 squatting and 23/23
    # bwd/lat rear thigh crashes + stairs_A bottom-step pawing; (3) raise planar
    # tracking drive (track_linear=3.05, progress=0.60, l2norm=-0.55, stall=-0.78 cap=0.95 frac=0.62).
    apply_him_reward_profile(cfg, "paper_stable_rest_laplace_v31")
    cfg.rewards["track_linear_velocity"].weight = 3.05
    cfg.rewards["terrain_progress"].weight = 0.60
    cfg.rewards["planar_vel_error_l2norm"].weight = -0.55
    cfg.rewards["planar_stall_penalty"].weight = -0.78
    cfg.rewards["planar_stall_penalty"].params.update({
      "target_speed_cap": 0.95,
      "target_speed_frac": 0.62,
    })
    cfg.rewards["foot_gait"].weight = 0.14
    cfg.rewards["foot_gait"].params.update({
      "diag_reward": 0.85,
      "non_diag_pair_penalty": -0.85,
      "flight_penalty": -0.35,
      "flight_speed_fade_start": 0.80,
      "flight_speed_fade_end": 1.40,
      "all4_penalty": -0.15,
      "symmetry_penalty_scale": 20.0,
      "symmetry_deadzone": 0.03,
      "ema_alpha": 0.02,
    })
    cfg.rewards["knee_terrain_clearance"].weight = -22.0
    cfg.rewards["knee_terrain_clearance"].params.update({
      "min_clearance": 0.065,
      "front_min_clearance": 0.065,
      "rear_min_clearance": 0.092,
      "linear_weight": 0.15,
    })
    cfg.rewards["base_height_l2"].weight = -2.5
    cfg.rewards["base_height_l2"].params["target_height"] = 0.312
    cfg.rewards["foot_clearance"].weight = -0.12
    cfg.rewards["foot_clearance"].params.update({
      "target_height": 0.104,
      "step_clearance_gain": 0.85,
    })
    return
  if profile == "paper_stable_rest_laplace_v31":
    # 6.26: start from 6.20's calm, high-est symmetric v25 base; replace rigid
    # period=0.6s gait clock with unclocked EMA-balanced diagonal trot
    # (feet_diagonal_trot_unclocked=0.26); eliminate stairs_A 180-deg U-turn while
    # cutting 85%+ bwd/lat rear-thigh crashes via asymmetric 16-ray knee scan
    # (front=0.065m, rear=0.088m, weight=-18.0); re-tighten combined_r2 yaw deadzones
    # (0.18/0.12/0.20, stall_yaw_floor=0.20) + yaw_vel_error_l1norm (-0.22); and keep
    # balanced planar_vel_error_l2norm (-0.45), action_rate_l2 (-0.012), is_terminated (-230.0).
    apply_him_reward_profile(cfg, "paper_stable_rest_laplace_v25")
    knee_scan = TerrainHeightSensorCfg(
      name="knee_height_scan",
      frame=tuple(ObjRef(type="body", name=f"{leg}_calf", entity="robot") for leg in ("FR", "FL", "RR", "RL")),
      ray_alignment="yaw",
      pattern=RingPatternCfg.single_ring(radius=0.05, num_samples=4),
      max_distance=1.0,
      exclude_parent_body=True,
      include_geom_groups=(0,),
      reduction="min",
    )
    cfg.scene.sensors = tuple(s for s in cfg.scene.sensors or () if s.name != "knee_height_scan") + (knee_scan,)
    linear = cfg.rewards["track_linear_velocity"]
    linear.weight = 2.85
    linear.params.update({
      "yaw_err_deadzone": 0.18,
      "zero_yaw_rate_deadzone": 0.35,
      "yaw_cmd_rate_gain": 0.12,
      "min_yaw_gate": 0.20,
    })
    angular = cfg.rewards["track_angular_velocity"]
    angular.weight = 1.30
    angular.params.update({
      "std": 0.22,
      "stall_yaw_floor": 0.20,
    })
    progress = cfg.rewards["terrain_progress"]
    progress.weight = 0.54
    progress.params.update({
      "yaw_err_deadzone": 0.18,
      "zero_yaw_rate_deadzone": 0.35,
      "yaw_cmd_rate_gain": 0.12,
      "min_yaw_gate": 0.20,
      "heading_deadzone": 0.45,
    })
    cfg.rewards["planar_stall_penalty"].weight = -0.70
    cfg.rewards["planar_stall_penalty"].params.update({
      "target_speed_cap": 0.78,
      "target_speed_frac": 0.60,
      "heading_deadzone": 0.45,
    })
    cfg.rewards["planar_vel_error_l2norm"] = RewardTermCfg(
      func=rewards.planar_vel_error_l2norm,
      weight=-0.45,
      params={
        "command_name": "twist",
        "command_threshold": 0.10,
        "yaw_cmd_threshold": 0.05,
        "heading_deadzone": 0.45,
        "max_error": 2.5,
      },
    )
    cfg.rewards["yaw_vel_error_l1norm"] = RewardTermCfg(
      func=rewards.yaw_vel_error_l1norm,
      weight=-0.22,
      params={
        "command_name": "twist",
        "max_error": 2.5,
      },
    )
    cfg.rewards["foot_gait"] = RewardTermCfg(
      func=rewards.feet_diagonal_trot_unclocked,
      weight=0.26,
      params={
        "sensor_name": "feet_ground_contact",
        "command_name": "twist",
        "diag_reward": 1.0,
        "non_diag_pair_penalty": -0.80,
        "flight_penalty": -0.50,
        "all4_penalty": -0.20,
        "symmetry_penalty_scale": 20.0,
        "symmetry_deadzone": 0.03,
        "ema_alpha": 0.02,
      },
    )
    cfg.rewards["knee_terrain_clearance"] = RewardTermCfg(
      func=rewards.knee_terrain_clearance_penalty,
      weight=-18.0,
      params={
        "min_clearance": 0.065,
        "front_min_clearance": 0.065,
        "rear_min_clearance": 0.088,
        "sensor_name": "knee_height_scan",
        "command_name": "twist",
      },
    )
    cfg.rewards["foot_clearance"].params.update({
      "step_clearance_gain": 0.82,
    })
    cfg.rewards["action_rate_l2"].weight = -0.012
    cfg.rewards["is_terminated"].weight = -230.0
    return
  if profile == "paper_stable_rest_laplace_v30":
    # 6.25: restore 6.8/6.20's natural high-speed (~4.2-5.0 Hz) symmetric v14 diagonal-trot
    # basin (removing v29's conflicting period=0.6s foot_gait clock), un-choke combined_r2
    # launch mutual deadlock (yaw_cmd_rate_gain=0.25, min_yaw_gate=0.35, stall_yaw_floor=0.25),
    # deepen dense launch/cruise gradients (planar_vel_error_l2norm=-0.65, yaw_vel_error_l1norm=-0.18,
    # action_rate_l2=-0.010, planar_stall_penalty=-0.75/0.80), and tighten 4-ray knee_height_scan
    # (radius=0.05m, min_clearance=0.065m, weight=-12.0) to eliminate stairs_A front-knee false triggers.
    apply_him_reward_profile(cfg, "paper_stable_rest_laplace_v14")
    knee_scan = TerrainHeightSensorCfg(
      name="knee_height_scan",
      frame=tuple(ObjRef(type="body", name=f"{leg}_calf", entity="robot") for leg in ("FR", "FL", "RR", "RL")),
      ray_alignment="yaw",
      pattern=RingPatternCfg.single_ring(radius=0.05, num_samples=4),
      max_distance=1.0,
      exclude_parent_body=True,
      include_geom_groups=(0,),
      reduction="min",
    )
    cfg.scene.sensors = tuple(s for s in cfg.scene.sensors or () if s.name != "knee_height_scan") + (knee_scan,)
    linear = cfg.rewards["track_linear_velocity"]
    linear.weight = 2.85
    linear.params.update({
      "fine_std": 0.16,
      "mid_std": 0.45,
      "coarse_std": 1.20,
      "fine_weight": 0.44,
      "mid_weight": 0.35,
      "yaw_err_deadzone": 0.22,
      "zero_yaw_rate_deadzone": 0.40,
      "yaw_cmd_rate_gain": 0.25,
      "min_yaw_gate": 0.35,
      "heading_deadzone": 0.45,
      "uturn_start_rad": 1.25,
      "uturn_full_rad": 1.75,
    })
    angular = cfg.rewards["track_angular_velocity"]
    angular.weight = 1.32
    angular.params.update({
      "std": 0.22,
      "gate_ramp_speed": 0.70,
      "gate_full_speed": 0.70,
      "stall_yaw_floor": 0.25,
      "heading_deadzone": 0.45,
      "uturn_start_rad": 1.25,
      "uturn_full_rad": 1.75,
    })
    progress = cfg.rewards["terrain_progress"]
    progress.weight = 0.54
    progress.params.update({
      "yaw_err_deadzone": 0.22,
      "zero_yaw_rate_deadzone": 0.40,
      "yaw_cmd_rate_gain": 0.25,
      "min_yaw_gate": 0.35,
      "heading_deadzone": 0.45,
    })
    cfg.rewards["planar_stall_penalty"].weight = -0.75
    cfg.rewards["planar_stall_penalty"].params.update({
      "target_speed_cap": 0.80,
      "target_speed_frac": 0.60,
      "heading_deadzone": 0.45,
    })
    cfg.rewards["planar_vel_error_l2norm"] = RewardTermCfg(
      func=rewards.planar_vel_error_l2norm,
      weight=-0.65,
      params={
        "command_name": "twist",
        "command_threshold": 0.10,
        "yaw_cmd_threshold": 0.05,
        "heading_deadzone": 0.45,
        "max_error": 2.5,
      },
    )
    cfg.rewards["yaw_vel_error_l1norm"] = RewardTermCfg(
      func=rewards.yaw_vel_error_l1norm,
      weight=-0.18,
      params={
        "command_name": "twist",
        "max_error": 2.5,
      },
    )
    cfg.rewards["knee_terrain_clearance"] = RewardTermCfg(
      func=rewards.knee_terrain_clearance_penalty,
      weight=-12.0,
      params={
        "min_clearance": 0.065,
        "sensor_name": "knee_height_scan",
        "command_name": "twist",
      },
    )
    cfg.rewards["foot_clearance"].params.update({
      "step_clearance_gain": 0.86,
    })
    cfg.rewards["action_rate_l2"].weight = -0.010
    cfg.rewards["is_terminated"].weight = -245.0
    return
  if profile == "paper_stable_rest_laplace_v29":
    # 6.24: anchor 6.20's symmetric v25 diagonal-trot basin directly onto obs["phase"]
    # via zero-centered feet_gait_diagonal_trot (weight=0.30, matching phase=0.6s,
    # diag=+1.0, bound/pace=0.0, 4-foot-stand=+0.08, stand=0.0), supply dense launch/cruise
    # planar velocity L2 gradients via planar_vel_error_l2norm (-0.45) to cut t0_1 lag,
    # and plug Go2's x=-0.3602m rear-knee blind spot via 4-calf knee_height_scan
    # min-clearance penalty (min_clearance=0.105m, weight=-16.0).
    apply_him_reward_profile(cfg, "paper_stable_rest_laplace_v25")
    knee_scan = TerrainHeightSensorCfg(
      name="knee_height_scan",
      frame=tuple(ObjRef(type="body", name=f"{leg}_calf", entity="robot") for leg in ("FR", "FL", "RR", "RL")),
      ray_alignment="yaw",
      pattern=RingPatternCfg.single_ring(radius=0.10, num_samples=6),
      max_distance=1.0,
      exclude_parent_body=True,
      include_geom_groups=(0,),
      reduction="min",
    )
    cfg.scene.sensors = tuple(s for s in cfg.scene.sensors or () if s.name != "knee_height_scan") + (knee_scan,)
    cfg.rewards["track_linear_velocity"].params.update({
      "yaw_err_deadzone": 0.20,
      "yaw_cmd_rate_gain": 0.10,
    })
    angular = cfg.rewards["track_angular_velocity"]
    angular.weight = 1.26
    angular.params["std"] = 0.23
    cfg.rewards["terrain_progress"].params.update({
      "yaw_err_deadzone": 0.20,
      "yaw_cmd_rate_gain": 0.10,
    })
    cfg.rewards["planar_stall_penalty"].weight = -0.50
    cfg.rewards["planar_stall_penalty"].params.update({
      "target_speed_cap": 0.85,
      "target_speed_frac": 0.60,
      "heading_deadzone": 0.45,
    })
    cfg.rewards["planar_vel_error_l2norm"] = RewardTermCfg(
      func=rewards.planar_vel_error_l2norm,
      weight=-0.45,
      params={
        "command_name": "twist",
        "command_threshold": 0.10,
        "yaw_cmd_threshold": 0.05,
        "heading_deadzone": 0.45,
        "max_error": 2.5,
      },
    )
    cfg.rewards["foot_gait"] = RewardTermCfg(
      func=rewards.feet_gait_diagonal_trot,
      weight=0.30,
      params={
        "period": 0.6,
        "threshold": 0.54,
        "sensor_name": "feet_ground_contact",
        "command_name": "twist",
      },
    )
    cfg.rewards["knee_terrain_clearance"] = RewardTermCfg(
      func=rewards.knee_terrain_clearance_penalty,
      weight=-16.0,
      params={
        "min_clearance": 0.105,
        "sensor_name": "knee_height_scan",
        "command_name": "twist",
      },
    )
    return
  if profile == "paper_stable_rest_laplace_v28":
    # 6.23: restore 6.20's mirror-free symmetric v25 diagonal-trot bifurcation basin
    # (no iter-0 mirror pressure -> crisp diag ~0.55-0.67, low |v_z_b|, stairs thrust)
    # while sharpening precision tracking, angular accuracy, terrain progress, and
    # stall deterrence (cmd=0.85, v=0 -> -0.1045 < -0.10; 180-deg U-turn -> -0.80).
    apply_him_reward_profile(cfg, "paper_stable_rest_laplace_v25")
    linear = cfg.rewards["track_linear_velocity"]
    linear.weight = 2.85
    linear.params.update({
      "fine_std": 0.16,
      "mid_std": 0.45,
      "coarse_std": 1.15,
      "fine_weight": 0.46,
      "mid_weight": 0.35,
      "yaw_err_deadzone": 0.16,
      "zero_yaw_rate_deadzone": 0.35,
      "heading_deadzone": 0.45,
      "uturn_start_rad": 1.25,
      "uturn_full_rad": 1.75,
    })
    angular = cfg.rewards["track_angular_velocity"]
    angular.weight = 1.28
    angular.params.update({
      "std": 0.22,
      "gate_ramp_speed": 0.70,
      "gate_full_speed": 0.70,
      "stall_yaw_floor": 0.15,
      "heading_deadzone": 0.45,
      "uturn_start_rad": 1.25,
      "uturn_full_rad": 1.75,
    })
    progress = cfg.rewards["terrain_progress"]
    progress.weight = 0.56
    progress.params.update({
      "yaw_err_deadzone": 0.16,
      "zero_yaw_rate_deadzone": 0.35,
      "heading_deadzone": 0.45,
    })
    cfg.rewards["planar_stall_penalty"].weight = -0.80
    cfg.rewards["planar_stall_penalty"].params.update({
      "target_speed_cap": 0.85,
      "target_speed_frac": 0.60,
      "heading_deadzone": 0.45,
    })
    cfg.rewards["foot_clearance"].params.update({
      "step_clearance_gain": 0.84,
    })
    return
  if profile == "paper_stable_rest_laplace_v27":
    # 6.22: restore 6.20's calm symmetric v25 (v14 height/orientation/vz=-0.25/1.6s posture
    # + C^1 U-turn suppression) diagonal-trot basin while sharpening precision, yaw anchor,
    # step clearance margin, and launch/stall penalty (-0.129/step < 0 at v=0 on cmd=0.85,
    # -0.880/step on 180-deg U-turn, zero distortion on normal climb >= 0.62*cmd).
    apply_him_reward_profile(cfg, "paper_stable_rest_laplace_v25")
    linear = cfg.rewards["track_linear_velocity"]
    linear.weight = 3.05
    linear.params.update({
      "fine_std": 0.16,
      "mid_std": 0.45,
      "coarse_std": 1.30,
      "fine_weight": 0.42,
      "mid_weight": 0.34,
      "yaw_err_deadzone": 0.10,
      "zero_yaw_rate_deadzone": 0.35,
      "heading_deadzone": 0.45,
      "uturn_start_rad": 1.25,
      "uturn_full_rad": 1.75,
    })
    angular = cfg.rewards["track_angular_velocity"]
    angular.weight = 1.38
    angular.params.update({
      "std": 0.20,
      "gate_ramp_speed": 0.70,
      "gate_full_speed": 0.70,
      "stall_yaw_floor": 0.15,
      "heading_deadzone": 0.45,
      "uturn_start_rad": 1.25,
      "uturn_full_rad": 1.75,
    })
    progress = cfg.rewards["terrain_progress"]
    progress.weight = 0.62
    progress.params.update({
      "yaw_err_deadzone": 0.10,
      "zero_yaw_rate_deadzone": 0.35,
      "heading_deadzone": 0.45,
    })
    cfg.rewards["planar_stall_penalty"].weight = -0.88
    cfg.rewards["planar_stall_penalty"].params.update({
      "target_speed_cap": 1.10,
      "target_speed_frac": 0.62,
      "heading_deadzone": 0.45,
    })
    cfg.rewards["foot_clearance"].params.update({
      "step_clearance_gain": 0.88,
    })
    cfg.rewards["is_terminated"].weight = -235.0
    return
  if profile == "paper_stable_rest_laplace_v26":
    # 6.21: inherit v25 (v14 symmetric height/clearance/1.6s posture + U-turn suppression
    # + zero-stall suppression + sharpened 3-scale Laplace tracking) and lift
    # planar_stall_penalty (target_speed_cap 0.75 -> 1.30, target_speed_frac 0.60 -> 0.65)
    # to restore r2 launch acceleration gradients (0 -> 1.30 m/s) while keeping zero
    # penalty on normal running and zero distortion on r1 yaw gating.
    apply_him_reward_profile(cfg, "paper_stable_rest_laplace_v25")
    cfg.rewards["planar_stall_penalty"].params.update({
      "target_speed_cap": 1.30,
      "target_speed_frac": 0.65,
    })
    return
  if profile == "paper_stable_rest_laplace_v25":
    # 6.20: inherit 6.8's calmest symmetric v14 base (lowest |v_z_b|=0.127,
    # highest diag_sync=0.551->0.599, best Isaac Lab PhysX slope transfer,
    # calm foot_clearance=0.102/-0.11/0.80, symmetric base_height_l2, vz=-0.25,
    # is_terminated=-225.0, min_episode_time=1.6s 28/28 posture) and apply:
    # (1) C^1 zero-small-angle-distortion U-turn suppression (1.25 -> 1.75 rad)
    #     on track_linear_velocity & track_angular_velocity;
    # (2) close v=0 stairs_A statue-freeze trap (planar_stall_penalty weight=-0.75,
    #     cap=0.75, frac=0.60 + stall_yaw_floor=0.15) so both v=0 (-0.119<0 on
    #     cmd=0.85) and 180-deg U-turn (-0.750<0) are strictly negative with zero
    #     penalty on normal running (along_speed >= 0.60*cmd, |delta_psi|<=71.6 deg);
    # (3) moderate tracking precision sharpening (2.85, 0.16/0.45/1.18, 0.44/0.35;
    #     ang 1.22, std=0.25, gate_full_speed=0.70; progress=0.54; deadzones 0.35/0.45).
    apply_him_reward_profile(cfg, "paper_stable_rest_laplace_v14")
    linear = cfg.rewards["track_linear_velocity"]
    linear.weight = 2.85
    linear.params.update({
      "fine_std": 0.16,
      "mid_std": 0.45,
      "coarse_std": 1.18,
      "fine_weight": 0.44,
      "mid_weight": 0.35,
      "zero_yaw_rate_deadzone": 0.35,
      "heading_deadzone": 0.45,
      "uturn_start_rad": 1.25,
      "uturn_full_rad": 1.75,
    })
    angular = cfg.rewards["track_angular_velocity"]
    angular.weight = 1.22
    angular.params.update({
      "std": 0.25,
      "gate_ramp_speed": 0.70,
      "gate_full_speed": 0.70,
      "stall_yaw_floor": 0.15,
      "heading_deadzone": 0.45,
      "uturn_start_rad": 1.25,
      "uturn_full_rad": 1.75,
    })
    progress = cfg.rewards["terrain_progress"]
    progress.weight = 0.54
    progress.params.update({
      "zero_yaw_rate_deadzone": 0.35,
      "heading_deadzone": 0.45,
    })
    cfg.rewards["planar_stall_penalty"].weight = -0.75
    cfg.rewards["planar_stall_penalty"].params.update({
      "target_speed_cap": 0.75,
      "target_speed_frac": 0.60,
      "heading_deadzone": 0.45,
    })
    return
  if profile == "paper_stable_rest_laplace_v24":
    # 6.19: inherit 6.16's clean 20s + symmetric-torso-height + causal-TCN v21 base
    # (which directly beat 6.8@3000 on 6/9 probe conditions & survival with clean diag_sync)
    # and apply three surgical causal-probe-verified fixes:
    # (1) zero-small-angle-distortion C^1 smoothstep U-turn suppression (uturn_start_rad=1.25,
    #     uturn_full_rad=1.75) on both track_linear_velocity and track_angular_velocity so normal
    #     gait/drift <= 71.6 deg is bit-identical to 1.0x while 180-deg downhill escapes earn
    #     0.0 linear/yaw reward (net -0.58 < 0);
    # (2) restore v14's unchoked combined yaw gate_full_speed=0.70 (std=0.26, weight=1.26) paired
    #     with planar_stall_penalty (target_speed_cap=1.05, target_speed_frac=0.62);
    # (3) raise symmetric foot_clearance (target_height=0.105, weight=-0.115, step_clearance_gain=0.90)
    #     and is_terminated=-230.0 while keeping base_height_l2 & vertical_velocity_l2=-0.25 symmetric.
    apply_him_reward_profile(cfg, "paper_stable_rest_laplace_v21")
    cfg.rewards["track_linear_velocity"].params.update({
      "uturn_start_rad": 1.25,
      "uturn_full_rad": 1.75,
    })
    angular = cfg.rewards["track_angular_velocity"]
    angular.weight = 1.26
    angular.params.update({
      "std": 0.26,
      "gate_ramp_speed": 0.70,
      "gate_full_speed": 0.70,
      "uturn_start_rad": 1.25,
      "uturn_full_rad": 1.75,
    })
    cfg.rewards["planar_stall_penalty"].params.update({
      "target_speed_cap": 1.05,
      "target_speed_frac": 0.62,
    })
    foot_clearance = cfg.rewards["foot_clearance"]
    foot_clearance.weight = -0.115
    foot_clearance.params.update({
      "target_height": 0.105,
      "step_clearance_gain": 0.90,
    })
    cfg.rewards["is_terminated"].weight = -230.0
    return
  if profile == "paper_stable_rest_laplace_v23":
    # 6.18: cleanly restore 6.8's SOTA v14 diagonal-trot/99-ray/1.6s-posture/vz=-0.25 base
    # (dropping v22's unobservable 20s heading_drift_penalty=-1.20 and stall-rewarding
    # linear_weight=0.34 hinge) and apply three orthogonal upgrades verified by 6.17's
    # video+probe audit and 6.8@6000's dual-engine (mjlab + Isaac Lab) residual breakdown:
    # (1) pure 3-scale precision sharpening (weight=2.95, fine_std=0.15/w=0.45, mid_std=0.44/w=0.35,
    #     coarse_std=1.20/w=0.20) + proportional angular sharpening (weight=1.24, std=0.24,
    #     unchoked v14 gate_full_speed=0.70) + terrain_progress=0.54, lowering v=0 stair-stall
    #     reward below v14 (0.499 vs 0.533 at e=0.85) with +29% sharper fine slope;
    # (2) step-gated asymmetric torso clearance on base_height_l2 (step_upper_scale=0.25,
    #     step_lower_scale=1.50, step_scale_ref=0.020, step_boost_gain=1.15, step_max_boost=0.115)
    #     + synced foot_clearance (step_clearance_gain=0.90, step_boost_gain=1.15, step_max_boost=0.115)
    #     targeting 6.8's 92% bwd/lat stair & discrete thigh_contact failures while remaining
    #     mathematically identical to v14 on flat ground and smooth slopes (step_boost=0);
    # (3) proportional termination deterrence (is_terminated=-230.0), paired in him_accuracy_recipe
    #     with benchmark-aligned EPISODE_LENGTH_S=12.0 (1.67x t0_1 launch gradient & LP-ACRL speed),
    #     FOOT_FRICTION_RANGE=(0.52, 0.82), DESIRED_KL=0.018, ENTROPY_COEF=0.0022.
    apply_him_reward_profile(cfg, "paper_stable_rest_laplace_v14")
    linear = cfg.rewards["track_linear_velocity"]
    linear.weight = 2.95
    linear.params.update({
      "fine_std": 0.15,
      "mid_std": 0.44,
      "coarse_std": 1.20,
      "fine_weight": 0.45,
      "mid_weight": 0.35,
    })
    angular = cfg.rewards["track_angular_velocity"]
    angular.weight = 1.24
    angular.params.update({
      "std": 0.24,
    })
    cfg.rewards["terrain_progress"].weight = 0.54
    cfg.rewards["base_height_l2"].params.update({
      "step_boost_gain": 1.15,
      "step_max_boost": 0.115,
      "step_upper_scale": 0.25,
      "step_lower_scale": 1.50,
      "step_scale_ref": 0.020,
    })
    cfg.rewards["foot_clearance"].params.update({
      "step_clearance_gain": 0.90,
      "step_boost_gain": 1.15,
      "step_max_boost": 0.115,
    })
    cfg.rewards["is_terminated"].weight = -230.0
    return
  if profile == "paper_stable_rest_laplace_v22":
    # 6.17: inherit 6.8's clean v14 diagonal-trot/99-ray/1.6s-posture/vz=-0.25 base and apply
    # four orthogonal fixes verified by 6.16's 6-block A800 probe and 5-terrain video audit:
    # (1) bounded constant-slope linear-hinge kernel component (linear_weight=0.34, max_err=2.60)
    #     in track_linear_velocity (weight=3.40) to boost large-error launch (t0_1) and isotropic
    #     L4 s+1 orthogonal-drift/overspeed gradients 2.6x-4.2x with zero suicide risk;
    # (2) C^1 pure heading_drift_penalty (-1.20, deadzone=0.40, scale=0.70, max_excess=2.0)
    #     with reverse_penalty_gain=0.0 to permanently kill 180-deg U-turns (rough_B/stairs_A)
    #     without any along_speed=0 gait-breaking kink;
    # (3) restore unchoked angular gate_full_speed=0.70 (fixing v17/v21's +11-14% combined yaw
    #     degradation) and lower low-speed stall floor (min_cmd_speed 0.35->0.15, full 0.75->0.50)
    #     to eliminate <0.5 m/s stair dawdling (v/cmd=0.50);
    # (4) scale is_terminated (-225 -> -240) proportionally to preserve survival deterrence.
    apply_him_reward_profile(cfg, "paper_stable_rest_laplace_v14")
    linear = cfg.rewards["track_linear_velocity"]
    linear.weight = 3.40
    linear.params.update({
      "fine_std": 0.16,
      "mid_std": 0.48,
      "coarse_std": 1.20,
      "fine_weight": 0.40,
      "mid_weight": 0.26,
      "linear_weight": 0.34,
      "linear_max_err": 2.60,
      "zero_yaw_rate_deadzone": 0.35,
      "heading_deadzone": 0.40,
      "heading_scale": 0.50,
      "min_heading_gate": 0.10,
    })
    angular = cfg.rewards["track_angular_velocity"]
    angular.weight = 1.28
    angular.params.update({
      "std": 0.24,
      "gate_min_speed": 0.15,
      "gate_ramp_speed": 0.50,
      "gate_full_speed": 0.70,
      "gate_speed_frac": 0.72,
      "stall_yaw_floor": 0.25,
      "heading_deadzone": 0.40,
    })
    progress = cfg.rewards["terrain_progress"]
    progress.weight = 0.50
    progress.params.update({
      "zero_yaw_rate_deadzone": 0.35,
      "heading_deadzone": 0.40,
    })
    cfg.rewards["planar_stall_penalty"].weight = -0.60
    cfg.rewards["planar_stall_penalty"].params.update({
      "min_cmd_speed": 0.15,
      "full_cmd_speed": 0.50,
      "target_speed_cap": 0.85,
      "target_speed_frac": 0.68,
      "heading_deadzone": 0.40,
      "reverse_penalty_gain": 0.0,
    })
    cfg.rewards["heading_drift_penalty"] = RewardTermCfg(
      func=rewards.heading_drift_penalty,
      weight=-1.20,
      params={
        "command_name": "twist",
        "command_threshold": 0.10,
        "yaw_cmd_threshold": 0.05,
        "heading_deadzone": 0.40,
        "heading_scale": 0.70,
        "max_excess": 2.0,
      },
    )
    cfg.rewards["is_terminated"].weight = -240.0
    return
  if profile == "paper_stable_rest_laplace_v21":
    # 6.16: inherit 6.12's validated v17 diagonal-trot slope/precision/99-ray/posture base
    # (restoring min_heading_gate=0.10 and reverse_penalty_gain=0.0 after 6.14/6.15 4-way
    # iter-1400 factorial proved reverse_escape kink + min_heading_gate=0.0 halved 2_foot_diag,
    # doubled |v_z_b|, and broke diagonal duty symmetry by iter 300), relaxing ONLY symmetric
    # vertical_velocity_l2 (-0.60 -> -0.25) to unblock stair climb takeoff like 6.8.
    apply_him_reward_profile(cfg, "paper_stable_rest_laplace_v17")
    cfg.rewards["vertical_velocity_l2"].weight = -0.25
    return
  if profile == "paper_stable_rest_laplace_v20":
    # 6.15: inherit 6.12's validated v17 diagonal-trot slope/precision/99-ray/posture base,
    # restore symmetric vertical_velocity_l2 (-0.60 -> -0.25) to unblock stair climb without
    # v18's crouch or v19's asymmetric pogo heave, and keep v19's proven 180-deg U-turn closure.
    apply_him_reward_profile(cfg, "paper_stable_rest_laplace_v17")
    cfg.rewards["vertical_velocity_l2"].weight = -0.25
    cfg.rewards["track_linear_velocity"].params["min_heading_gate"] = 0.0
    cfg.rewards["planar_stall_penalty"].params["reverse_penalty_gain"] = 0.60
    return
  if profile == "paper_stable_rest_laplace_v19":
    # 6.14: inherit 6.12's clean v17 slope/precision/posture base (dropping 6.13's
    # crouch-inducing grounded_support), relax stair torso constraints where steps are
    # detected (step_boost > 0) while keeping flat/smooth-slope behavior identical:
    # (1) asymmetric base_height_l2 (upper 0.15x, lower 1.40x, step_boost_gain=1.35)
    #     stops dragging climbing torso down while reinforcing anti-sag thigh clearance;
    # (2) step_protected_vertical_velocity_l2 (-0.25, upward 0.15x on steps) frees
    #     stair climb heave while retaining full downward/flat vertical damping;
    # (3) relax lateral stair roll damping (roughness_roll_scale 0.065 -> 0.095) and
    #     sync foot_clearance step_boost_gain=1.35;
    # (4) close 180-deg downhill U-turn loophole (min_heading_gate=0.0, reverse_penalty_gain=0.60).
    apply_him_reward_profile(cfg, "paper_stable_rest_laplace_v17")
    cfg.rewards["track_linear_velocity"].params["min_heading_gate"] = 0.0
    cfg.rewards["planar_stall_penalty"].params["reverse_penalty_gain"] = 0.60
    cfg.rewards["vertical_velocity_l2"] = RewardTermCfg(
      func=rewards.step_protected_vertical_velocity_l2,
      weight=-0.25,
      params={
        "sensor_name": "him_base_height_scan",
        "max_pitch_slope": 0.80,
        "max_roll_slope": 0.58,
        "roughness_roll_scale": 0.095,
        "step_deadzone": 0.016,
        "step_boost_gain": 1.35,
        "step_max_boost": 0.105,
        "step_quantile": 0.90,
        "use_true_plane_protrusion": True,
        "step_upward_scale": 0.15,
        "step_scale_ref": 0.020,
      },
    )
    cfg.rewards["base_height_l2"].params.update({
      "roughness_roll_scale": 0.095,
      "step_boost_gain": 1.35,
      "step_upper_scale": 0.15,
      "step_lower_scale": 1.40,
      "step_scale_ref": 0.020,
    })
    cfg.rewards["body_orientation_l2"].params.update({
      "roughness_roll_scale": 0.095,
    })
    cfg.rewards["foot_clearance"].params.update({
      "roughness_roll_scale": 0.095,
      "step_boost_gain": 1.35,
    })
    return
  if profile == "paper_stable_rest_laplace_v18":
    # 6.13: keep 6.12's clean v17 tracking/deadzones/99-ray/posture base, revert
    # vertical_velocity_l2 (-0.60 -> -0.25) to unblock stair climb takeoff, and add
    # phase-free grounded_support_penalty (-0.55) to curb 21-35%-duty airborne bounds.
    apply_him_reward_profile(cfg, "paper_stable_rest_laplace_v17")
    cfg.rewards["vertical_velocity_l2"].weight = -0.25
    cfg.rewards["grounded_support"] = RewardTermCfg(
      func=rewards.grounded_support_penalty,
      weight=-0.55,
      params={
        "sensor_name": "feet_ground_contact",
        "command_name": "twist",
        "command_threshold": 0.1,
        "single_foot_weight": 0.35,
        "non_diagonal_pair_weight": 0.15,
      },
    )
    return
  if profile == "paper_stable_rest_laplace_v17":
    # 6.12: inherit 6.11's v16 clean base verbatim (v14's (0.625, 0.50) 99-ray scan,
    # step_quantile=0.90/gain=1.0/max=0.105, foot_slip=-0.08, action_rate=-0.012,
    # smoothness=-0.006, min_episode_time=1.6s 28/28 posture, is_terminated=-225.0,
    # zero nonfoot_terrain_touch + v16's decoupled gate_ramp_speed=0.70 /
    # gate_full_speed=1.15 / target_speed_cap=1.10 / target_speed_frac=0.62) and
    # fix the video/SQLite-verified turnaround & slope bouncing gaps:
    # (1) tighten yaw-escape deadzones (0.45->0.28, 0.55/0.45->0.35) to block
    #     stairs_A_fwd_up turnarounds & L4 slope yaw escape;
    # (2) sharpen precision planar kernel (fine_std=0.14, weight=2.95) for L1/L2 & r1;
    # (3) raise vertical_velocity_l2 (-0.25 -> -0.60) to curb 20-36%-duty slope bouncing.
    apply_him_reward_profile(cfg, "paper_stable_rest_laplace_v16")
    linear = cfg.rewards["track_linear_velocity"]
    linear.weight = 2.95
    linear.params.update({
      "fine_std": 0.14,
      "mid_std": 0.42,
      "coarse_std": 1.15,
      "fine_weight": 0.46,
      "mid_weight": 0.34,
      "zero_yaw_rate_deadzone": 0.28,
      "heading_deadzone": 0.35,
    })
    angular = cfg.rewards["track_angular_velocity"]
    angular.weight = 1.22
    angular.params.update({
      "std": 0.24,
      "heading_deadzone": 0.35,
    })
    progress = cfg.rewards["terrain_progress"]
    progress.weight = 0.54
    progress.params.update({
      "zero_yaw_rate_deadzone": 0.28,
      "heading_deadzone": 0.35,
    })
    cfg.rewards["planar_stall_penalty"].weight = -0.58
    cfg.rewards["planar_stall_penalty"].params.update({
      "heading_deadzone": 0.35,
    })
    cfg.rewards["vertical_velocity_l2"].weight = -0.60
    return
  if profile == "paper_stable_rest_laplace_v16":
    # 6.11: restore 6.8's proven v14 clean base verbatim ((0.625, 0.50) 99-ray scan,
    # step_quantile=0.90/gain=1.0/max=0.105, deadzones=0.45/0.55, foot_slip=-0.08,
    # action_rate=-0.012, smoothness=-0.006, min_episode_time=1.6s 28/28 posture,
    # is_terminated=-225.0, zero calf-penalizing nonfoot_terrain_touch) and apply ONLY
    # the surgical high-speed r2 cap lift (gate_ramp_speed=0.70 / gate_full_speed=1.15,
    # target_speed_cap=1.10 / target_speed_frac=0.62).
    apply_him_reward_profile(cfg, "paper_stable_rest_laplace_v14")
    cfg.rewards["track_angular_velocity"].params.update({
      "gate_ramp_speed": 0.70,
      "gate_full_speed": 1.15,
    })
    cfg.rewards["planar_stall_penalty"].params.update({
      "target_speed_cap": 1.10,
      "target_speed_frac": 0.62,
    })
    return
  if profile == "paper_stable_rest_laplace_v15":
    # 6.9: build directly on 6.8's clean v14 base (preserving min_episode_time=1.6s,
    # 28/28 posture, foot_slip=-0.08, action damping, zero calf-penalizing
    # nonfoot_terrain_touch, roughness_roll_scale=0.065, max_roll_slope=0.58):
    # (1) decouple gate_ramp_speed=0.70 from gate_full_speed=1.15 / target_speed_cap=1.10
    #     so r1 yaw fidelity stays intact while lifting the 0.70 m/s combined cap;
    # (2) tighten zero_yaw_rate_deadzone=0.28 and heading_deadzone=0.35 to curb rough-slope
    #     uphill yaw escape;
    # (3) expand corner-step scan to (0.75, 0.625) (143 rays) with earlier quantile
    #     response (0.96, gain=1.15, max=0.120) against stairs s-1 bwd/lat rear-thigh grazes.
    apply_him_reward_profile(cfg, "paper_stable_rest_laplace_v14")
    sensors = tuple(s for s in cfg.scene.sensors or () if s.name != "him_base_height_scan")
    sensors += (RayCastSensorCfg(
      name="him_base_height_scan",
      frame=ObjRef(type="body", name="base_link", entity="robot"),
      ray_alignment="yaw",
      pattern=GridPatternCfg(size=(0.75, 0.625), resolution=0.0625),
      max_distance=5.0,
      exclude_parent_body=True,
      include_geom_groups=(0,),
    ),)
    cfg.scene.sensors = sensors
    linear = cfg.rewards["track_linear_velocity"]
    linear.weight = 2.90
    linear.params.update({
      "fine_std": 0.15,
      "mid_std": 0.42,
      "coarse_std": 1.15,
      "fine_weight": 0.44,
      "mid_weight": 0.34,
      "zero_yaw_rate_deadzone": 0.28,
      "heading_deadzone": 0.35,
    })
    angular = cfg.rewards["track_angular_velocity"]
    angular.weight = 1.22
    angular.params.update({
      "std": 0.24,
      "gate_min_speed": 0.30,
      "gate_ramp_speed": 0.70,
      "gate_full_speed": 1.15,
      "gate_speed_frac": 0.70,
      "stall_yaw_floor": 0.25,
      "heading_deadzone": 0.35,
    })
    progress = cfg.rewards["terrain_progress"]
    progress.weight = 0.54
    progress.params.update({
      "zero_yaw_rate_deadzone": 0.28,
      "heading_deadzone": 0.35,
    })
    cfg.rewards["planar_stall_penalty"].weight = -0.58
    cfg.rewards["planar_stall_penalty"].params.update({
      "min_cmd_speed": 0.35,
      "full_cmd_speed": 0.75,
      "target_speed_cap": 1.10,
      "target_speed_frac": 0.62,
      "heading_deadzone": 0.35,
    })
    cfg.rewards["base_height_l2"].weight = -2.2
    cfg.rewards["base_height_l2"].params.update({
      "step_quantile": 0.96,
      "step_boost_gain": 1.15,
      "step_max_boost": 0.120,
    })
    cfg.rewards["foot_clearance"].weight = -0.11
    cfg.rewards["foot_clearance"].params.update({
      "target_height": 0.106,
      "step_clearance_gain": 0.88,
      "step_quantile": 0.96,
      "step_boost_gain": 1.15,
      "step_max_boost": 0.120,
    })
    return
  if profile == "paper_stable_rest_laplace_v14":
    # 6.8: clean surgical restoration of 6.4's winning v10 tracking basin
    # (gate_full_speed=0.70, target_speed_cap=0.70, roughness_roll_scale=0.065,
    # max_roll_slope=0.58, action_rate=-0.012, smoothness=-0.006, no calf-penalizing
    # nonfoot_terrain_touch), adding only a preparation-isolated damped standing
    # contact term (min_episode_time=1.6s > max preparation 1.5s, < 2.0s posture
    # onset) for 28/28 standing and +12.5% termination deterrence (-225.0).
    apply_him_reward_profile(cfg, "paper_stable_rest_laplace_v10")
    stand = cfg.rewards["stand_still"]
    stand.func = rewards.stand_still_damped_contact_on_zero_command
    stand.weight = -1.0
    stand.params.update({
      "command_name": "twist",
      "contact_sensor_name": "feet_ground_contact",
      "vel_weight": 0.04,
      "air_weight": 0.30,
      "min_episode_time": 1.6,
    })
    cfg.rewards["is_terminated"].weight = -225.0
    return
  if profile == "paper_stable_rest_laplace_v13":
    # 6.7: build on 6.4's clean v10 tracking basin, revert 6.6's foot_slip=-0.22
    # to -0.08 to eliminate systemic under-speeding, trim redundant action dampers
    # (-25%) and strengthen planar velocity / progress gradients to cut the t=0-2s
    # launch lag and L4 s+1 uphill combined stall (lifting speed gates to 1.45/1.40),
    # while keeping 6.6's min_episode_time=0.5s 28/28 rest gate and mild leg protection.
    apply_him_reward_profile(cfg, "paper_stable_rest_laplace_v10")
    linear = cfg.rewards["track_linear_velocity"]
    linear.func = rewards.track_planar_velocity_heading_coupled
    linear.weight = 3.00
    linear.params = {
      "command_name": "twist",
      "fine_std": 0.16,
      "mid_std": 0.45,
      "coarse_std": 1.35,
      "fine_weight": 0.40,
      "mid_weight": 0.35,
      "command_threshold": 0.10,
      "yaw_cmd_threshold": 0.05,
      "yaw_err_deadzone": 0.22,
      "zero_yaw_rate_deadzone": 0.45,
      "yaw_cmd_rate_gain": 0.14,
      "yaw_err_scale": 0.50,
      "min_yaw_gate": 0.18,
      "heading_deadzone": 0.55,
      "heading_scale": 0.50,
      "min_heading_gate": 0.10,
    }
    angular = cfg.rewards["track_angular_velocity"]
    angular.func = rewards.track_yaw_velocity_anchor_gated
    angular.weight = 1.25
    angular.params = {
      "command_name": "twist",
      "std": 0.24,
      "gate_min_speed": 0.30,
      "gate_full_speed": 1.45,
      "gate_speed_frac": 0.72,
      "stall_yaw_floor": 0.24,
      "yaw_cmd_threshold": 0.05,
      "heading_deadzone": 0.45,
    }
    progress = cfg.rewards["terrain_progress"]
    progress.func = rewards.heading_locked_terrain_progress
    progress.weight = 0.58
    progress.params = {
      "command_name": "twist",
      "command_threshold": 0.10,
      "yaw_cmd_threshold": 0.05,
      "yaw_err_deadzone": 0.22,
      "zero_yaw_rate_deadzone": 0.45,
      "yaw_cmd_rate_gain": 0.14,
      "yaw_err_scale": 0.50,
      "min_yaw_gate": 0.18,
      "heading_deadzone": 0.45,
    }
    cfg.rewards["planar_stall_penalty"].weight = -0.60
    cfg.rewards["planar_stall_penalty"].params.update({
      "min_cmd_speed": 0.35,
      "full_cmd_speed": 0.80,
      "target_speed_cap": 1.40,
      "target_speed_frac": 0.68,
      "yaw_cmd_threshold": 0.05,
      "heading_deadzone": 0.45,
    })
    cfg.rewards["foot_slip"].weight = -0.08
    cfg.rewards["action_rate_l2"].weight = -0.009
    cfg.rewards["smoothness_l2"].weight = -0.0045
    stand = cfg.rewards["stand_still"]
    stand.func = rewards.stand_still_damped_contact_on_zero_command
    stand.weight = -1.05
    stand.params.update({
      "command_name": "twist",
      "contact_sensor_name": "feet_ground_contact",
      "vel_weight": 0.04,
      "air_weight": 0.30,
      "min_episode_time": 0.5,
    })
    cfg.rewards["is_terminated"].weight = -220.0
    cfg.rewards["base_height_l2"].weight = -2.0
    cfg.rewards["base_height_l2"].params.update({
      "max_pitch_slope": 0.80,
      "max_roll_slope": 0.48,
      "roughness_roll_scale": 0.036,
      "step_deadzone": 0.016,
      "step_boost_gain": 1.0,
      "step_max_boost": 0.100,
      "step_quantile": 0.90,
      "use_true_plane_protrusion": True,
    })
    cfg.rewards["body_orientation_l2"].weight = -0.30
    cfg.rewards["body_orientation_l2"].params.update({
      "max_pitch_slope": 0.80,
      "max_roll_slope": 0.48,
      "roughness_roll_scale": 0.036,
    })
    cfg.rewards["foot_clearance"] = RewardTermCfg(
      func=rewards.feet_step_adaptive_min_clearance,
      weight=-0.11,
      params={
        "target_height": 0.104,
        "height_sensor_name": "foot_height_scan",
        "step_sensor_name": "him_base_height_scan",
        "step_clearance_gain": 0.80,
        "max_pitch_slope": 0.80,
        "max_roll_slope": 0.48,
        "roughness_roll_scale": 0.036,
        "step_deadzone": 0.016,
        "step_boost_gain": 1.0,
        "step_max_boost": 0.100,
        "step_quantile": 0.90,
        "use_true_plane_protrusion": True,
        "command_name": "twist",
        "command_threshold": 0.1,
        "asset_cfg": deepcopy(cfg.rewards["foot_slip"].params["asset_cfg"]),
      },
    )
    cfg.rewards["nonfoot_terrain_touch"] = RewardTermCfg(
      func=rewards.nonfoot_terrain_touch_cost,
      weight=-0.35,
      params={
        "sensor_name": "nonfoot_ground_touch",
        "force_threshold": 0.8,
        "force_scale": 12.0,
      },
    )
    return
  if profile == "paper_stable_rest_laplace_v12":
    # 6.6: build on 6.4's clean v10 basin, shift anti-slip regularization toward
    # mu=0.60 traction robustness, gate damped standing contact after initial drop
    # settling (min_episode_time=0.5s) for zero rough-terrain reset tax, revert
    # harmful step_boost_gain=1.85 back to 1.0, tighten lateral roll and non-foot
    # terrain touch deterrence, and rebalance yaw/smooth r2 gates.
    apply_him_reward_profile(cfg, "paper_stable_rest_laplace_v10")
    linear = cfg.rewards["track_linear_velocity"]
    linear.func = rewards.track_planar_velocity_heading_coupled
    linear.weight = 2.75
    linear.params = {
      "command_name": "twist",
      "fine_std": 0.17,
      "mid_std": 0.46,
      "coarse_std": 1.20,
      "fine_weight": 0.45,
      "mid_weight": 0.34,
      "command_threshold": 0.10,
      "yaw_cmd_threshold": 0.05,
      "yaw_err_deadzone": 0.22,
      "zero_yaw_rate_deadzone": 0.45,
      "yaw_cmd_rate_gain": 0.12,
      "yaw_err_scale": 0.50,
      "min_yaw_gate": 0.18,
      "heading_deadzone": 0.55,
      "heading_scale": 0.50,
      "min_heading_gate": 0.10,
    }
    angular = cfg.rewards["track_angular_velocity"]
    angular.func = rewards.track_yaw_velocity_anchor_gated
    angular.weight = 1.35
    angular.params = {
      "command_name": "twist",
      "std": 0.23,
      "gate_min_speed": 0.30,
      "gate_full_speed": 1.35,
      "gate_speed_frac": 0.72,
      "stall_yaw_floor": 0.25,
      "yaw_cmd_threshold": 0.05,
      "heading_deadzone": 0.45,
    }
    progress = cfg.rewards["terrain_progress"]
    progress.func = rewards.heading_locked_terrain_progress
    progress.weight = 0.50
    progress.params = {
      "command_name": "twist",
      "command_threshold": 0.10,
      "yaw_cmd_threshold": 0.05,
      "yaw_err_deadzone": 0.22,
      "zero_yaw_rate_deadzone": 0.45,
      "yaw_cmd_rate_gain": 0.12,
      "yaw_err_scale": 0.50,
      "min_yaw_gate": 0.18,
      "heading_deadzone": 0.45,
    }
    cfg.rewards["planar_stall_penalty"].weight = -0.45
    cfg.rewards["planar_stall_penalty"].params.update({
      "min_cmd_speed": 0.35,
      "full_cmd_speed": 0.80,
      "target_speed_cap": 1.15,
      "target_speed_frac": 0.65,
      "yaw_cmd_threshold": 0.05,
      "heading_deadzone": 0.45,
    })
    cfg.rewards["foot_slip"].weight = -0.22
    stand = cfg.rewards["stand_still"]
    stand.func = rewards.stand_still_damped_contact_on_zero_command
    stand.weight = -1.10
    stand.params.update({
      "command_name": "twist",
      "contact_sensor_name": "feet_ground_contact",
      "vel_weight": 0.05,
      "air_weight": 0.35,
      "min_episode_time": 0.5,
    })
    cfg.rewards["is_terminated"].weight = -240.0
    cfg.rewards["base_height_l2"].weight = -2.0
    cfg.rewards["base_height_l2"].params.update({
      "max_pitch_slope": 0.80,
      "max_roll_slope": 0.45,
      "roughness_roll_scale": 0.028,
      "step_deadzone": 0.016,
      "step_boost_gain": 1.0,
      "step_max_boost": 0.095,
      "step_quantile": 0.90,
      "use_true_plane_protrusion": True,
    })
    cfg.rewards["body_orientation_l2"].weight = -0.32
    cfg.rewards["body_orientation_l2"].params.update({
      "max_pitch_slope": 0.80,
      "max_roll_slope": 0.45,
      "roughness_roll_scale": 0.028,
    })
    cfg.rewards["foot_clearance"] = RewardTermCfg(
      func=rewards.feet_step_adaptive_min_clearance,
      weight=-0.11,
      params={
        "target_height": 0.104,
        "height_sensor_name": "foot_height_scan",
        "step_sensor_name": "him_base_height_scan",
        "step_clearance_gain": 0.75,
        "max_pitch_slope": 0.80,
        "max_roll_slope": 0.45,
        "roughness_roll_scale": 0.028,
        "step_deadzone": 0.016,
        "step_boost_gain": 1.0,
        "step_max_boost": 0.095,
        "step_quantile": 0.90,
        "use_true_plane_protrusion": True,
        "command_name": "twist",
        "command_threshold": 0.1,
        "asset_cfg": deepcopy(cfg.rewards["foot_slip"].params["asset_cfg"]),
      },
    )
    cfg.rewards["nonfoot_terrain_touch"] = RewardTermCfg(
      func=rewards.nonfoot_terrain_touch_cost,
      weight=-0.60,
      params={
        "sensor_name": "nonfoot_ground_touch",
        "force_threshold": 0.5,
        "force_scale": 10.0,
      },
    )
    return
  if profile == "paper_stable_rest_laplace_v11":
    # 6.5: raise high-speed r2 motion gates above 0.70 m/s with command-scaled
    # yaw tolerance, align rough_slopes L5..L7 training prior, amplify step-edge
    # protrusion boost while curbed lateral roll & non-foot terrain contact guard
    # rear thighs, and damp zero-command joint/foot micro-tapping.
    apply_him_reward_profile(cfg, "paper_stable_rest_laplace_v10")
    linear = cfg.rewards["track_linear_velocity"]
    linear.func = rewards.track_planar_velocity_heading_coupled
    linear.weight = 2.80
    linear.params = {
      "command_name": "twist",
      "fine_std": 0.17,
      "mid_std": 0.48,
      "coarse_std": 1.25,
      "fine_weight": 0.44,
      "mid_weight": 0.34,
      "command_threshold": 0.10,
      "yaw_cmd_threshold": 0.05,
      "yaw_err_deadzone": 0.26,
      "zero_yaw_rate_deadzone": 0.45,
      "yaw_cmd_rate_gain": 0.16,
      "yaw_err_scale": 0.55,
      "min_yaw_gate": 0.20,
      "heading_deadzone": 0.55,
      "heading_scale": 0.50,
      "min_heading_gate": 0.10,
    }
    angular = cfg.rewards["track_angular_velocity"]
    angular.func = rewards.track_yaw_velocity_anchor_gated
    angular.weight = 1.28
    angular.params = {
      "command_name": "twist",
      "std": 0.24,
      "gate_min_speed": 0.30,
      "gate_full_speed": 1.65,
      "gate_speed_frac": 0.78,
      "stall_yaw_floor": 0.22,
      "yaw_cmd_threshold": 0.05,
      "heading_deadzone": 0.45,
    }
    progress = cfg.rewards["terrain_progress"]
    progress.func = rewards.heading_locked_terrain_progress
    progress.weight = 0.55
    progress.params = {
      "command_name": "twist",
      "command_threshold": 0.10,
      "yaw_cmd_threshold": 0.05,
      "yaw_err_deadzone": 0.26,
      "zero_yaw_rate_deadzone": 0.45,
      "yaw_cmd_rate_gain": 0.16,
      "yaw_err_scale": 0.55,
      "min_yaw_gate": 0.20,
      "heading_deadzone": 0.45,
    }
    cfg.rewards["planar_stall_penalty"].weight = -0.75
    cfg.rewards["planar_stall_penalty"].params.update({
      "min_cmd_speed": 0.35,
      "full_cmd_speed": 0.80,
      "target_speed_cap": 1.50,
      "target_speed_frac": 0.72,
      "yaw_cmd_threshold": 0.05,
      "heading_deadzone": 0.45,
    })
    stand = cfg.rewards["stand_still"]
    stand.func = rewards.stand_still_damped_contact_on_zero_command
    stand.weight = -1.40
    stand.params.update({
      "command_name": "twist",
      "contact_sensor_name": "feet_ground_contact",
      "vel_weight": 0.08,
      "air_weight": 0.80,
    })
    cfg.rewards["is_terminated"].weight = -210.0
    cfg.rewards["base_height_l2"].weight = -2.0
    cfg.rewards["base_height_l2"].params.update({
      "max_pitch_slope": 0.80,
      "max_roll_slope": 0.50,
      "roughness_roll_scale": 0.030,
      "step_deadzone": 0.015,
      "step_boost_gain": 1.85,
      "step_max_boost": 0.105,
      "step_quantile": 0.90,
      "use_true_plane_protrusion": True,
    })
    cfg.rewards["body_orientation_l2"].weight = -0.30
    cfg.rewards["body_orientation_l2"].params.update({
      "max_pitch_slope": 0.80,
      "max_roll_slope": 0.50,
      "roughness_roll_scale": 0.030,
    })
    cfg.rewards["foot_clearance"] = RewardTermCfg(
      func=rewards.feet_step_adaptive_min_clearance,
      weight=-0.12,
      params={
        "target_height": 0.106,
        "height_sensor_name": "foot_height_scan",
        "step_sensor_name": "him_base_height_scan",
        "step_clearance_gain": 0.95,
        "max_pitch_slope": 0.80,
        "max_roll_slope": 0.50,
        "roughness_roll_scale": 0.030,
        "step_deadzone": 0.015,
        "step_boost_gain": 1.85,
        "step_max_boost": 0.105,
        "step_quantile": 0.90,
        "use_true_plane_protrusion": True,
        "command_name": "twist",
        "command_threshold": 0.1,
        "asset_cfg": deepcopy(cfg.rewards["foot_slip"].params["asset_cfg"]),
      },
    )
    cfg.rewards["nonfoot_terrain_touch"] = RewardTermCfg(
      func=rewards.nonfoot_terrain_touch_cost,
      weight=-0.45,
      params={
        "sensor_name": "nonfoot_ground_touch",
        "force_threshold": 1.0,
        "force_scale": 15.0,
      },
    )
    return
  if profile == "paper_stable_rest_laplace_v10":
    # 6.4: close static yaw-farming statue trap on steep slopes with anchor-gated yaw
    # reward, bridge mid-range planar gradients with a 3-scale kernel, relax lateral
    # stair roll damping to prevent L3/L4 uphill thigh strikes, and scale swing foot
    # clearance up over detected step risers/obstacles.
    apply_him_reward_profile(cfg, "paper_stable_rest_laplace_v9")
    linear = cfg.rewards["track_linear_velocity"]
    linear.func = rewards.track_planar_velocity_heading_coupled
    linear.weight = 2.75
    linear.params = {
      "command_name": "twist",
      "fine_std": 0.18,
      "mid_std": 0.48,
      "coarse_std": 1.20,
      "fine_weight": 0.42,
      "mid_weight": 0.36,
      "command_threshold": 0.10,
      "yaw_cmd_threshold": 0.05,
      "yaw_err_deadzone": 0.22,
      "zero_yaw_rate_deadzone": 0.45,
      "yaw_err_scale": 0.45,
      "min_yaw_gate": 0.15,
      "heading_deadzone": 0.55,
      "heading_scale": 0.50,
      "min_heading_gate": 0.10,
    }
    angular = cfg.rewards["track_angular_velocity"]
    angular.func = rewards.track_yaw_velocity_anchor_gated
    angular.weight = 1.18
    angular.params = {
      "command_name": "twist",
      "std": 0.26,
      "gate_min_speed": 0.30,
      "gate_full_speed": 0.70,
      "gate_speed_frac": 0.75,
      "stall_yaw_floor": 0.25,
      "yaw_cmd_threshold": 0.05,
      "heading_deadzone": 0.45,
    }
    progress = cfg.rewards["terrain_progress"]
    progress.func = rewards.heading_locked_terrain_progress
    progress.weight = 0.52
    progress.params = {
      "command_name": "twist",
      "command_threshold": 0.10,
      "yaw_cmd_threshold": 0.05,
      "yaw_err_deadzone": 0.22,
      "zero_yaw_rate_deadzone": 0.45,
      "yaw_err_scale": 0.45,
      "min_yaw_gate": 0.15,
      "heading_deadzone": 0.45,
    }
    cfg.rewards["planar_stall_penalty"].weight = -0.55
    cfg.rewards["planar_stall_penalty"].params.update({
      "min_cmd_speed": 0.35,
      "full_cmd_speed": 0.75,
      "target_speed_cap": 0.70,
      "target_speed_frac": 0.60,
      "yaw_cmd_threshold": 0.05,
      "heading_deadzone": 0.45,
    })
    cfg.rewards["is_terminated"].weight = -200.0
    cfg.rewards["base_height_l2"].params.update({
      "max_pitch_slope": 0.80,
      "max_roll_slope": 0.58,
      "roughness_roll_scale": 0.065,
      "step_deadzone": 0.016,
      "step_max_boost": 0.105,
      "step_quantile": 0.90,
      "use_true_plane_protrusion": True,
    })
    cfg.rewards["body_orientation_l2"].params.update({
      "max_pitch_slope": 0.80,
      "max_roll_slope": 0.58,
      "roughness_roll_scale": 0.065,
    })
    cfg.rewards["foot_clearance"] = RewardTermCfg(
      func=rewards.feet_step_adaptive_min_clearance,
      weight=-0.11,
      params={
        "target_height": 0.102,
        "height_sensor_name": "foot_height_scan",
        "step_sensor_name": "him_base_height_scan",
        "step_clearance_gain": 0.80,
        "max_pitch_slope": 0.80,
        "max_roll_slope": 0.58,
        "roughness_roll_scale": 0.065,
        "step_deadzone": 0.016,
        "step_max_boost": 0.105,
        "step_quantile": 0.90,
        "use_true_plane_protrusion": True,
        "command_name": "twist",
        "command_threshold": 0.1,
        "asset_cfg": deepcopy(cfg.rewards["foot_slip"].params["asset_cfg"]),
      },
    )
    return
  if profile == "paper_stable_rest_laplace_v9":
    # 6.3: restore full ungated yaw gradient while coupling planar tracking and
    # terrain progress to yaw fidelity and launch heading retention to block
    # downhill U-turn and combined yaw-ignore exploits; add direct high-speed
    # stall penalty and expand step-edge lookahead to exact-binary (0.625, 0.50) / q0.90 (99 rays).
    apply_him_reward_profile(cfg, "paper_stable_rest_laplace_v8")
    sensors = tuple(s for s in cfg.scene.sensors or () if s.name != "him_base_height_scan")
    sensors += (RayCastSensorCfg(
      name="him_base_height_scan",
      frame=ObjRef(type="body", name="base_link", entity="robot"),
      ray_alignment="yaw",
      pattern=GridPatternCfg(size=(0.625, 0.50), resolution=0.0625),
      max_distance=5.0,
      exclude_parent_body=True,
      include_geom_groups=(0,),
    ),)
    cfg.scene.sensors = sensors
    linear = cfg.rewards["track_linear_velocity"]
    linear.func = rewards.track_planar_velocity_heading_coupled
    linear.weight = 2.40
    linear.params = {
      "command_name": "twist",
      "fine_std": 0.21,
      "coarse_std": 1.10,
      "fine_weight": 0.56,
      "command_threshold": 0.10,
      "yaw_cmd_threshold": 0.05,
      "yaw_err_deadzone": 0.20,
      "yaw_err_scale": 0.45,
      "min_yaw_gate": 0.15,
      "heading_deadzone": 0.55,
      "heading_scale": 0.50,
      "min_heading_gate": 0.10,
    }
    angular = cfg.rewards["track_angular_velocity"]
    angular.func = rewards.track_yaw_velocity_laplace
    angular.weight = 1.42
    angular.params = {"command_name": "twist", "std": 0.24}
    progress = cfg.rewards["terrain_progress"]
    progress.func = rewards.heading_locked_terrain_progress
    progress.weight = 0.42
    progress.params = {
      "command_name": "twist",
      "command_threshold": 0.10,
      "yaw_cmd_threshold": 0.05,
      "yaw_err_deadzone": 0.20,
      "yaw_err_scale": 0.45,
      "min_yaw_gate": 0.15,
      "heading_deadzone": 0.45,
    }
    cfg.rewards["planar_stall_penalty"] = RewardTermCfg(
      func=rewards.planar_stall_penalty,
      weight=-1.05,
      params={
        "command_name": "twist",
        "min_cmd_speed": 0.35,
        "full_cmd_speed": 0.75,
        "target_speed_cap": 0.45,
        "target_speed_frac": 0.50,
        "yaw_cmd_threshold": 0.05,
        "heading_deadzone": 0.45,
      },
    )
    cfg.rewards["is_terminated"].weight = -210.0
    base_height = cfg.rewards["base_height_l2"]
    base_height.params.update({
      "step_deadzone": 0.020,
      "step_max_boost": 0.095,
      "step_quantile": 0.90,
      "use_true_plane_protrusion": True,
    })
    foot_clearance = cfg.rewards["foot_clearance"]
    foot_clearance.weight = -0.095
    foot_clearance.params["target_height"] = 0.105
    return
  if profile == "paper_stable_rest_laplace_v8":
    # 6.1: prevent high-speed steep-slope stalling via motion-gated yaw reward,
    # eliminate smooth cross-slope clipping/boost artifacts with unclamped plane
    # residuals, and expand the base ray footprint to cover rear/lateral thigh steps.
    apply_him_reward_profile(cfg, "paper_stable_rest_laplace_v7")
    sensors = tuple(s for s in cfg.scene.sensors or () if s.name != "him_base_height_scan")
    sensors += (RayCastSensorCfg(
      name="him_base_height_scan",
      frame=ObjRef(type="body", name="base_link", entity="robot"),
      ray_alignment="yaw",
      pattern=GridPatternCfg(size=(0.55, 0.45), resolution=0.05),
      max_distance=5.0,
      exclude_parent_body=True,
      include_geom_groups=(0,),
    ),)
    cfg.scene.sensors = sensors
    linear = cfg.rewards["track_linear_velocity"]
    linear.weight = 2.35
    linear.params = {
      "command_name": "twist",
      "fine_std": 0.23,
      "coarse_std": 1.1,
      "fine_weight": 0.52,
    }
    angular = cfg.rewards["track_angular_velocity"]
    angular.func = rewards.track_yaw_velocity_motion_gated
    angular.weight = 1.28
    angular.params = {
      "command_name": "twist",
      "std": 0.26,
      "gate_min_speed": 0.30,
      "gate_full_speed": 0.70,
      "stall_yaw_floor": 0.25,
    }
    cfg.rewards["terrain_progress"].weight = 0.50
    cfg.rewards["is_terminated"].weight = -190.0
    base_height = cfg.rewards["base_height_l2"]
    base_height.func = rewards.base_step_protected_height_l2
    base_height.weight = -2.0
    base_height.params = {
      "target_height": GO2_HIM_BASE_HEIGHT_TARGET,
      "sensor_name": "him_base_height_scan",
      "max_pitch_slope": 0.80,
      "max_roll_slope": 0.55,
      "roughness_roll_scale": 0.025,
      "step_deadzone": 0.015,
      "step_max_boost": 0.085,
      "step_quantile": 0.80,
      "use_true_plane_protrusion": True,
    }
    orientation = cfg.rewards["body_orientation_l2"]
    orientation.func = rewards.anisotropic_terrain_orientation_l2
    orientation.weight = -0.30
    orientation.params.pop("max_slope", None)
    orientation.params["sensor_name"] = "him_base_height_scan"
    orientation.params["max_pitch_slope"] = 0.80
    orientation.params["max_roll_slope"] = 0.55
    orientation.params["roughness_roll_scale"] = 0.025
    cfg.rewards["vertical_velocity_l2"].weight = -0.25
    foot_clearance = cfg.rewards["foot_clearance"]
    foot_clearance.weight = -0.075
    foot_clearance.params["target_height"] = 0.10
    return
  if profile == "paper_stable_rest_laplace_v7":
    # 6.0: decouple steep uphill pitch alignment from step-riser lateral roll and
    # detect overhanging stair treads via upper-quantile ray residuals so blind
    # lateral/backward climbing clears step risers without thigh_contact.
    apply_him_reward_profile(cfg, "paper_stable_rest_laplace_v6")
    linear = cfg.rewards["track_linear_velocity"]
    linear.weight = 2.25
    linear.params = {
      "command_name": "twist",
      "fine_std": 0.22,
      "coarse_std": 1.0,
      "fine_weight": 0.58,
    }
    angular = cfg.rewards["track_angular_velocity"]
    angular.weight = 1.25
    angular.params["std"] = 0.26
    cfg.rewards["terrain_progress"].weight = 0.35
    cfg.rewards["is_terminated"].weight = -200.0
    base_height = cfg.rewards["base_height_l2"]
    base_height.func = rewards.base_step_protected_height_l2
    base_height.weight = -2.0
    base_height.params = {
      "target_height": GO2_HIM_BASE_HEIGHT_TARGET,
      "sensor_name": "him_base_height_scan",
      "max_pitch_slope": 0.75,
      "max_roll_slope": 0.22,
      "roughness_roll_scale": 0.035,
      "step_deadzone": 0.015,
      "step_max_boost": 0.075,
    }
    orientation = cfg.rewards["body_orientation_l2"]
    orientation.func = rewards.anisotropic_terrain_orientation_l2
    orientation.weight = -0.32
    orientation.params.pop("max_slope", None)
    orientation.params["sensor_name"] = "him_base_height_scan"
    orientation.params["max_pitch_slope"] = 0.75
    orientation.params["max_roll_slope"] = 0.22
    orientation.params["roughness_roll_scale"] = 0.035
    cfg.rewards["vertical_velocity_l2"].weight = -0.28
    foot_clearance = cfg.rewards["foot_clearance"]
    foot_clearance.weight = -0.09
    foot_clearance.params["target_height"] = 0.11
    return
  if profile == "paper_stable_rest_laplace_v6":
    # 5.21: replace world-horizontal orientation and vertical-Z height with local
    # terrain-plane-aligned orientation and normal height so steep L4 slopes and
    # L3/L4 stairs are climbed parallel to the incline without front-thigh scraping
    # or rear-leg overextension, while restoring 5.18's full uphill drive.
    apply_him_reward_profile(cfg, "paper_stable_rest_laplace_v5")
    linear = cfg.rewards["track_linear_velocity"]
    linear.weight = 2.2
    linear.params = {
      "command_name": "twist",
      "fine_std": 0.24,
      "coarse_std": 1.0,
      "fine_weight": 0.55,
    }
    angular = cfg.rewards["track_angular_velocity"]
    angular.weight = 1.22
    angular.params["std"] = 0.28
    cfg.rewards["terrain_progress"].weight = 0.35
    cfg.rewards["is_terminated"].weight = -180.0
    base_height = cfg.rewards["base_height_l2"]
    base_height.func = rewards.base_normal_height_above_terrain_l2
    base_height.weight = -1.8
    base_height.params = {
      "target_height": GO2_HIM_BASE_HEIGHT_TARGET,
      "sensor_name": "him_base_height_scan",
      "max_slope": 0.85,
    }
    orientation = cfg.rewards["body_orientation_l2"]
    orientation.func = rewards.terrain_orientation_l2
    orientation.weight = -0.30
    orientation.params["sensor_name"] = "him_base_height_scan"
    orientation.params["max_slope"] = 0.85
    cfg.rewards["vertical_velocity_l2"].weight = -0.30
    foot_clearance = cfg.rewards["foot_clearance"]
    foot_clearance.weight = -0.09
    foot_clearance.params["target_height"] = 0.10
    return
  if profile == "paper_stable_rest_laplace_v5":
    # 5.20: preserve 5.18's proven forward launch basin (coarse_std=1.0 + terrain_progress=0.30)
    # while restoring 5.17's 2:1 linear/yaw balance and proportional anti-thigh-contact hip/foot margins.
    apply_him_reward_profile(cfg, "paper_stable_rest_laplace_v3")
    linear = cfg.rewards["track_linear_velocity"]
    linear.weight = 2.1
    linear.params = {
      "command_name": "twist",
      "fine_std": 0.25,
      "coarse_std": 1.0,
      "fine_weight": 0.55,
    }
    angular = cfg.rewards["track_angular_velocity"]
    angular.weight = 1.15
    angular.params["std"] = 0.30
    cfg.rewards["terrain_progress"].weight = 0.30
    cfg.rewards["is_terminated"].weight = -160.0
    cfg.rewards["base_height_l2"].weight = -2.2
    cfg.rewards["body_orientation_l2"].weight = -0.35
    cfg.rewards["vertical_velocity_l2"].weight = -0.35
    cfg.rewards["action_rate_l2"].weight = -0.012
    cfg.rewards["smoothness_l2"].weight = -0.006
    foot_clearance = cfg.rewards["foot_clearance"]
    foot_clearance.weight = -0.08
    foot_clearance.params["target_height"] = 0.095
    return
  if profile == "paper_stable_rest_laplace_v4":
    # 5.19: tighten reward scale so is_terminated/base_height retain full deterrence against
    # thigh_contact, sharpen fine linear/angular tracking kernels, balance combined yaw priority,
    # and raise lower-bound foot terrain clearance to 0.11 m (8.8 cm sole clearance).
    apply_him_reward_profile(cfg, "paper_stable_rest_laplace_v3")
    linear = cfg.rewards["track_linear_velocity"]
    linear.weight = 1.6
    linear.params = {
      "command_name": "twist",
      "fine_std": 0.22,
      "coarse_std": 0.85,
      "fine_weight": 0.65,
    }
    angular = cfg.rewards["track_angular_velocity"]
    angular.weight = 1.05
    angular.params["std"] = 0.28
    cfg.rewards["terrain_progress"].weight = 0.10
    cfg.rewards["is_terminated"].weight = -250.0
    cfg.rewards["base_height_l2"].weight = -2.5
    cfg.rewards["vertical_velocity_l2"].weight = -0.5
    cfg.rewards["action_rate_l2"].weight = -0.015
    cfg.rewards["smoothness_l2"].weight = -0.006
    foot_clearance = cfg.rewards["foot_clearance"]
    foot_clearance.weight = -0.18
    foot_clearance.params["target_height"] = 0.11
    return
  if profile == "paper_stable_rest_laplace_v3":
    # 5.18: multiscale linear velocity kernel + truncated terrain progress to cure
    # steep uphill/upstairs stalling, lower-bound-only local terrain foot clearance
    # to avoid penalizing high stair steps, and tighter air-time limit before 1.0s.
    apply_him_reward_profile(cfg, "paper_stable_rest_laplace_v2")
    linear = cfg.rewards["track_linear_velocity"]
    linear.func = rewards.track_planar_velocity_multiscale
    linear.weight = 2.2
    linear.params = {
      "command_name": "twist",
      "fine_std": 0.28,
      "coarse_std": 1.0,
      "fine_weight": 0.55,
    }
    cfg.rewards["terrain_progress"].weight = 0.35
    foot_clearance = cfg.rewards["foot_clearance"]
    foot_clearance.func = rewards.feet_min_terrain_clearance
    foot_clearance.weight = -0.05
    foot_clearance.params["target_height"] = 0.08
    cfg.rewards["excess_swing_time"].params["max_air_time"] = 0.55
    return
  if profile == "paper_stable_rest_laplace_v2":
    # 5.17: sharpen Laplace tracking scales, lighten stair/slope vertical and
    # action drag, replace body-frame foot clearance with local terrain-relative
    # foot_height_scan clearance, and enable slip/swing regularization.
    apply_him_reward_profile(cfg, "paper_stable_rest_laplace")
    cfg.rewards["track_linear_velocity"].weight = 2.0
    cfg.rewards["track_linear_velocity"].params["std"] = 0.35
    cfg.rewards["track_angular_velocity"].weight = 1.0
    cfg.rewards["track_angular_velocity"].params["std"] = 0.35
    cfg.rewards["vertical_velocity_l2"].weight = -0.3
    cfg.rewards["smoothness_l2"].weight = -0.005
    cfg.rewards["foot_slip"].weight = -0.08
    cfg.rewards["foot_clearance"] = RewardTermCfg(
      func=rewards.feet_terrain_clearance,
      weight=-0.15,
      params={
        "target_height": 0.10,
        "height_sensor_name": "foot_height_scan",
        "command_name": "twist",
        "command_threshold": 0.1,
        "asset_cfg": deepcopy(cfg.rewards["foot_slip"].params["asset_cfg"]),
      },
    )
    cfg.rewards["excess_swing_time"] = RewardTermCfg(
      func=rewards.excess_feet_air_time,
      weight=-1.0,
      params={"sensor_name": "feet_ground_contact", "max_air_time": 1.0},
    )
    return
  if profile == "paper_stable_rest_laplace":
    # 5.16: change only the two tracking kernels.  The bounded positive reward
    # retains a survival incentive; all paper regularizers and the explicit
    # failure/zero-command costs remain unchanged.  This is a hypothesis to
    # evaluate, not a claim of equivalence to minimizing mean tracking error.
    apply_him_reward_profile(cfg, "paper_stable_rest")
    cfg.rewards["track_linear_velocity"].func = rewards.track_planar_velocity_laplace
    cfg.rewards["track_angular_velocity"].func = rewards.track_yaw_velocity_laplace
    return
  if profile == "paper_stable_rest":
    # 5.1 engineering objective: retain the paper terms, add an explicit
    # non-timeout failure cost and a soft nominal-joint cost ONLY at rest.
    # No action projection, fixed moving gait, extra sensor, or global tilt limit.
    apply_him_reward_profile(cfg, "paper_aligned")
    cfg.rewards["is_terminated"].weight = -100.0
    cfg.rewards["stand_still"].func = rewards.stand_still_on_zero_command
    for stale_key in ("command_threshold", "contact_sensor_name", "vel_weight", "air_weight", "min_episode_time"):
      cfg.rewards["stand_still"].params.pop(stale_key, None)
    cfg.rewards["stand_still"].weight = -1.0
    return
  if profile == "planar_v3_balanced_yaw_swing_limit":
    # 2.11: penalize the declared long-swing constraint, preserving every
    # existing tracking/standing term. Ordinary swings have zero added cost.
    apply_him_reward_profile(cfg, "planar_v3_balanced_yaw")
    cfg.rewards["excess_swing_time"] = RewardTermCfg(
      func=rewards.excess_feet_air_time, weight=-1.0,
      params={"sensor_name": "feet_ground_contact", "max_air_time": 1.0},
    )
    return
  if profile == "planar_v3_balanced_yaw_reciprocal_xy":
    apply_him_reward_profile(cfg, "planar_v3_balanced_yaw")
    cfg.rewards["track_linear_velocity"].func = rewards.track_planar_velocity_reciprocal
    return
  if profile == "planar_v3_balanced_yaw":
    # 2.0 controlled ablation: restore the author's relative XY/yaw reward
    # scales, without changing any other 1.6 term, observations or physics.
    # This is a declared objective change, not an established performance gain.
    apply_him_reward_profile(cfg, "planar_v3")
    angular = cfg.rewards["track_angular_velocity"]
    angular.params["std"] = 0.5
    angular.weight = 0.5
    return
  if profile == "planar_v3":
    # A named one-variable ablation: retain every other baseline_v2 term.
    apply_him_reward_profile(cfg, "baseline_v2")
    linear = cfg.rewards["track_linear_velocity"]
    linear.func = rewards.track_planar_velocity
    linear.params.pop("std_x")
    linear.params.pop("std_y")
    linear.params["std"] = 0.5
    return
  if profile not in ("legacy", "standing_pose", "split_tracking", "revised", "revised_strong_action", "baseline_v2", "paper_aligned"):
    raise ValueError(f"Unknown HIM reward profile: {profile}")
  # A CLI reward override must configure its measurement dependency too.
  # Keep the default baseline free of an unused raycast, without breaking an
  # explicit paper_aligned override in train/play/evaluate_startup.
  sensors = tuple(s for s in cfg.scene.sensors or () if s.name not in ("him_base_height_scan", "knee_height_scan"))
  if profile == "paper_aligned":
    sensors += (RayCastSensorCfg(
      name="him_base_height_scan",
      frame=ObjRef(type="body", name="base_link", entity="robot"),
      ray_alignment="yaw",
      pattern=GridPatternCfg(size=(0.3, 0.4), resolution=0.05),
      max_distance=5.0,
      exclude_parent_body=True,
      include_geom_groups=(0,),
    ),)
  cfg.scene.sensors = sensors

  for name in (*_PAPER_ONLY_REWARDS, "excess_swing_time", "planar_stall_penalty", "nonfoot_terrain_touch", "grounded_support", "heading_drift_penalty", "foot_gait", "planar_vel_error_l2norm", "planar_velocity_error_l2", "planar_vel_error_norm", "yaw_vel_error_l1norm", "yaw_vel_error_abs", "knee_terrain_clearance", "joint_torques_l2"):
    cfg.rewards.pop(name, None)
  foot_clearance = cfg.rewards.get("foot_clearance")
  if foot_clearance is not None and foot_clearance.func in (
    rewards.feet_clearance_body_frame, rewards.feet_terrain_clearance,
    rewards.feet_min_terrain_clearance, rewards.feet_step_adaptive_min_clearance,
  ):
    cfg.rewards.pop("foot_clearance")
  for name, weight in _LOCAL_HIM_REWARD_WEIGHTS.items():
    if name in cfg.rewards:
      cfg.rewards[name].weight = weight
  if "terrain_progress" in cfg.rewards:
    cfg.rewards["terrain_progress"].func = rewards.terrain_progress
    cfg.rewards["terrain_progress"].params = {"command_name": "twist", "command_threshold": 0.1}
  cfg.rewards["joint_acc_l2"].func = envs_mdp.joint_acc_l2

  # Restore the pre-revision definitions before applying the selected variant.
  cfg.rewards["pose"].func = rewards.variable_posture
  cfg.rewards["track_linear_velocity"].func = rewards.track_linear_velocity
  cfg.rewards["track_angular_velocity"].func = rewards.track_angular_velocity
  linear_params = cfg.rewards["track_linear_velocity"].params
  for stale_key in (
    "std_x", "std_y", "fine_std", "mid_std", "coarse_std", "fine_weight", "mid_weight",
    "linear_weight", "linear_max_err",
    "command_threshold", "yaw_cmd_threshold", "yaw_err_deadzone", "zero_yaw_rate_deadzone", "yaw_cmd_rate_gain",
    "yaw_err_scale", "min_yaw_gate", "heading_deadzone", "heading_scale", "min_heading_gate",
    "uturn_start_rad", "uturn_full_rad",
  ):
    linear_params.pop(stale_key, None)
  linear_params["std"] = 0.5
  for stale_key in (
    "gate_min_speed", "gate_ramp_speed", "gate_full_speed", "gate_speed_frac",
    "stall_yaw_floor", "yaw_cmd_threshold", "heading_deadzone",
    "uturn_start_rad", "uturn_full_rad",
  ):
    cfg.rewards["track_angular_velocity"].params.pop(stale_key, None)
  cfg.rewards["track_angular_velocity"].params["std"] = math.sqrt(0.5)
  cfg.rewards["body_ang_vel"].func = rewards.body_angular_velocity_penalty
  cfg.rewards["foot_slip"].func = rewards.feet_slip
  cfg.rewards["foot_slip"].params["command_threshold"] = 0.1
  if "soft_landing" in cfg.rewards:
    cfg.rewards["soft_landing"].func = rewards.soft_landing
    cfg.rewards["soft_landing"].params = {
      "sensor_name": "feet_ground_contact",
      "command_name": "twist",
      "command_threshold": 0.1,
    }
  cfg.rewards["stand_still"].func = rewards.stand_still
  cfg.rewards["stand_still"].params["command_threshold"] = 0.1
  for stale_key in ("contact_sensor_name", "vel_weight", "air_weight", "min_episode_time"):
    cfg.rewards["stand_still"].params.pop(stale_key, None)
  cfg.rewards["body_orientation_l2"].func = rewards.body_orientation_l2
  for stale_key in ("sensor_name", "max_slope", "max_pitch_slope", "max_roll_slope", "roughness_roll_scale"):
    cfg.rewards["body_orientation_l2"].params.pop(stale_key, None)
  cfg.rewards["body_orientation_l2"].weight = -1.0
  cfg.rewards["angular_momentum"].weight = -0.025
  cfg.rewards["action_rate_l2"].weight = -0.1
  cfg.rewards.pop("vertical_velocity_l2", None)
  if hasattr(cfg, "observations") and isinstance(cfg.observations, dict):
    for group in ("actor", "critic"):
      grp = cfg.observations.get(group)
      if grp is not None and "phase" in grp.terms and grp.terms["phase"].func is observations.adaptive_gait_phase:
        grp.terms["phase"].func = observations.phase_for_commanded_motion
        grp.terms["phase"].params = {"period": 0.6, "command_name": "twist"}

  if profile == "paper_aligned":
    _apply_paper_aligned_rewards(cfg)
    return

  if profile in ("standing_pose", "revised", "revised_strong_action", "baseline_v2"):
    cfg.rewards["pose"].func = rewards.standing_posture
  if profile in ("split_tracking", "revised", "revised_strong_action", "baseline_v2"):
    cfg.rewards["track_linear_velocity"].func = rewards.track_planar_velocity
    cfg.rewards["track_angular_velocity"].func = rewards.track_yaw_velocity
    cfg.rewards["body_ang_vel"].func = rewards.roll_pitch_velocity_l2
    cfg.rewards["vertical_velocity_l2"] = RewardTermCfg(
      func=rewards.vertical_velocity_l2, weight=-0.2,
    )
  if profile in ("revised", "revised_strong_action", "baseline_v2"):
    cfg.rewards["body_orientation_l2"].weight = -0.2
    cfg.rewards["angular_momentum"].weight = 0.0
    cfg.rewards["action_rate_l2"].weight = -0.01
  if profile == "revised_strong_action":
    cfg.rewards["action_rate_l2"].weight = -0.1
  if profile == "baseline_v2":
    cfg.rewards["pose"].func = rewards.commanded_standing_posture
    cfg.rewards["stand_still"].func = rewards.stand_still_on_zero_command
    cfg.rewards["stand_still"].params.pop("command_threshold")
    cfg.rewards["track_linear_velocity"].func = rewards.track_planar_velocity_anisotropic
    linear_params.pop("std")
    linear_params.update(std_x=0.5, std_y=0.15)
    cfg.rewards["track_angular_velocity"].params["std"] = 0.2
    cfg.rewards["joint_acc_l2"].func = rewards.him_joint_acceleration_l2
