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
from mjlab.sensor import GridPatternCfg, ObjRef, RayCastSensorCfg

from . import rewards

RewardProfile = Literal[
  "legacy", "standing_pose", "split_tracking", "revised", "revised_strong_action", "baseline_v2",
  "paper_aligned",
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
  if profile not in ("legacy", "standing_pose", "split_tracking", "revised", "revised_strong_action", "baseline_v2", "paper_aligned"):
    raise ValueError(f"Unknown HIM reward profile: {profile}")
  # A CLI reward override must configure its measurement dependency too.
  # Keep the default baseline free of an unused raycast, without breaking an
  # explicit paper_aligned override in train/play/evaluate_startup.
  sensors = tuple(s for s in cfg.scene.sensors or () if s.name != "him_base_height_scan")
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

  for name in _PAPER_ONLY_REWARDS:
    cfg.rewards.pop(name, None)
  foot_clearance = cfg.rewards.get("foot_clearance")
  if foot_clearance is not None and foot_clearance.func is rewards.feet_clearance_body_frame:
    cfg.rewards.pop("foot_clearance")
  for name, weight in _LOCAL_HIM_REWARD_WEIGHTS.items():
    if name in cfg.rewards:
      cfg.rewards[name].weight = weight
  cfg.rewards["joint_acc_l2"].func = envs_mdp.joint_acc_l2

  # Restore the pre-revision definitions before applying the selected variant.
  cfg.rewards["pose"].func = rewards.variable_posture
  cfg.rewards["track_linear_velocity"].func = rewards.track_linear_velocity
  cfg.rewards["track_angular_velocity"].func = rewards.track_angular_velocity
  linear_params = cfg.rewards["track_linear_velocity"].params
  linear_params.pop("std_x", None)
  linear_params.pop("std_y", None)
  linear_params["std"] = 0.5
  cfg.rewards["track_angular_velocity"].params["std"] = math.sqrt(0.5)
  cfg.rewards["body_ang_vel"].func = rewards.body_angular_velocity_penalty
  cfg.rewards["stand_still"].func = rewards.stand_still
  cfg.rewards["stand_still"].params["command_threshold"] = 0.1
  cfg.rewards["body_orientation_l2"].weight = -1.0
  cfg.rewards["angular_momentum"].weight = -0.025
  cfg.rewards["action_rate_l2"].weight = -0.1
  cfg.rewards.pop("vertical_velocity_l2", None)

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
