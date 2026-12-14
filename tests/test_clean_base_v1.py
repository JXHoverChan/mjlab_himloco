"""Pure-CPU tests for clean_base_v1 reward profile, pure velocity errors, hip termination, and DR."""

from __future__ import annotations

from dataclasses import asdict, fields, replace
from pathlib import Path
import sys
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(REPO_ROOT))

from src.mujoco_warp_runtime import configure_runtime

configure_runtime()

import mjlab
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.os import dump_yaml
import pytest
import torch
import tyro

from scripts.record_him_terrain_videos import build_clip_env_cfg, build_multispeed_flat_clip_spec
from scripts.train import TrainConfig
from src.experiment_control.blind_training import validate_blind_actor_config
from src.experiment_control.him_accuracy_recipe import configuration_snapshot
from src.tasks.velocity.config.go2.env_cfgs import (
  HIMLpAcrlGo2EnvCfg,
  HIMloco_Go2_LPACRL_env_cfg,
  HIMloco_Go2_env_cfg,
)
from src.tasks.velocity.mdp import observations as vel_obs
from src.tasks.velocity.mdp import rewards as vel_rewards
from src.tasks.velocity.mdp.reward_profiles import apply_him_reward_profile


def test_unclamped_velocity_error_functions_active_at_all_commands() -> None:
  commands = torch.tensor(
    [
      [0.0, 0.0, 0.0],
      [1.5, 0.0, 0.0],
      [2.0, -1.0, 4.0],
    ],
    dtype=torch.float32,
  )
  lin_vel = torch.tensor(
    [
      [0.3, -0.4, 9.0],
      [0.5, 0.0, -5.0],
      [-2.0, 2.0, 1.0],
    ],
    dtype=torch.float32,
  )
  ang_vel = torch.tensor(
    [
      [5.0, -5.0, -0.25],
      [0.0, 0.0, 1.2],
      [0.0, 0.0, 0.0],
    ],
    dtype=torch.float32,
  )
  fake_env = SimpleNamespace(
    command_manager=SimpleNamespace(get_command=lambda _: commands),
    scene={
      "robot": SimpleNamespace(
        data=SimpleNamespace(root_link_lin_vel_b=lin_vel, root_link_ang_vel_b=ang_vel)
      )
    },
  )

  lin_err = vel_rewards.planar_velocity_error_norm(fake_env, command_name="twist")
  yaw_err = vel_rewards.yaw_velocity_error_abs(fake_env, command_name="twist")

  torch.testing.assert_close(lin_err, torch.tensor([0.5, 1.0, 5.0]))
  torch.testing.assert_close(yaw_err, torch.tensor([0.25, 1.2, 4.0]))
  assert not torch.cuda.is_initialized()


def test_clean_base_v1_profile_contract_idempotent_and_roundtrips(tmp_path: Path) -> None:
  legacy_cfg = HIMloco_Go2_env_cfg(reward_profile="legacy")
  legacy_snap = configuration_snapshot(legacy_cfg)

  cfg = HIMloco_Go2_env_cfg(reward_profile="clean_base_v1")
  obs_ref = cfg.observations
  first_snap = configuration_snapshot(cfg)
  apply_him_reward_profile(cfg, "clean_base_v1")
  assert cfg.observations is obs_ref
  assert configuration_snapshot(cfg) == first_snap

  # Exact reward dictionary & zero-deadzone / zero-clamp contract.
  assert len(cfg.rewards) == 24
  assert cfg.rewards["pose"].weight == 0.0
  assert cfg.rewards["angular_momentum"].weight == 0.0

  for forbidden in (
    "heading_drift_penalty",
    "planar_velocity_error_l2",
    "yaw_vel_error_l1norm",
    "excess_swing_time",
    "planar_stall_penalty",
    "nonfoot_terrain_touch",
    "grounded_support",
  ):
    assert forbidden not in cfg.rewards

  expected_weights = {
    "track_linear_velocity": 2.50,
    "planar_vel_error_norm": -0.80,
    "terrain_progress": 0.50,
    "track_angular_velocity": 1.50,
    "yaw_vel_error_abs": -0.45,
    "foot_gait": 0.75,
    "foot_clearance": -1.40,
    "knee_terrain_clearance": -18.0,
    "base_height_l2": -1.50,
    "body_orientation_l2": -0.60,
    "vertical_velocity_l2": -0.60,
    "body_ang_vel": -0.08,
    "soft_landing": -1.5e-3,
    "foot_slip": -0.35,
    "joint_torques_l2": -1.5e-4,
    "joint_power": -5.0e-4,
    "joint_acc_l2": -5.0e-7,
    "action_rate_l2": -0.012,
    "smoothness_l2": -0.004,
    "joint_pos_limits": -0.5,
    "stand_still": -1.0,
    "is_terminated": -250.0,
  }
  for name, weight in expected_weights.items():
    assert name in cfg.rewards
    assert cfg.rewards[name].weight == pytest.approx(weight)
    assert "max_error" not in cfg.rewards[name].params
    if "command_threshold" in cfg.rewards[name].params:
      assert cfg.rewards[name].params["command_threshold"] == 0.0

  assert cfg.rewards["track_linear_velocity"].func is vel_rewards.track_planar_velocity_laplace
  assert cfg.rewards["track_linear_velocity"].params == {"command_name": "twist", "std": 0.45}
  assert cfg.rewards["planar_vel_error_norm"].func is vel_rewards.planar_velocity_error_norm
  assert cfg.rewards["track_angular_velocity"].func is vel_rewards.track_yaw_velocity_laplace
  assert cfg.rewards["track_angular_velocity"].params == {"command_name": "twist", "std": 0.30}
  assert cfg.rewards["yaw_vel_error_abs"].func is vel_rewards.yaw_velocity_error_abs
  assert cfg.rewards["foot_gait"].func is vel_rewards.feet_gait_adaptive_phase
  assert cfg.rewards["foot_clearance"].func is vel_rewards.feet_min_terrain_clearance
  assert cfg.rewards["foot_clearance"].params["target_height"] == pytest.approx(0.10)
  assert cfg.rewards["knee_terrain_clearance"].func is vel_rewards.knee_terrain_clearance_penalty
  assert cfg.rewards["knee_terrain_clearance"].params == {
    "min_clearance": 0.085,
    "sensor_name": "knee_height_scan",
    "command_name": None,
    "linear_weight": 0.0,
  }
  assert cfg.rewards["base_height_l2"].func is vel_rewards.base_normal_height_above_terrain_l2
  assert cfg.rewards["base_height_l2"].params == {
    "target_height": 0.315,
    "sensor_name": "him_base_height_scan",
    "max_slope": 0.85,
  }
  assert cfg.rewards["body_orientation_l2"].func is vel_rewards.terrain_orientation_l2
  assert cfg.rewards["body_orientation_l2"].params["max_slope"] == pytest.approx(0.85)
  assert cfg.rewards["stand_still"].func is vel_rewards.stand_still_on_zero_command

  # Phase observations & sensors
  for grp in ("actor", "critic"):
    assert cfg.observations[grp].terms["phase"].func is vel_obs.adaptive_gait_phase
  sensors_by_name = {s.name: s for s in (cfg.scene.sensors or ())}
  assert tuple(sensors_by_name["him_base_height_scan"].pattern.size) == pytest.approx((0.625, 0.50))
  assert sensors_by_name["him_base_height_scan"].pattern.resolution == pytest.approx(0.0625)
  assert "knee_height_scan" in sensors_by_name
  assert len(sensors_by_name["knee_height_scan"].frame) == 4
  assert sensors_by_name["knee_height_scan"].reduction == "min"

  # Saved YAML phase round-trip into evaluation config
  yaml_path = tmp_path / "env.yaml"
  dump_yaml(yaml_path, asdict(cfg))
  eval_cfg = build_clip_env_cfg(build_multispeed_flat_clip_spec(), history_length=24, saved_env_path=yaml_path)
  assert eval_cfg.observations["actor"].terms["phase"].func is vel_obs.adaptive_gait_phase

  # Exact round-trip back to legacy
  apply_him_reward_profile(cfg, "legacy")
  assert cfg.observations is obs_ref
  assert cfg.observations["actor"].terms["phase"].func is vel_obs.phase_for_commanded_motion
  assert configuration_snapshot(cfg) == legacy_snap
  assert not torch.cuda.is_initialized()


def test_lp_acrl_opt_in_hip_termination_and_dr_ordering() -> None:
  default_lp = HIMloco_Go2_LPACRL_env_cfg()
  assert default_lp.terminate_hip_ground_contact is False
  assert default_lp.base_inertia_alpha_range == (0.0, 0.0)
  assert default_lp.reset_joint_pos_range == (0.0, 0.0)
  assert "hip_ground_contact" not in default_lp.terminations
  assert "base_pseudo_inertia" not in default_lp.events
  assert "hip_ground_touch" not in {s.name for s in (default_lp.scene.sensors or ())}

  configured = replace(
    default_lp,
    terminate_body_ground_contact=True,
    terminate_hip_ground_contact=True,
    foot_friction_range=(0.40, 1.25),
    push_interval_s=(6.0, 10.0),
    base_inertia_alpha_range=(-0.06, 0.08),
    reset_joint_pos_range=(-0.08, 0.08),
    enable_aux_terrain_state=True,
  )
  apply_him_reward_profile(configured, "clean_base_v1")
  validate_blind_actor_config(configured)

  # Terminations: red-line suite without any calf termination
  assert set(configured.terminations) == {
    "time_out",
    "fell_over",
    "task_patch_bounds",
    "illegal_contact_1",
    "leg_self_collision",
    "body_ground_contact",
    "hip_ground_contact",
  }
  hip_sensor = next(s for s in configured.scene.sensors if s.name == "hip_ground_touch")
  assert tuple(hip_sensor.primary.pattern) == (
    "FR_hip_collision",
    "FL_hip_collision",
    "RR_hip_collision",
    "RL_hip_collision",
  )
  assert configured.terminations["hip_ground_contact"].params["force_threshold"] == pytest.approx(1.0)
  assert "aux_state" in configured.observations
  assert "knee_height_scaled" in configured.observations["critic"].terms
  assert "terrain_plane_body" in configured.observations["critic"].terms

  # Event order: base_pseudo_inertia MUST precede base_com so COM offset is not overwritten
  event_names = list(configured.events.keys())
  assert "base_pseudo_inertia" in event_names
  assert "base_com" in event_names
  assert event_names.index("base_pseudo_inertia") < event_names.index("base_com")
  assert configured.events["base_pseudo_inertia"].params["alpha_range"] == pytest.approx((-0.06, 0.08))
  assert configured.events["reset_robot_joints"].params["position_range"] == pytest.approx((-0.08, 0.08))
  assert configured.events["foot_friction"].params["ranges"] == pytest.approx((0.40, 1.25))
  assert configured.events["push_robot"].interval_range_s == pytest.approx((6.0, 10.0))

  # Idempotency under replace / toggle-off
  rebuilt = replace(configured, terminate_hip_ground_contact=True)
  assert sum(1 for s in rebuilt.scene.sensors if s.name == "hip_ground_touch") == 1
  disabled = replace(
    configured,
    terminate_hip_ground_contact=False,
    base_inertia_alpha_range=(0.0, 0.0),
    reset_joint_pos_range=(0.0, 0.0),
  )
  assert "hip_ground_contact" not in disabled.terminations
  assert "hip_ground_touch" not in {s.name for s in (disabled.scene.sensors or ())}
  assert "base_pseudo_inertia" not in disabled.events
  assert disabled.events["reset_robot_joints"].params["position_range"] == (0.0, 0.0)

  # Bounds validation
  with pytest.raises(ValueError, match="terminate_hip_ground_contact"):
    replace(default_lp, terminate_hip_ground_contact="yes")  # type: ignore[arg-type]
  with pytest.raises(ValueError, match="base_inertia_alpha_range"):
    replace(default_lp, base_inertia_alpha_range=(0.1, -0.1))
  with pytest.raises(ValueError, match="base_inertia_alpha_range"):
    replace(default_lp, base_inertia_alpha_range=(-0.8, 0.1))
  with pytest.raises(ValueError, match="reset_joint_pos_range"):
    replace(default_lp, reset_joint_pos_range=(0.1, -0.1))
  with pytest.raises(ValueError, match="terrain_poses_v1"):
    replace(
      default_lp,
      lp_acrl=replace(default_lp.lp_acrl, initial_state_profile="terrain_poses_v1"),
      reset_joint_pos_range=(-0.08, 0.08),
    )
  tp_ok = replace(
    default_lp,
    lp_acrl=replace(default_lp.lp_acrl, initial_state_profile="terrain_poses_v1"),
    reset_joint_pos_range=(0.0, 0.0),
  )
  assert tp_ok.events["reset_robot_joints"].params["position_range"] == (0.0, 0.0)
  assert not torch.cuda.is_initialized()


def test_clean_base_v1_tyro_cli_parsing_and_cpu_env_physics() -> None:
  cli_args = [
    "--reward-profile", "clean_base_v1",
    "--env.lp-acrl.initial-state-profile", "terrain_poses_v1",
    "--env.terminate-body-ground-contact", "True",
    "--env.terminate-hip-ground-contact", "True",
    "--env.foot-friction-range", "(0.40,1.25)",
    "--env.push-interval-s", "(6.0,10.0)",
    "--env.base-inertia-alpha-range", "(-0.06,0.08)",
    "--env.enable-aux-terrain-state", "True",
  ]
  parsed = tyro.cli(
    TrainConfig,
    args=cli_args,
    default=TrainConfig.from_task("Unitree-Go2-HIM-LP-ACRL"),
    config=mjlab.TYRO_FLAGS,
  )
  cfg = parsed.env
  assert isinstance(cfg, HIMLpAcrlGo2EnvCfg)
  apply_him_reward_profile(cfg, parsed.reward_profile)
  validate_blind_actor_config(cfg)
  assert cfg.terminate_hip_ground_contact is True
  assert cfg.base_inertia_alpha_range == pytest.approx((-0.06, 0.08))
  assert cfg.reset_joint_pos_range == (0.0, 0.0)
  assert cfg.foot_friction_range == pytest.approx((0.40, 1.25))

  # CPU env smoke test + verify BOTH pseudo_inertia and base_com randomize body_link
  cfg.scene.num_envs = 4
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None
  base_play_false = HIMloco_Go2_env_cfg(play=False)
  cfg.commands["twist"] = base_play_false.commands["twist"]
  cfg.events["reset_base"] = base_play_false.events["reset_base"]
  cfg.curriculum.clear()
  cfg.metrics.clear()
  cfg.events.pop("task_terrain_storage", None)
  cfg.events.pop("randomize_terrain", None)
  cfg.terminations.pop("task_patch_bounds", None)
  cfg.terminations.pop("terrain_bounds", None)

  env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
  try:
    robot = env.scene["robot"]
    base_cfg = SceneEntityCfg("robot", body_names=("base_link",))
    base_cfg.resolve(env.scene)
    base_body_id = int(robot.indexing.body_ids[base_cfg.body_ids][0])

    # Startup events already ran inside ManagerBasedRlEnv.__init__
    masses = env.sim.model.body_mass[:, base_body_id]
    inertias = env.sim.model.body_inertia[:, base_body_id, :]
    ipos = env.sim.model.body_ipos[:, base_body_id, :]
    assert float(masses.std().item()) > 1e-3
    assert float(inertias.std(dim=0).min().item()) > 1e-4
    assert float(ipos.std(dim=0).min().item()) > 1e-3

    obs, _ = env.reset(seed=42)
    assert torch.isfinite(obs["actor"]).all()
    assert torch.isfinite(obs["critic"]).all()
    assert torch.isfinite(obs["aux_state"]).all()
    zeros = torch.zeros((4, 12), dtype=torch.float32)
    for _ in range(5):
      obs, rewards_t, terms, truncs, _ = env.step(zeros)
      assert torch.isfinite(rewards_t).all()
      assert torch.isfinite(obs["actor"]).all()
      assert torch.isfinite(obs["aux_state"]).all()
      assert terms.shape == (4,)
      assert truncs.shape == (4,)
  finally:
    env.close()
  assert not torch.cuda.is_initialized()
