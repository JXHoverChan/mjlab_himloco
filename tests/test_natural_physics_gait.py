"""Pure-CPU unit tests for the natural_physics_v1 gait profile and multispeed video spec."""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(REPO_ROOT))

from src.mujoco_warp_runtime import configure_runtime

configure_runtime()

import pytest
import torch

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from scripts.record_him_terrain_videos import (
  build_clip_env_cfg,
  build_command_schedule,
  build_multispeed_flat_clip_spec,
  filter_clip_bank,
  parse_args as parse_video_args,
)
from src.experiment_control.blind_training import validate_blind_actor_config
from src.experiment_control.him_accuracy_recipe import configuration_snapshot
from src.tasks.velocity.config.go2.env_cfgs import (
  HIMLpAcrlGo2EnvCfg,
  HIMloco_Go2_env_cfg,
)
from src.tasks.velocity.mdp import rewards as vel_rewards
from src.tasks.velocity.mdp.reward_profiles import apply_him_reward_profile


def test_natural_physics_v1_idempotent_and_roundtrips_to_legacy() -> None:
  legacy_fresh = HIMloco_Go2_env_cfg(reward_profile="legacy")
  legacy_snap = configuration_snapshot(legacy_fresh)

  cfg = HIMloco_Go2_env_cfg(reward_profile="natural_physics_v1")
  first_snap = configuration_snapshot(cfg)
  apply_him_reward_profile(cfg, "natural_physics_v1")
  assert configuration_snapshot(cfg) == first_snap

  apply_him_reward_profile(cfg, "legacy")
  assert configuration_snapshot(cfg) == legacy_snap
  assert not torch.cuda.is_initialized()


def test_natural_physics_v1_uses_only_clean_physical_terms() -> None:
  cfg = HIMloco_Go2_env_cfg(reward_profile="natural_physics_v1")

  forbidden_terms = (
    "foot_gait",
    "excess_swing_time",
    "planar_stall_penalty",
    "planar_vel_error_l2norm",
    "yaw_vel_error_l1norm",
    "knee_terrain_clearance",
    "foot_clearance",
  )
  for term in forbidden_terms:
    assert term not in cfg.rewards or cfg.rewards[term].weight == 0.0

  assert cfg.rewards["pose"].weight == 0.0
  assert cfg.rewards["angular_momentum"].weight == 0.0

  expected_weights = {
    "track_linear_velocity": 1.5,
    "track_angular_velocity": 0.75,
    "terrain_progress": 0.25,
    "soft_landing": -2.0e-3,
    "joint_torques_l2": -1.5e-4,
    "joint_power": -5.0e-4,
    "joint_acc_l2": -5.0e-7,
    "action_rate_l2": -0.03,
    "smoothness_l2": -0.01,
    "foot_slip": -0.15,
    "body_orientation_l2": -0.3,
    "body_ang_vel": -0.05,
    "vertical_velocity_l2": -0.15,
    "base_height_l2": -0.6,
    "joint_pos_limits": -0.5,
    "stand_still": -1.0,
    "is_terminated": -200.0,
  }
  for name, weight in expected_weights.items():
    assert name in cfg.rewards
    assert cfg.rewards[name].weight == pytest.approx(weight)
  assert cfg.rewards["base_height_l2"].params["target_height"] == pytest.approx(0.305)
  assert cfg.rewards["base_height_l2"].params["sensor_name"] == "him_base_height_scan"


def test_natural_physics_v1_preserves_lp_acrl_aux_sensors_and_blind_contract() -> None:
  base = HIMloco_Go2_env_cfg(play=False)
  values = {f.name: getattr(base, f.name) for f in fields(ManagerBasedRlEnvCfg)}
  cfg = HIMLpAcrlGo2EnvCfg(**values, enable_aux_terrain_state=True)

  apply_him_reward_profile(cfg, "natural_physics_v1")
  validate_blind_actor_config(cfg)

  sensors_by_name = {s.name: s for s in (cfg.scene.sensors or ())}
  assert "him_base_height_scan" in sensors_by_name
  assert tuple(sensors_by_name["him_base_height_scan"].pattern.size) == pytest.approx((0.625, 0.50))
  assert sensors_by_name["him_base_height_scan"].pattern.resolution == pytest.approx(0.0625)
  assert "knee_height_scan" in sensors_by_name
  assert "aux_state" in cfg.observations
  assert "knee_height_scaled" in cfg.observations["critic"].terms
  assert "terrain_plane_body" in cfg.observations["critic"].terms
  assert not torch.cuda.is_initialized()


def test_natural_physics_v1_cpu_env_reset_and_step_finite() -> None:
  cfg = HIMloco_Go2_env_cfg(play=False, reward_profile="natural_physics_v1")
  cfg.scene.num_envs = 2
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None
  cfg.curriculum.pop("terrain_levels", None)
  cfg.curriculum.pop("command_vel", None)
  cfg.terminations.pop("terrain_bounds", None)
  cfg.events.pop("randomize_terrain", None)

  env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
  try:
    obs, _ = env.reset(seed=42)
    assert torch.isfinite(obs["actor"]).all()
    assert torch.isfinite(obs["critic"]).all()
    zeros = torch.zeros((2, 12), dtype=torch.float32)
    for _ in range(5):
      obs, rewards_t, terms, truncs, _ = env.step(zeros)
      assert torch.isfinite(rewards_t).all()
      assert torch.isfinite(obs["actor"]).all()
      assert terms.shape == (2,)
      assert truncs.shape == (2,)
  finally:
    env.close()
  assert not torch.cuda.is_initialized()


def test_multispeed_flat_clip_spec_and_cli_args() -> None:
  clip = build_multispeed_flat_clip_spec()
  assert clip.terrain_key == "flat_multispeed"
  assert clip.filename == "00_flat_multispeed.mp4"
  assert filter_clip_bank(clip) == ()
  assert len(clip.segments) == 1
  seg = clip.segments[0]
  assert seg.is_flat is True
  assert seg.duration_s == pytest.approx(12.0)

  sched = build_command_schedule(seg, device="cpu")
  torch.testing.assert_close(sched[0], torch.tensor([0.0, 0.0, 0.0]))
  torch.testing.assert_close(sched[75], torch.tensor([0.45, 0.0, 0.0]))
  torch.testing.assert_close(sched[250], torch.tensor([0.80, 0.0, 0.0]))
  torch.testing.assert_close(sched[425], torch.tensor([1.50, 0.0, 0.0]))

  env_cfg = build_clip_env_cfg(clip, history_length=24, seed=20261010)
  assert list(env_cfg.scene.terrain.terrain_generator.sub_terrains.keys()) == ["flat"]

  args = parse_video_args(
    ["--checkpoint", "a.pt", "--output-dir", "out", "--include-multispeed"]
  )
  assert args.include_multispeed is True
  args_subset = parse_video_args(
    [
      "--checkpoint",
      "a.pt",
      "--output-dir",
      "out",
      "--terrains",
      "flat_multispeed",
      "flat",
    ]
  )
  assert args_subset.terrains == ["flat_multispeed", "flat"]


def test_natural_physics_v2_recalibrated_terms_roundtrip_and_aux_sensors() -> None:
  legacy_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile="legacy"))

  cfg = HIMloco_Go2_env_cfg(reward_profile="natural_physics_v2")
  snap_v2 = configuration_snapshot(cfg)
  apply_him_reward_profile(cfg, "natural_physics_v2")
  assert configuration_snapshot(cfg) == snap_v2

  for term in (
    "foot_gait",
    "excess_swing_time",
    "planar_stall_penalty",
    "planar_vel_error_l2norm",
    "yaw_vel_error_l1norm",
    "knee_terrain_clearance",
    "foot_clearance",
  ):
    assert term not in cfg.rewards or cfg.rewards[term].weight == 0.0

  assert cfg.rewards["track_linear_velocity"].func is vel_rewards.track_planar_velocity_multiscale
  assert cfg.rewards["track_linear_velocity"].weight == pytest.approx(2.5)
  assert cfg.rewards["track_linear_velocity"].params == {
    "command_name": "twist",
    "fine_std": 0.45,
    "coarse_std": 1.20,
    "fine_weight": 0.50,
  }
  assert cfg.rewards["track_angular_velocity"].func is vel_rewards.track_yaw_velocity_laplace
  assert cfg.rewards["track_angular_velocity"].weight == pytest.approx(1.0)
  assert cfg.rewards["track_angular_velocity"].params == {
    "command_name": "twist",
    "std": 0.40,
  }
  assert cfg.rewards["terrain_progress"].weight == pytest.approx(0.50)
  assert cfg.rewards["action_rate_l2"].weight == pytest.approx(-0.01)
  assert cfg.rewards["smoothness_l2"].weight == pytest.approx(-0.0035)
  assert cfg.rewards["joint_power"].weight == pytest.approx(-6.0e-4)
  assert cfg.rewards["soft_landing"].weight == pytest.approx(-2.0e-3)
  assert cfg.rewards["joint_torques_l2"].weight == pytest.approx(-1.5e-4)
  assert cfg.rewards["joint_acc_l2"].weight == pytest.approx(-5.0e-7)

  apply_him_reward_profile(cfg, "legacy")
  assert configuration_snapshot(cfg) == legacy_snap

  base = HIMloco_Go2_env_cfg(play=False)
  values = {f.name: getattr(base, f.name) for f in fields(ManagerBasedRlEnvCfg)}
  lp_cfg = HIMLpAcrlGo2EnvCfg(**values, enable_aux_terrain_state=True)
  apply_him_reward_profile(lp_cfg, "natural_physics_v2")
  validate_blind_actor_config(lp_cfg)
  sensors_by_name = {s.name: s for s in (lp_cfg.scene.sensors or ())}
  assert tuple(sensors_by_name["him_base_height_scan"].pattern.size) == pytest.approx((0.625, 0.50))
  assert "knee_height_scan" in sensors_by_name
  assert not torch.cuda.is_initialized()


def test_planar_velocity_error_l2_values_and_natural_physics_v3_profile() -> None:
  from types import SimpleNamespace

  commands = torch.tensor(
    [
      [0.0, 0.0, 0.0],
      [1.5, 0.0, 0.0],
      [3.0, 4.0, 0.0],
    ],
    dtype=torch.float32,
  )
  lin_vel = torch.tensor(
    [
      [0.4, -0.3, 0.0],
      [0.5, 0.0, 0.0],
      [0.0, 0.0, 0.0],
    ],
    dtype=torch.float32,
  )
  fake_env = SimpleNamespace(
    command_manager=SimpleNamespace(get_command=lambda _: commands),
    scene={
      "robot": SimpleNamespace(
        data=SimpleNamespace(root_link_lin_vel_b=lin_vel)
      )
    },
  )
  errs = vel_rewards.planar_velocity_error_l2(fake_env, command_name="twist", max_error=2.5)
  torch.testing.assert_close(errs, torch.tensor([0.0, 1.0, 2.5], dtype=torch.float32))
  with pytest.raises(ValueError):
    vel_rewards.planar_velocity_error_l2(fake_env, command_name="twist", max_error=0.0)

  legacy_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile="legacy"))
  cfg = HIMloco_Go2_env_cfg(reward_profile="natural_physics_v3")
  snap_v3 = configuration_snapshot(cfg)
  apply_him_reward_profile(cfg, "natural_physics_v3")
  assert configuration_snapshot(cfg) == snap_v3

  for term in (
    "foot_gait",
    "excess_swing_time",
    "planar_stall_penalty",
    "planar_vel_error_l2norm",
    "knee_terrain_clearance",
    "foot_clearance",
  ):
    assert term not in cfg.rewards or cfg.rewards[term].weight == 0.0

  assert cfg.rewards["track_linear_velocity"].func is vel_rewards.track_planar_velocity_laplace
  assert cfg.rewards["track_linear_velocity"].weight == pytest.approx(2.0)
  assert cfg.rewards["track_linear_velocity"].params == {"command_name": "twist", "std": 0.50}
  assert cfg.rewards["planar_velocity_error_l2"].func is vel_rewards.planar_velocity_error_l2
  assert cfg.rewards["planar_velocity_error_l2"].weight == pytest.approx(-0.65)
  assert cfg.rewards["planar_velocity_error_l2"].params == {"command_name": "twist", "max_error": 2.5}
  assert cfg.rewards["terrain_progress"].weight == pytest.approx(0.50)
  assert cfg.rewards["track_angular_velocity"].func is vel_rewards.track_yaw_velocity_laplace
  assert cfg.rewards["track_angular_velocity"].weight == pytest.approx(0.80)
  assert cfg.rewards["track_angular_velocity"].params == {"command_name": "twist", "std": 0.40}
  assert cfg.rewards["yaw_vel_error_l1norm"].func is vel_rewards.yaw_vel_error_l1norm
  assert cfg.rewards["yaw_vel_error_l1norm"].weight == pytest.approx(-0.25)

  apply_him_reward_profile(cfg, "legacy")
  assert configuration_snapshot(cfg) == legacy_snap

  base = HIMloco_Go2_env_cfg(play=False)
  values = {f.name: getattr(base, f.name) for f in fields(ManagerBasedRlEnvCfg)}
  lp_cfg = HIMLpAcrlGo2EnvCfg(**values, enable_aux_terrain_state=True)
  apply_him_reward_profile(lp_cfg, "natural_physics_v3")
  validate_blind_actor_config(lp_cfg)
  sensors_by_name = {s.name: s for s in (lp_cfg.scene.sensors or ())}
  assert tuple(sensors_by_name["him_base_height_scan"].pattern.size) == pytest.approx((0.625, 0.50))
  assert "knee_height_scan" in sensors_by_name
  assert not torch.cuda.is_initialized()


def test_adaptive_gait_phase_continuity_idempotency_and_train_eval_parity() -> None:
  from types import SimpleNamespace
  from src.tasks.velocity.mdp import observations as vel_obs

  schedule = [
    [0.0, 0.0, 0.0],   # step 0 (stand)
    [0.45, 0.0, 0.0],  # step 1..5 slow
    [0.45, 0.0, 0.0],
    [0.80, 0.0, 0.0],  # step 3 speed transition
    [0.80, 0.0, 0.0],
    [1.50, 0.0, 0.0],  # step 5 fast transition
    [1.50, 0.0, 0.0],
    [0.0, 0.0, 0.0],   # step 7 stand
    [0.0, 0.0, 0.50],  # step 8 pure yaw
    [0.0, 0.0, 0.50],
  ]

  def make_mock_env():
    cmd = torch.tensor([schedule[0]], dtype=torch.float32)
    contacts = torch.tensor([[True, False, False, True]], dtype=torch.bool)
    sensor = SimpleNamespace(
      primary_names=["FR_foot_collision", "FL_foot_collision", "RR_foot_collision", "RL_foot_collision"],
      data=SimpleNamespace(found=contacts.int(), current_contact_time=None),
    )
    return SimpleNamespace(
      step_dt=0.02,
      episode_length_buf=torch.tensor([0], dtype=torch.long),
      command_manager=SimpleNamespace(get_command=lambda _: cmd),
      scene={"feet_ground_contact": sensor},
    ), cmd

  # Training flow: reward advances step (before cmd update), then actor & critic read obs (after cmd update).
  train_env, train_cmd = make_mock_env()
  train_phases = [vel_obs.adaptive_gait_phase(train_env).clone()]
  for step_idx in range(1, len(schedule)):
    train_env.episode_length_buf.fill_(step_idx)
    # reward runs before command resampling on ManagerBasedRlEnv
    _ = vel_rewards.feet_gait_adaptive_phase(train_env)
    # command resamples, then actor & critic read obs twice on the same step
    train_cmd.copy_(torch.tensor([schedule[step_idx]], dtype=torch.float32))
    actor_val = vel_obs.adaptive_gait_phase(train_env)
    critic_val = vel_obs.adaptive_gait_phase(train_env)
    torch.testing.assert_close(actor_val, critic_val)
    train_phases.append(actor_val.clone())

  # Eval flow: obs only (no reward call). Must be bit-for-bit identical!
  eval_env, eval_cmd = make_mock_env()
  eval_phases = [vel_obs.adaptive_gait_phase(eval_env).clone()]
  for step_idx in range(1, len(schedule)):
    eval_env.episode_length_buf.fill_(step_idx)
    eval_cmd.copy_(torch.tensor([schedule[step_idx]], dtype=torch.float32))
    eval_phases.append(vel_obs.adaptive_gait_phase(eval_env).clone())

  for t_val, e_val in zip(train_phases, eval_phases, strict=True):
    torch.testing.assert_close(t_val, e_val)

  # Standing commands output zero phase encoding; reset returns phase to 0 -> (sin(0), cos(0)) = (0, 1).
  torch.testing.assert_close(eval_phases[0], torch.zeros((1, 2)))
  torch.testing.assert_close(eval_phases[7], torch.zeros((1, 2)))
  eval_env.episode_length_buf.fill_(0)
  eval_cmd.copy_(torch.tensor([[0.45, 0.0, 0.0]], dtype=torch.float32))
  reset_val = vel_obs.adaptive_gait_phase(eval_env)
  torch.testing.assert_close(reset_val, torch.tensor([[0.0, 1.0]]))

  # Check phase continuity across speed jump (1.50 -> next step phase diff matches single dt increment, no jump).
  prev_angle = torch.atan2(eval_phases[4][0, 0], eval_phases[4][0, 1]) % (2.0 * torch.pi)
  curr_angle = torch.atan2(eval_phases[5][0, 0], eval_phases[5][0, 1]) % (2.0 * torch.pi)
  expected_dphi = (1.80 + 0.80 * 0.80) * 0.02 * (2.0 * torch.pi)
  diff_angle = (curr_angle - prev_angle) % (2.0 * torch.pi)
  assert float(diff_angle) == pytest.approx(expected_dphi, abs=1e-5)

  # Conflicting adaptive phase params on the same env must fail fast.
  with pytest.raises(ValueError, match="Conflicting adaptive_gait_phase"):
    vel_obs.adaptive_gait_phase(eval_env, freq_base=2.20)
  assert not torch.cuda.is_initialized()


def test_feet_gait_adaptive_phase_prefers_diagonal_trot_over_pronk_bound_pace() -> None:
  from types import SimpleNamespace
  from src.tasks.velocity.mdp import observations as vel_obs

  n_steps = 50
  cmd = torch.tensor([[0.80, 0.0, 0.0]], dtype=torch.float32)
  found = torch.zeros((1, 4), dtype=torch.int32)
  sensor = SimpleNamespace(
    primary_names=["FR_foot_collision", "FL_foot_collision", "RR_foot_collision", "RL_foot_collision"],
    data=SimpleNamespace(found=found, current_contact_time=None),
  )

  def avg_score(pattern_fn) -> float:
    env = SimpleNamespace(
      step_dt=0.02,
      episode_length_buf=torch.tensor([0], dtype=torch.long),
      command_manager=SimpleNamespace(get_command=lambda _: cmd),
      scene={"feet_ground_contact": sensor},
    )
    vel_obs.adaptive_gait_phase(env)
    scores = []
    for k in range(1, n_steps + 1):
      env.episode_length_buf.fill_(k)
      phase = env._adaptive_gait_phase_state["phase"][0].item()
      step_dt_next_phase = (phase + 2.44 * 0.02) % 1.0
      found.copy_(torch.tensor([pattern_fn(step_dt_next_phase, k)], dtype=torch.int32))
      scores.append(float(vel_rewards.feet_gait_adaptive_phase(env).item()))
      vel_obs.adaptive_gait_phase(env)
    return sum(scores) / len(scores)

  trot_score = avg_score(lambda ph, _k: [ph < 0.528, ((ph + 0.5) % 1.0) < 0.528, ((ph + 0.5) % 1.0) < 0.528, ph < 0.528])
  pronk_score = avg_score(lambda ph, _k: [ph < 0.5, ph < 0.5, ph < 0.5, ph < 0.5])
  bound_score = avg_score(lambda ph, _k: [ph < 0.5, ph < 0.5, ph >= 0.5, ph >= 0.5])
  pace_score = avg_score(lambda ph, _k: [ph < 0.5, ph >= 0.5, ph < 0.5, ph >= 0.5])

  assert trot_score > 0.80
  assert abs(pronk_score) < 0.10
  assert abs(bound_score) < 0.05
  assert abs(pace_score) < 0.05

  # Zero command gives 0.0 score
  zero_cmd = torch.zeros((1, 3), dtype=torch.float32)
  found.fill_(1)
  zero_env = SimpleNamespace(
    step_dt=0.02,
    episode_length_buf=torch.tensor([1], dtype=torch.long),
    command_manager=SimpleNamespace(get_command=lambda _: zero_cmd),
    scene={"feet_ground_contact": sensor},
  )
  assert float(vel_rewards.feet_gait_adaptive_phase(zero_env).item()) == 0.0
  assert not torch.cuda.is_initialized()


def test_adaptive_phase_v1_roundtrip_yaml_mirror_and_cpu_env_finite(tmp_path: Path) -> None:
  from dataclasses import asdict
  from mjlab.utils.os import dump_yaml
  from src.tasks.velocity.mdp import observations as vel_obs
  from src.tasks.velocity.rl.go2_reflection import go2_reflection_from_env

  legacy_cfg = HIMloco_Go2_env_cfg(reward_profile="legacy")
  legacy_snap = configuration_snapshot(legacy_cfg)

  cfg = HIMloco_Go2_env_cfg(reward_profile="adaptive_phase_v1")
  obs_ref = cfg.observations
  snap_ap = configuration_snapshot(cfg)
  apply_him_reward_profile(cfg, "adaptive_phase_v1")
  assert cfg.observations is obs_ref
  assert configuration_snapshot(cfg) == snap_ap

  assert cfg.observations["actor"].terms["phase"].func is vel_obs.adaptive_gait_phase
  assert cfg.observations["critic"].terms["phase"].func is vel_obs.adaptive_gait_phase
  assert cfg.rewards["foot_gait"].func is vel_rewards.feet_gait_adaptive_phase
  assert cfg.rewards["foot_clearance"].func is vel_rewards.feet_min_terrain_clearance
  assert cfg.rewards["heading_drift_penalty"].func is vel_rewards.heading_drift_penalty
  assert cfg.rewards["stand_still"].func is vel_rewards.stand_still_on_zero_command

  # Check LP-ACRL + blind actor validation
  base = HIMloco_Go2_env_cfg(play=False)
  values = {f.name: getattr(base, f.name) for f in fields(ManagerBasedRlEnvCfg)}
  lp_cfg = HIMLpAcrlGo2EnvCfg(**values, enable_aux_terrain_state=True)
  apply_him_reward_profile(lp_cfg, "adaptive_phase_v1")
  validate_blind_actor_config(lp_cfg)
  sensors_by_name = {s.name: s for s in (lp_cfg.scene.sensors or ())}
  assert tuple(sensors_by_name["him_base_height_scan"].pattern.size) == pytest.approx((0.625, 0.50))
  assert "knee_height_scan" in sensors_by_name
  assert "aux_state" in lp_cfg.observations

  # YAML dump (matching train.py's asdict(cfg.env)) + read_snapshot roundtrip into flat/video eval configs
  yaml_path = tmp_path / "env.yaml"
  dump_yaml(yaml_path, asdict(cfg))
  clip = build_multispeed_flat_clip_spec()
  eval_cfg = build_clip_env_cfg(clip, history_length=24, saved_env_path=yaml_path)
  assert eval_cfg.observations["actor"].terms["phase"].func is vel_obs.adaptive_gait_phase
  assert eval_cfg.observations["actor"].terms["phase"].params == cfg.observations["actor"].terms["phase"].params

  legacy_yaml = tmp_path / "legacy_env.yaml"
  dump_yaml(legacy_yaml, asdict(legacy_cfg))
  legacy_eval_cfg = build_clip_env_cfg(clip, history_length=24, saved_env_path=legacy_yaml)
  assert legacy_eval_cfg.observations["actor"].terms["phase"].func is not vel_obs.adaptive_gait_phase

  # Round-trip back to legacy restores phase_for_commanded_motion and observation identity
  apply_him_reward_profile(cfg, "legacy")
  assert cfg.observations is obs_ref
  assert cfg.observations["actor"].terms["phase"].func is vel_obs.phase_for_commanded_motion
  assert cfg.observations["actor"].terms["phase"].params == {"period": 0.6, "command_name": "twist"}
  assert configuration_snapshot(cfg) == legacy_snap

  # End-to-end CPU env reset, step finiteness (with enable_aux_terrain_state=True), and phase-negated reflection check
  lp_cfg.scene.num_envs = 2
  lp_cfg.scene.terrain.terrain_type = "plane"
  lp_cfg.scene.terrain.terrain_generator = None
  lp_cfg.commands["twist"] = HIMloco_Go2_env_cfg(play=False).commands["twist"]
  lp_cfg.curriculum.clear()
  lp_cfg.metrics.clear()
  lp_cfg.terminations.pop("task_patch_bounds", None)
  lp_cfg.terminations.pop("terrain_bounds", None)
  lp_cfg.events.pop("randomize_terrain", None)

  env = ManagerBasedRlEnv(cfg=lp_cfg, device="cpu")
  try:
    reflection = go2_reflection_from_env(
      env, lp_cfg.observations["actor"].history_length, "cpu", negate_phase=True
    )
    assert reflection.negate_phase is True
    obs, _ = env.reset(seed=42)
    assert torch.isfinite(obs["actor"]).all()
    assert torch.isfinite(obs["critic"]).all()
    assert torch.isfinite(obs["aux_state"]).all()
    zeros = torch.zeros((2, 12), dtype=torch.float32)
    for _ in range(5):
      obs, rewards_t, terms, truncs, _ = env.step(zeros)
      assert torch.isfinite(rewards_t).all()
      assert torch.isfinite(obs["actor"]).all()
      assert torch.isfinite(obs["aux_state"]).all()
      assert terms.shape == (2,)
      assert truncs.shape == (2,)
  finally:
    env.close()
  assert not torch.cuda.is_initialized()
