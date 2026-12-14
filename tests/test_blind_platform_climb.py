"""CPU verification suite for Stage 3A Skill #1 blind platform climb & Stage I takeover."""

from __future__ import annotations

from src.mujoco_warp_runtime import configure_runtime

configure_runtime()

from copy import deepcopy
from dataclasses import asdict
import math
from pathlib import Path
import tempfile
from unittest import mock

import mjlab
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
import numpy as np
import pytest
import torch
import tyro

from scripts import node224_ctl as ctl
from scripts.eval_skill1_takeover import verify_compiled_platform_raycasts
from scripts.train import TrainConfig
import src.tasks
from src.experiment_control.blind_training import validate_blind_actor_config
from src.tasks.blind_parkour.env_cfgs import unitree_go2_blind_platform_climb_env_cfg
from src.tasks.blind_parkour.mdp import (
  PlatformClimbCommand,
  climb_completed_timeout,
  illegal_climb_base_contact,
  illegal_climb_post_mount_contact,
  out_of_climb_corridor,
  platform_climb_terrain_levels,
  platform_privileged_state,
)
from src.tasks.blind_parkour.takeover import (
  MODE_BLENDING,
  MODE_CLIMB,
  MODE_SKILL0_ACTIVE,
  ProprioceptiveTakeoverController,
  Stage1AcceptanceConfig,
  TakeoverControllerConfig,
  evaluate_stage1_takeover_trace,
  summarize_stage1_trials,
)
from src.tasks.blind_parkour.terrains import platform_height_for_difficulty
from src.tasks.velocity.rl.runner import VelocityOnPolicyRunner


REPO_ROOT = Path(__file__).resolve().parents[1]


def _resolve_7_0_ckpt() -> Path:
  for candidate in (
    REPO_ROOT / "sim2sim" / "staging" / "7.0_model_3000" / "model_3000.pt",
    REPO_ROOT
    / "logs"
    / "rsl_rl"
    / "go2_him"
    / "2026-12-02_22-39-12_him_blind_7_0_v7_0_main_env4096_seed42"
    / "model_3000.pt",
  ):
    if candidate.is_file():
      return candidate
  return REPO_ROOT / "sim2sim" / "staging" / "7.0_model_3000" / "model_3000.pt"


STAGING_7_0_CKPT = _resolve_7_0_ckpt()


def test_platform_height_curriculum_curve() -> None:
  assert platform_height_for_difficulty(0.0) == pytest.approx(0.08)
  assert platform_height_for_difficulty(0.70) == pytest.approx(0.25)
  assert platform_height_for_difficulty(1.0) == pytest.approx(0.30)

  # Expanded Skill #1 v5 curve: 0.15 -> 0.40 m with target band starting at 0.60 / 0.28 m.
  assert platform_height_for_difficulty(
    0.0, min_height_m=0.15, max_height_m=0.40, target_band_start=0.60, target_band_low_m=0.28
  ) == pytest.approx(0.15)
  assert platform_height_for_difficulty(
    0.60, min_height_m=0.15, max_height_m=0.40, target_band_start=0.60, target_band_low_m=0.28
  ) == pytest.approx(0.28)
  assert platform_height_for_difficulty(
    1.0, min_height_m=0.15, max_height_m=0.40, target_band_start=0.60, target_band_low_m=0.28
  ) == pytest.approx(0.40)

  samples = [platform_height_for_difficulty(d) for d in np.linspace(0.0, 1.0, 21)]
  assert all(b >= a for a, b in zip(samples, samples[1:]))

  with pytest.raises(ValueError, match="max_height_m"):
    platform_height_for_difficulty(0.5, min_height_m=0.30, max_height_m=0.20)


def test_blind_platform_climb_registration_and_strict_blindness() -> None:
  src.tasks.register_tasks()
  env_cfg = load_env_cfg("Unitree-Go2-Blind-Platform-Climb")
  play_cfg = load_env_cfg("Unitree-Go2-Blind-Platform-Climb", play=True)
  rl_cfg = load_rl_cfg("Unitree-Go2-Blind-Platform-Climb")

  assert not hasattr(env_cfg, "lp_acrl")
  assert not hasattr(play_cfg, "lp_acrl")
  assert env_cfg.commands["twist"].deterministic_trigger is False
  assert play_cfg.commands["twist"].deterministic_trigger is True
  assert {"hip_ground_touch", "head_lidar_touch", "base_torso_touch"}.issubset(
    {s.name for s in (env_cfg.scene.sensors or ())}
  )
  assert env_cfg.observations["actor"].history_length == 24
  assert "platform_privileged_state" in env_cfg.observations["critic"].terms
  assert "platform_privileged_state" not in env_cfg.observations["actor"].terms
  assert "aux_state" in env_cfg.observations
  assert rl_cfg.algorithm.aux_obs_group == "aux_state"
  assert tuple(rl_cfg.algorithm.target_encoder.hidden_dims) == (128, 64)
  assert rl_cfg.algorithm.target_encoder.aux_state_dim == 0
  assert rl_cfg.algorithm.source_encoder.aux_state_dim == 16

  validated = validate_blind_actor_config(env_cfg)
  assert len(validated) == 7

  leaky = deepcopy(env_cfg)
  leaky.observations["actor"].terms["leak"] = ObservationTermCfg(
    func=platform_privileged_state,
    params={"command_name": "twist"},
  )
  with pytest.raises(RuntimeError, match="unapproved sensor/function"):
    validate_blind_actor_config(leaky)


def test_compiled_env_raycasts_warm_start_and_mdp_semantics() -> None:
  src.tasks.register_tasks()
  cfg = unitree_go2_blind_platform_climb_env_cfg(
    play=False,
    eval_heights_m=(0.25, 0.30),
    seed=42,
  )
  cfg.scene.num_envs = 4
  cfg.curriculum = {
    "terrain_levels": load_env_cfg("Unitree-Go2-Blind-Platform-Climb").curriculum[
      "terrain_levels"
    ]
  }
  rl_cfg = load_rl_cfg("Unitree-Go2-Blind-Platform-Climb")
  rl_cfg.logger = "tensorboard"

  env = ManagerBasedRlEnv(cfg, device="cpu")
  try:
    ray_checks = verify_compiled_platform_raycasts(env, [0.25, 0.30])
    assert [round(c["ray_deck_height_m"], 4) for c in ray_checks] == [0.25, 0.30]

    vec_env = RslRlVecEnvWrapper(env, clip_actions=rl_cfg.clip_actions)
    obs, _ = vec_env.reset()
    assert tuple(obs["actor"].shape) == (4, 24, 47)
    assert tuple(obs["critic"].shape) == (4, 273)
    assert tuple(obs["aux_state"].shape) == (4, 16)
    assert tuple(obs["target_encoder"].shape) == (4, 45)
    assert tuple(obs["velocity"].shape) == (4, 3)
    for group_tensor in obs.values():
      assert torch.isfinite(group_tensor).all()

    # Zero initial upper-body ground contacts on compiled spawn.
    base_sensor = env.scene["base_ground_touch"].data
    thigh_sensor = env.scene["thigh_ground_touch"].data
    assert not bool((base_sensor.found > 0).any())
    assert not bool((thigh_sensor.found > 0).any())

    # Warm-start from real 7.0@3001 checkpoint without explicit map_location and load_critic=False.
    assert STAGING_7_0_CKPT.is_file(), f"Missing staging checkpoint: {STAGING_7_0_CKPT}"
    ckpt_pkg = torch.load(STAGING_7_0_CKPT, map_location="cpu", weights_only=False)
    with tempfile.TemporaryDirectory() as tmp:
      runner = VelocityOnPolicyRunner(vec_env, asdict(rl_cfg), log_dir=tmp, device="cpu")
      assert runner.alg.critic.mlp[0].weight.shape == (512, 273)
      assert ckpt_pkg["critic_state_dict"]["mlp.0.weight"].shape == (512, 269)

      runner.load_warm_start(str(STAGING_7_0_CKPT), load_critic=False)
      assert runner.current_learning_iteration == 0
      assert runner.alg._kl_grace_remaining == 16
      assert torch.equal(
        runner.alg.actor.source_encoder.mlp[0].weight.cpu(),
        ckpt_pkg["actor_state_dict"]["source_encoder.mlp.0.weight"].cpu(),
      )
      assert torch.equal(
        runner.alg.target_encoder.mlp[0].weight.cpu(),
        ckpt_pkg["target_encoder_state_dict"]["mlp.0.weight"].cpu(),
      )
      assert torch.equal(runner.alg.prototypes.cpu(), ckpt_pkg["prototypes"].cpu())

      obs_after = vec_env.get_observations()
      with torch.inference_mode():
        actions = runner.alg.get_policy()(obs_after)
      assert tuple(actions.shape) == (4, 12)
      assert torch.isfinite(actions).all()

    next_obs, rewards, dones, extras = vec_env.step(actions)
    assert torch.isfinite(next_obs["actor"]).all()
    assert torch.isfinite(rewards).all()
    assert dones.shape == (4,)

    # Verify slice-safe curriculum call and timeout-vs-corridor boundary while mounted.
    curr_metrics = platform_climb_terrain_levels(env, slice(None))
    assert "mean_platform_height_m" in curr_metrics
    assert torch.isfinite(curr_metrics["mean_platform_height_m"])

    cmd = env.command_manager.get_term("twist")
    assert isinstance(cmd, PlatformClimbCommand)
    cmd.ever_mounted[:] = True
    cmd.completed[:] = True
    cmd.on_deck_timer_s[:] = 2.0
    assert bool(climb_completed_timeout(env).all())
    # Mounted runout reaching near end of deck must truncate via timeout, not fail corridor check.
    robot = env.scene["robot"]
    pos_save = robot.data.root_link_pose_w.clone()
    pos_save[:, 0] = cmd.deck_end_x_w - 0.10
    pos_save[:, 1] = env.scene.terrain.env_origins[:, 1]
    robot.write_root_link_pose_to_sim(pos_save)
    assert not bool(out_of_climb_corridor(env).any())
    assert bool(climb_completed_timeout(env).all())
  finally:
    env.close()


def _make_synthetic_trace(
  *,
  t_steps: int = 240,
  step_dt: float = 0.02,
  step_x: float = 2.4,
  platform_h: float = 0.30,
  mount_step: int = 50,
  blend_start: int = 55,
  blend_end: int = 64,
  tilt_during_handover_deg: float = 6.0,
  tilt_during_steady_deg: float = 5.0,
  upper_contact_val: float = 0.0,
  vx_val: float = 0.65,
  cmd_vx_val: float = 0.65,
  y_val: float = 0.0,
) -> dict[str, object]:
  mode = np.zeros(t_steps, dtype=np.int64)
  mode[blend_start:blend_end] = MODE_BLENDING
  mode[blend_end:] = MODE_SKILL0_ACTIVE

  steps = np.arange(t_steps)
  root_x = np.where(
    steps >= mount_step,
    (step_x + 0.35) + (steps - mount_step) * 0.013,
    1.6 + steps * 0.014,
  )
  root_z = np.where(steps >= mount_step, platform_h + 0.30, 0.30)
  upright = np.full(t_steps, math.cos(math.radians(tilt_during_steady_deg)))
  upright[blend_start : blend_end + 1] = math.cos(math.radians(tilt_during_handover_deg))
  return {
    "root_x_m": root_x,
    "root_y_m": np.full(t_steps, y_val),
    "root_z_m": root_z,
    "upright_z": upright,
    "vx_mps": np.full(t_steps, vx_val),
    "cmd_vx_mps": np.full(t_steps, cmd_vx_val),
    "upper_contact_n": np.full(t_steps, upper_contact_val),
    "mode": mode,
    "step_x_m": step_x,
    "platform_height_m": platform_h,
    "origin_y_m": 0.0,
    "deck_half_y_m": 1.3,
    "step_dt": step_dt,
  }


def test_takeover_controller_pure_proprioceptive_transitions() -> None:
  cfg = TakeoverControllerConfig(
    step_dt=0.02,
    handover_window_s=0.20,
    min_climb_time_s=0.20,
    confirm_steps=3,
  )
  ctrl = ProprioceptiveTakeoverController(2, device="cpu", cfg=cfg)
  a1 = torch.ones(2, 12) * 1.0
  a0 = torch.ones(2, 12) * -1.0

  # Phase 1: flat pre-climb walk (untriggered + no climb cue -> must stay in MODE_CLIMB).
  grav_flat = torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]])
  gyro_calm = torch.zeros(2, 3)
  aux_flat = torch.zeros(2, 16)
  aux_flat[:, 0:4] = 1.0
  untrig = torch.zeros(2, dtype=torch.bool)
  for _ in range(15):
    act = ctrl.step(
      projected_gravity_b=grav_flat,
      base_ang_vel_b=gyro_calm,
      pred_aux_state=aux_flat,
      a_skill1=a1,
      a_skill0=a0,
      climb_triggered=untrig,
    )
    assert torch.all(ctrl.mode == MODE_CLIMB)
    assert torch.allclose(act, a1)

  # Step cue while untriggered must NOT arm handover when climb_triggered is provided.
  aux_step = aux_flat.clone()
  aux_step[0, 15] = 0.65
  ctrl.step(
    projected_gravity_b=grav_flat,
    base_ang_vel_b=gyro_calm,
    pred_aux_state=aux_step,
    a_skill1=a1,
    a_skill0=a0,
    climb_triggered=untrig,
  )
  assert not bool(ctrl.climb_event_seen.any())

  # Phase 2: encounter step cue while triggered on env 0 only.
  ctrl.step(
    projected_gravity_b=grav_flat,
    base_ang_vel_b=gyro_calm,
    pred_aux_state=aux_step,
    a_skill1=a1,
    a_skill0=a0,
    climb_triggered=torch.tensor([True, True]),
  )
  assert bool(ctrl.climb_event_seen[0]) and not bool(ctrl.climb_event_seen[1])

  # Phase 3: 3 settled flat steps trigger MODE_BLENDING on env 0, then 10 steps reach MODE_SKILL0_ACTIVE.
  modes_env0: list[int] = []
  for _ in range(14):
    act = ctrl.step(
      projected_gravity_b=grav_flat,
      base_ang_vel_b=gyro_calm,
      pred_aux_state=aux_flat,
      a_skill1=a1,
      a_skill0=a0,
    )
    modes_env0.append(int(ctrl.mode[0].item()))
    assert int(ctrl.mode[1].item()) == MODE_CLIMB

  assert MODE_BLENDING in modes_env0
  assert modes_env0[-1] == MODE_SKILL0_ACTIVE
  assert torch.allclose(act[0], a0[0])
  assert torch.allclose(act[1], a1[1])
  dur_steps = int((ctrl.handover_complete_step[0] - ctrl.handover_start_step[0]).item())
  assert dur_steps * cfg.step_dt <= cfg.handover_window_s + 1e-6


def test_stage1_acceptance_evaluator_pass_and_failure_cases() -> None:
  accept_cfg = Stage1AcceptanceConfig()
  v_pass = evaluate_stage1_takeover_trace(_make_synthetic_trace(), accept_cfg)
  assert v_pass["passed"] is True
  assert v_pass["failures"] == []
  assert v_pass["handover_duration_s"] <= 0.20 + 1e-6
  assert v_pass["steady_duration_s"] >= 3.0

  summary = summarize_stage1_trials([v_pass], accept_cfg)
  assert summary["passes_gate"] is True
  assert summary["success_rate"] == pytest.approx(1.0)

  v_slow = evaluate_stage1_takeover_trace(
    _make_synthetic_trace(blend_start=55, blend_end=70), accept_cfg
  )
  assert "handover_window_exceeded" in v_slow["failures"]

  v_tilt = evaluate_stage1_takeover_trace(
    _make_synthetic_trace(tilt_during_handover_deg=26.0), accept_cfg
  )
  assert "handover_tilt_exceeded" in v_tilt["failures"]

  v_contact = evaluate_stage1_takeover_trace(
    _make_synthetic_trace(upper_contact_val=5.0), accept_cfg
  )
  assert "upper_contact" in v_contact["failures"]

  v_vx = evaluate_stage1_takeover_trace(
    _make_synthetic_trace(vx_val=0.30, cmd_vx_val=0.70), accept_cfg
  )
  assert "steady_vx_mae_exceeded" in v_vx["failures"]

  v_unmounted = evaluate_stage1_takeover_trace(
    _make_synthetic_trace(mount_step=1000), accept_cfg
  )
  assert "never_mounted" in v_unmounted["failures"]

  v_premature = evaluate_stage1_takeover_trace(
    _make_synthetic_trace(mount_step=70, blend_start=55, blend_end=64), accept_cfg
  )
  assert "premature_handover" in v_premature["failures"]

  # Thigh support + moderate torso/head contact BEFORE handover passes; strict hip > 2 N fails.
  t_len = 240
  pre_climb_upper = np.zeros(t_len)
  pre_climb_upper[25:50] = 35.0
  head_ok = np.zeros(t_len)
  head_ok[30:40] = 25.0
  torso_ok = np.zeros(t_len)
  torso_ok[35:45] = 50.0
  thigh_prop = np.zeros(t_len)
  thigh_prop[30:48] = 45.0
  hip_zero = np.zeros(t_len)
  tr_ok = {
    **_make_synthetic_trace(t_steps=t_len, upper_contact_val=0.0),
    "upper_contact_n": pre_climb_upper,
    "hip_contact_n": hip_zero,
    "head_lidar_contact_n": head_ok,
    "base_torso_contact_n": torso_ok,
    "thigh_contact_n": thigh_prop,
    "triggered": np.arange(t_len) >= 20,
  }
  v_prop = evaluate_stage1_takeover_trace(tr_ok, accept_cfg)
  assert v_prop["passed"] is True
  assert v_prop["climb_duration_s"] == pytest.approx((50 - 20) * 0.02)

  v_hip = evaluate_stage1_takeover_trace({**tr_ok, "hip_contact_n": np.where(np.arange(t_len) == 35, 3.0, 0.0)}, accept_cfg)
  assert "hip_contact" in v_hip["failures"]

  v_head = evaluate_stage1_takeover_trace({**tr_ok, "head_lidar_contact_n": np.where(np.arange(t_len) == 35, 45.0, 0.0)}, accept_cfg)
  assert "head_lidar_heavy_contact" in v_head["failures"]

  v_torso = evaluate_stage1_takeover_trace({**tr_ok, "base_torso_contact_n": np.where(np.arange(t_len) == 35, 85.0, 0.0)}, accept_cfg)
  assert "base_torso_heavy_contact" in v_torso["failures"]

  sum_ext = summarize_stage1_trials([v_prop], accept_cfg)
  assert "contact_force_summary" in sum_ext
  assert sum_ext["contact_force_summary"]["peak_hip_contact_n"]["max"] == pytest.approx(0.0)
  assert sum_ext["contact_force_summary"]["peak_thigh_contact_n"]["max"] == pytest.approx(45.0)
  assert sum_ext["climb_duration_s_mean"] == pytest.approx((50 - 20) * 0.02)


def test_warm_start_load_critic_cli_and_node224_ctl() -> None:
  src.tasks.register_tasks()
  default_cfg = TrainConfig.from_task("Unitree-Go2-Blind-Platform-Climb")
  assert default_cfg.warm_start_load_critic is True

  parsed = tyro.cli(
    TrainConfig,
    args=["--warm-start-load-critic", "False"],
    default=default_cfg,
    config=mjlab.TYRO_FLAGS,
  )
  assert parsed.warm_start_load_critic is False

  with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    ws_ckpt = root / "model_3000.pt"
    ws_ckpt.write_bytes(b"warm-start-bytes")
    state = root / "state"
    (state / "logs").mkdir(parents=True)
    mgr = ctl.Node224StateManager(
      repo_root=REPO_ROOT, state_dir=state, python_bin=Path("/usr/bin/python3")
    )
    gpu_idle = {
      "gpus": [{"name": "RTX 5060 Ti", "memory_used_mib": 150, "memory_total_mib": 16311, "utilization_pct": 0}],
      "compute_apps": [],
    }
    mem_ok = {"mem_total_mib": 15360, "mem_available_mib": 11000, "swap_total_mib": 35840, "swap_used_mib": 0}
    with mock.patch.object(ctl, "inspect_gpu", return_value=gpu_idle), \
         mock.patch.object(ctl, "inspect_host_memory", return_value=mem_ok), \
         mock.patch.object(mgr, "_spawn_detached", return_value=66666) as sp:
      res = mgr.start(
        job_id="skill1_test",
        version="7.1",
        reward_profile="paper_stable_rest_laplace_v38",
        total_iterations=3001,
        warm_start_checkpoint=str(ws_ckpt),
        warm_start_load_critic=False,
      )
    spawn_cmd = sp.call_args[0][0]
    idx_lc = spawn_cmd.index("--warm-start-load-critic")
    assert spawn_cmd[idx_lc + 1] == "False"
    assert "--warm-start-load-critic" not in res["job"]["base_flags"]


def test_climb_forward_velocity_symmetric_and_approach_reset() -> None:
  from mjlab.utils.lab_api.math import quat_from_euler_xyz
  from src.tasks.blind_parkour.mdp import (
    climb_forward_velocity,
    reset_platform_approach_pose,
    wall_yaw_alignment,
  )
  import src.tasks.velocity.mdp as vel_mdp

  src.tasks.register_tasks()
  train_cfg = unitree_go2_blind_platform_climb_env_cfg(play=False, eval_heights_m=None, num_rows=6, num_cols=2)
  assert train_cfg.commands["twist"].target_vx_range == (0.45, 0.75)
  assert train_cfg.commands["twist"].trigger_lead_range_m == (0.25, 0.85)
  assert train_cfg.scene.terrain.max_init_terrain_level == 2
  assert train_cfg.rewards["track_angular_velocity"].weight == pytest.approx(1.2)
  assert train_cfg.rewards["climb_forward_velocity"].weight == pytest.approx(2.4)
  assert train_cfg.rewards["climb_forward_velocity"].params["std"] == pytest.approx(0.25)
  assert train_cfg.rewards["front_leg_lift_at_wall"].weight == pytest.approx(2.2)
  assert train_cfg.rewards["lateral_corridor_centering"].weight == pytest.approx(-2.0)
  assert train_cfg.rewards["wall_yaw_alignment"].weight == pytest.approx(-1.5)
  assert train_cfg.rewards["climb_shell_contact_penalty"].weight == pytest.approx(-1.0)
  assert train_cfg.terminations["hip_ground_contact"].func is vel_mdp.illegal_contact
  assert train_cfg.terminations["thigh_ground_contact"].func is illegal_climb_post_mount_contact
  assert train_cfg.terminations["base_ground_contact"].func is illegal_climb_base_contact
  assert train_cfg.curriculum["terrain_levels"].params["replay_prob"] == pytest.approx(0.20)
  assert train_cfg.curriculum["terrain_levels"].params["top_stay_prob"] == pytest.approx(0.65)
  assert train_cfg.events["reset_base"].func is reset_platform_approach_pose

  train_cfg.scene.num_envs = 16
  env = ManagerBasedRlEnv(train_cfg, device="cpu")
  try:
    obs, _ = env.reset()
    assert torch.isfinite(obs["actor"]).all()
    cmd = env.command_manager.get_term("twist")
    assert isinstance(cmd, PlatformClimbCommand)
    robot = env.scene["robot"]
    terrain = env.scene.terrain
    assert terrain is not None and terrain.env_origins is not None

    pos = robot.data.root_link_pos_w
    vel = robot.data.root_link_lin_vel_w
    ox = terrain.env_origins[:, 0]
    oy = terrain.env_origins[:, 1]
    assert bool((pos[:, 0] >= ox - 0.31).all())
    assert bool((pos[:, 0] <= cmd.step_x_w - 0.44).all())
    assert bool((torch.abs(pos[:, 1] - oy) <= 0.26).all())
    assert bool((vel[:, 0] >= -1e-4).all())
    assert bool((vel[:, 0] <= 0.66).all())
    assert bool((cmd.trigger_lead_m >= 0.25).all())
    assert bool((cmd.trigger_lead_m <= 0.85).all())
    assert bool((cmd.command[:, 1] == 0.0).all())
    assert not bool(cmd.triggered.any())
    env.sim.forward()
    for sname in ("base_ground_touch", "hip_ground_touch", "head_lidar_touch", "base_torso_touch"):
      assert not bool((env.scene[sname].data.found > 0).any())

    # Verify commanded binary trigger lifecycle (0.0 -> 1.0 in lead window -> 0.0 after mount release).
    save_pose = robot.data.root_link_pose_w.clone()
    save_mounted = cmd.ever_mounted.clone()
    save_trig = cmd.triggered.clone()
    save_timer = cmd.on_deck_timer_s.clone()
    cmd.triggered[:] = False
    cmd.ever_mounted[:] = False
    cmd.on_deck_timer_s[:] = 0.0
    far_pose = save_pose.clone()
    far_pose[:, 0] = cmd.step_x_w - 1.20
    robot.write_root_link_pose_to_sim(far_pose)
    env.sim.forward()
    cmd._dt_step = 0.02
    cmd._just_reset[:] = False
    cmd._update_command(None)
    assert bool((cmd.command[:, 1] == 0.0).all())

    trig_pose = save_pose.clone()
    trig_pose[:, 0] = cmd.step_x_w - 0.20
    robot.write_root_link_pose_to_sim(trig_pose)
    env.sim.forward()
    cmd._update_command(None)
    assert bool(cmd.triggered.all())
    assert bool((cmd.command[:, 1] == 1.0).all())

    # Release once ever_mounted and past post_mount_release_x_m.
    cmd.ever_mounted[:] = True
    rel_pose = save_pose.clone()
    rel_pose[:, 0] = cmd.step_x_w + cmd.cfg.post_mount_release_x_m + 0.05
    robot.write_root_link_pose_to_sim(rel_pose)
    env.sim.forward()
    cmd._update_command(None)
    assert bool((cmd.command[:, 1] == 0.0).all())

    cmd.ever_mounted[:] = save_mounted
    cmd.triggered[:] = save_trig
    cmd.on_deck_timer_s[:] = save_timer
    robot.write_root_link_pose_to_sim(save_pose)
    env.sim.forward()

    # Verify wall_yaw_alignment penalizes unmounted wall yaw and zeros after mounting.
    yaw_pose = save_pose.clone()
    yaw_pose[:, 0] = cmd.step_x_w - 0.35
    yaw_pose[:, 3:7] = quat_from_euler_xyz(
      torch.zeros(16), torch.zeros(16), torch.full((16,), 0.4)
    )
    cmd.ever_mounted[:] = False
    robot.write_root_link_pose_to_sim(yaw_pose)
    env.sim.forward()
    assert bool((wall_yaw_alignment(env, command_name="twist") > 0.1).all())
    cmd.ever_mounted[:] = True
    assert bool((wall_yaw_alignment(env, command_name="twist") == 0.0).all())
    cmd.ever_mounted[:] = save_mounted
    robot.write_root_link_pose_to_sim(save_pose)
    env.sim.forward()

    # Verify hip strict guard (> 2N), thigh support allowance during climb, and light-moderate shell contact rules.
    base_sensor = env.scene["base_ground_touch"]
    torso_sensor = env.scene["base_torso_touch"]
    head_sensor = env.scene["head_lidar_touch"]
    hip_sensor = env.scene["hip_ground_touch"]
    thigh_sensor = env.scene["thigh_ground_touch"]
    assert base_sensor.data.force is not None and torso_sensor.data.force is not None
    assert head_sensor.data.force is not None and hip_sensor.data.force is not None
    assert thigh_sensor.data.force is not None

    wall_pose = save_pose.clone()
    wall_pose[:, 0] = cmd.step_x_w - 0.35
    wall_pose[:, 2] = cmd.approach_z_w + 0.30
    cmd.ever_mounted[:] = False
    robot.write_root_link_pose_to_sim(wall_pose)
    env.sim.forward()

    # Zero all synthetic forces helper state -> zero terminations.
    def _set_sensor_force(sensor: object, val_x: float) -> None:
      sdata = sensor.data
      if sdata.force is not None:
        sdata.force[:] = 0.0
        if val_x != 0.0:
          sdata.force[:, 0, 0] = float(val_x)
      if sdata.force_history is not None:
        sdata.force_history[:] = 0.0
        if val_x != 0.0:
          sdata.force_history[:, 0, 0, 0] = float(val_x)

    for s in (base_sensor, torso_sensor, head_sensor, hip_sensor, thigh_sensor):
      _set_sensor_force(s, 0.0)

    # Light-moderate torso (50 N <= 80) + head (20 N <= 40) + thigh propping (40 N) allowed in wall zone.
    _set_sensor_force(torso_sensor, 50.0)
    _set_sensor_force(head_sensor, 20.0)
    _set_sensor_force(thigh_sensor, 40.0)
    _set_sensor_force(base_sensor, 50.0)
    assert not bool(illegal_climb_base_contact(env).any())
    assert not bool(illegal_climb_post_mount_contact(env).any())

    # Hip > 2 N fails IMMEDIATELY even standing upright in the wall climb zone.
    _set_sensor_force(hip_sensor, 5.0)
    assert bool(vel_mdp.illegal_contact(env, sensor_name="hip_ground_touch", force_threshold=2.0).all())
    _set_sensor_force(hip_sensor, 0.0)

    # Heavy torso (> 80 N) triggers base_ground_contact termination.
    _set_sensor_force(torso_sensor, 90.0)
    assert bool(illegal_climb_base_contact(env).all())
    _set_sensor_force(torso_sensor, 20.0)

    # Heavy head/LiDAR (> 40 N) triggers base_ground_contact termination.
    _set_sensor_force(head_sensor, 50.0)
    assert bool(illegal_climb_base_contact(env).all())
    _set_sensor_force(head_sensor, 0.0)
    _set_sensor_force(torso_sensor, 0.0)

    # Collapsed below 0.16m in wall zone -> True.
    collapse_pose = wall_pose.clone()
    collapse_pose[:, 2] = cmd.approach_z_w + 0.10
    robot.write_root_link_pose_to_sim(collapse_pose)
    env.sim.forward()
    _set_sensor_force(base_sensor, 10.0)
    assert bool(illegal_climb_base_contact(env).all())

    # Post-mount: both base (> 2 N) and thigh (> 1 N) terminate.
    cmd.ever_mounted[:] = True
    robot.write_root_link_pose_to_sim(wall_pose)
    env.sim.forward()
    _set_sensor_force(base_sensor, 10.0)
    _set_sensor_force(thigh_sensor, 5.0)
    assert bool(illegal_climb_base_contact(env).all())
    assert bool(illegal_climb_post_mount_contact(env).all())

    # Restore pose/force/mounted before symmetry check.
    cmd.ever_mounted[:] = save_mounted
    for s in (base_sensor, torso_sensor, head_sensor, hip_sensor, thigh_sensor):
      _set_sensor_force(s, 0.0)
    robot.write_root_link_pose_to_sim(save_pose)
    env.sim.forward()

    # Symmetric penalty around target_vx blocks overspeed launch shortcuts.
    base_p = robot.data.root_link_pose_w.clone()
    cmd.target_vx[:] = 0.60
    v_lo = torch.zeros((16, 6), device="cpu")
    v_lo[:, 0] = 0.40
    robot.write_root_link_velocity_to_sim(v_lo)
    rew_lo = climb_forward_velocity(env, command_name="twist", std=0.25)
    v_hi = torch.zeros((16, 6), device="cpu")
    v_hi[:, 0] = 0.80
    robot.write_root_link_velocity_to_sim(v_hi)
    rew_hi = climb_forward_velocity(env, command_name="twist", std=0.25)
    assert torch.allclose(rew_lo, rew_hi, atol=1e-5)
    robot.write_root_link_pose_to_sim(base_p)
  finally:
    env.close()
  assert not torch.cuda.is_initialized()
