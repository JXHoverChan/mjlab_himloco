"""CPU verification suite for Stage 3A Skill #3 commanded gap jump & Stage I takeover."""

from __future__ import annotations

from src.mujoco_warp_runtime import configure_runtime

configure_runtime()

from copy import deepcopy
from dataclasses import asdict
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
import numpy as np
import pytest
import torch

from scripts import node224_ctl as ctl
from scripts.eval_skill3_takeover import verify_compiled_jump_raycasts
import src.tasks
from src.experiment_control.blind_training import validate_blind_actor_config
from src.tasks.blind_parkour.env_cfgs import unitree_go2_blind_command_jump_env_cfg
from src.tasks.blind_parkour.jump_mdp import (
  CommandJumpCommand,
  fell_into_gap,
  jump_completed_timeout,
  jump_privileged_state,
  jump_terrain_levels,
  out_of_jump_corridor,
)
from src.tasks.blind_parkour.jump_terrains import gap_width_for_difficulty
from src.tasks.blind_parkour.takeover import (
  JumpTakeoverControllerConfig,
  MODE_BLENDING,
  MODE_JUMP,
  MODE_SKILL0_ACTIVE,
  ProprioceptiveJumpTakeoverController,
  Stage1JumpAcceptanceConfig,
  evaluate_stage1_jump_trace,
  summarize_stage1_jump_trials,
)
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


def test_gap_width_curriculum_curve() -> None:
  assert gap_width_for_difficulty(0.0) == pytest.approx(0.18)
  assert gap_width_for_difficulty(0.65) == pytest.approx(0.40)
  assert gap_width_for_difficulty(1.0) == pytest.approx(0.60)

  samples = [gap_width_for_difficulty(d) for d in np.linspace(0.0, 1.0, 21)]
  assert all(b >= a for a, b in zip(samples, samples[1:]))

  with pytest.raises(ValueError, match="max_width_m"):
    gap_width_for_difficulty(0.5, min_width_m=0.60, max_width_m=0.40)
  assert not torch.cuda.is_initialized()


def test_blind_command_jump_registration_and_strict_blindness() -> None:
  src.tasks.register_tasks()
  env_cfg = load_env_cfg("Unitree-Go2-Blind-Command-Jump")
  play_cfg = load_env_cfg("Unitree-Go2-Blind-Command-Jump", play=True)
  rl_cfg = load_rl_cfg("Unitree-Go2-Blind-Command-Jump")

  assert not hasattr(env_cfg, "lp_acrl")
  assert not hasattr(play_cfg, "lp_acrl")
  assert env_cfg.observations["actor"].history_length == 24
  assert "jump_privileged_state" in env_cfg.observations["critic"].terms
  assert "jump_privileged_state" not in env_cfg.observations["actor"].terms
  assert "aux_state" in env_cfg.observations
  assert rl_cfg.algorithm.aux_obs_group == "aux_state"
  assert tuple(rl_cfg.algorithm.target_encoder.hidden_dims) == (128, 64)
  assert rl_cfg.algorithm.target_encoder.aux_state_dim == 0
  assert rl_cfg.algorithm.source_encoder.aux_state_dim == 16

  assert len(validate_blind_actor_config(env_cfg)) == 7

  leaky = deepcopy(env_cfg)
  leaky.observations["actor"].terms["leak"] = ObservationTermCfg(
    func=jump_privileged_state,
    params={"command_name": "twist"},
  )
  with pytest.raises(RuntimeError, match="unapproved sensor/function"):
    validate_blind_actor_config(leaky)
  assert not torch.cuda.is_initialized()


def test_compiled_jump_env_raycasts_trigger_pulse_warm_start_and_mdp() -> None:
  src.tasks.register_tasks()
  cfg = unitree_go2_blind_command_jump_env_cfg(
    play=False,
    eval_widths_m=(0.40, 0.60),
    seed=42,
  )
  cfg.scene.num_envs = 4
  cfg.curriculum = {
    "terrain_levels": load_env_cfg("Unitree-Go2-Blind-Command-Jump").curriculum[
      "terrain_levels"
    ]
  }
  rl_cfg = load_rl_cfg("Unitree-Go2-Blind-Command-Jump")
  rl_cfg.logger = "tensorboard"

  env = ManagerBasedRlEnv(cfg, device="cpu")
  try:
    ray_checks = verify_compiled_jump_raycasts(env, [0.40, 0.60])
    assert all(abs(c["ray_launch_height_m"]) < 1e-4 for c in ray_checks)
    assert all(abs(c["ray_pit_height_m"] + 0.60) < 1e-4 for c in ray_checks)
    assert all(abs(c["ray_landing_height_m"]) < 1e-4 for c in ray_checks)
    assert [round(c["catalog_gap_width_m"], 2) for c in ray_checks] == [0.40, 0.60]

    vec_env = RslRlVecEnvWrapper(env, clip_actions=rl_cfg.clip_actions)
    obs, _ = vec_env.reset()
    assert tuple(obs["actor"].shape) == (4, 24, 47)
    assert tuple(obs["critic"].shape) == (4, 273)
    assert tuple(obs["aux_state"].shape) == (4, 16)
    assert tuple(obs["target_encoder"].shape) == (4, 45)
    assert tuple(obs["velocity"].shape) == (4, 3)
    for group_tensor in obs.values():
      assert torch.isfinite(group_tensor).all()

    base_sensor = env.scene["base_ground_touch"].data
    thigh_sensor = env.scene["thigh_ground_touch"].data
    assert not bool((base_sensor.found > 0).any())
    assert not bool((thigh_sensor.found > 0).any())

    # Verify bounded 0.35 s external jump_trigger + gap_width_m pulse in command[:, 1].
    cmd = env.command_manager.get_term("twist")
    assert isinstance(cmd, CommandJumpCommand)
    robot = env.scene["robot"]
    assert not bool(cmd.triggered.any())
    assert not bool(cmd.trigger_active.any())
    assert torch.allclose(cmd.command[:, 1], torch.zeros(4))

    pose_launch = robot.data.root_link_pose_w.clone()
    pose_launch[:, 0] = cmd.gap_start_x_w - cmd.trigger_lead_m + 0.05
    pose_launch[:, 1] = env.scene.terrain.env_origins[:, 1]
    robot.write_root_link_pose_to_sim(pose_launch)
    env.sim.forward()
    cmd.compute(0.02)
    assert bool(cmd.triggered.all())
    assert bool(cmd.trigger_active.all())
    assert torch.allclose(cmd.command[:, 1], cmd.gap_width_m)

    # Pulse remains active briefly (< 0.35 s) and clears cleanly after 0.35 s.
    cmd.compute(0.20)
    assert bool(cmd.trigger_active.all())
    assert torch.allclose(cmd.command[:, 1], cmd.gap_width_m)

    cmd.compute(0.20)
    assert not bool(cmd.trigger_active.any())
    assert torch.allclose(cmd.command[:, 1], torch.zeros(4))

    # Reset back to clean launch spawn before warm-start step check.
    obs, _ = vec_env.reset()
    assert not bool(cmd.triggered.any())
    assert torch.allclose(cmd.command[:, 1], torch.zeros(4))

    assert STAGING_7_0_CKPT.is_file(), f"Missing staging checkpoint: {STAGING_7_0_CKPT}"
    ckpt_pkg = torch.load(STAGING_7_0_CKPT, map_location="cpu", weights_only=False)
    with tempfile.TemporaryDirectory() as tmp:
      runner = VelocityOnPolicyRunner(vec_env, asdict(rl_cfg), log_dir=tmp, device="cpu")
      assert runner.alg.critic.mlp[0].weight.shape == (512, 273)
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

    next_obs, rewards, dones, _ = vec_env.step(actions)
    assert torch.isfinite(next_obs["actor"]).all()
    assert torch.isfinite(rewards).all()
    assert dones.shape == (4,)

    # Verify slice-safe curriculum and timeout / pit / corridor checks.
    curr_metrics = jump_terrain_levels(env, slice(None))
    assert "mean_gap_width_m" in curr_metrics
    assert torch.isfinite(curr_metrics["mean_gap_width_m"])

    cmd.ever_landed_across[:] = True
    cmd.completed[:] = True
    cmd.landing_hold_s[:] = 2.0
    pose_end = robot.data.root_link_pose_w.clone()
    pose_end[:, 0] = cmd.landing_end_x_w - 0.10
    pose_end[:, 1] = env.scene.terrain.env_origins[:, 1]
    pose_end[:, 2] = cmd.landing_z_w + 0.30
    robot.write_root_link_pose_to_sim(pose_end)
    env.sim.forward()
    assert not bool(out_of_jump_corridor(env).any())
    assert not bool(fell_into_gap(env).any())
    assert bool(jump_completed_timeout(env).all())

    pose_pit = pose_end.clone()
    pose_pit[:, 2] = cmd.landing_z_w - 0.25
    robot.write_root_link_pose_to_sim(pose_pit)
    env.sim.forward()
    assert bool(fell_into_gap(env).all())
  finally:
    env.close()
  assert not torch.cuda.is_initialized()


def _make_synthetic_jump_trace(
  *,
  t_steps: int = 240,
  step_dt: float = 0.02,
  gap_end_x: float = 2.6,
  gap_w: float = 0.60,
  land_step: int = 52,
  blend_start: int = 60,
  blend_end: int = 68,
  tilt_during_handover_deg: float = 6.0,
  upper_contact_val: float = 0.0,
  root_y_val: float = 0.0,
  vx_val: float = 0.90,
  cmd_vx_val: float = 0.90,
) -> dict[str, object]:
  mode = np.zeros(t_steps, dtype=np.int64)
  mode[blend_start:blend_end] = MODE_BLENDING
  mode[blend_end:] = MODE_SKILL0_ACTIVE

  steps = np.arange(t_steps)
  pre_land_x = np.minimum(1.6 + steps * 0.018, gap_end_x - 0.15)
  root_x = np.where(
    steps >= land_step,
    (gap_end_x + 0.35) + (steps - land_step) * 0.018,
    pre_land_x,
  )
  root_z = np.where(steps >= land_step, 0.30, 0.36)
  upright = np.full(t_steps, math.cos(math.radians(5.0)))
  upright[blend_start : blend_end + 1] = math.cos(math.radians(tilt_during_handover_deg))
  return {
    "root_x_m": root_x,
    "root_y_m": np.full(t_steps, root_y_val),
    "root_z_m": root_z,
    "upright_z": upright,
    "vx_mps": np.full(t_steps, vx_val),
    "cmd_vx_mps": np.full(t_steps, cmd_vx_val),
    "upper_contact_n": np.full(t_steps, upper_contact_val),
    "mode": mode,
    "gap_end_x_m": gap_end_x,
    "gap_width_m": gap_w,
    "landing_z_m": 0.0,
    "origin_y_m": 0.0,
    "deck_half_y_m": 1.3,
    "step_dt": step_dt,
  }


def test_jump_takeover_controller_and_trace_verifier() -> None:
  default_jump_cfg = JumpTakeoverControllerConfig()
  assert default_jump_cfg.arm_max_loaded_feet == -1
  assert default_jump_cfg.confirm_steps == 10
  assert default_jump_cfg.confirm_max_tilt_deg == pytest.approx(10.0)
  ctrl_cfg = JumpTakeoverControllerConfig(
    step_dt=0.02,
    handover_window_s=0.20,
    min_jump_time_s=0.20,
    confirm_steps=3,
  )
  ctrl = ProprioceptiveJumpTakeoverController(2, device="cpu", cfg=ctrl_cfg)
  a3 = torch.ones(2, 12) * 1.0
  a0 = torch.ones(2, 12) * -1.0

  grav_flat = torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]])
  grav_trot = torch.tensor(
    [
      [math.sin(math.radians(6.0)), 0.0, -math.cos(math.radians(6.0))],
      [math.sin(math.radians(6.0)), 0.0, -math.cos(math.radians(6.0))],
    ]
  )
  gyro_calm = torch.zeros(2, 3)
  aux_flat = torch.zeros(2, 16)
  aux_flat[:, 0:4] = 1.0

  aux_trot = torch.zeros(2, 16)
  aux_trot[:, 0:4] = torch.tensor([1.0, 0.0, 0.0, 0.0])
  aux_trot[:, 4:8] = 0.20

  aux_air = aux_flat.clone()
  aux_air[0, 0:4] = 0.0
  aux_air[0, 4:8] = 0.85

  # Flat diagonal trotting (even with jump_triggered=True) must NOT false-arm before takeoff.
  for _ in range(5):
    act = ctrl.step(
      projected_gravity_b=grav_trot,
      base_ang_vel_b=gyro_calm,
      pred_aux_state=aux_trot,
      a_skill3=a3,
      a_skill0=a0,
      jump_triggered=torch.tensor([True, False]),
    )
    assert not bool(ctrl.jump_event_seen.any())
    assert torch.all(ctrl.mode == MODE_JUMP)
    assert torch.allclose(act, a3)

  # Pre-trigger unweighting alone must NOT arm jump handover when jump_triggered=False.
  for _ in range(12):
    act = ctrl.step(
      projected_gravity_b=grav_flat,
      base_ang_vel_b=gyro_calm,
      pred_aux_state=aux_air,
      a_skill3=a3,
      a_skill0=a0,
      jump_triggered=torch.tensor([False, False]),
    )
    assert not bool(ctrl.jump_event_seen.any())
    assert torch.all(ctrl.mode == MODE_JUMP)
    assert torch.allclose(act, a3)

  # Airborne phase after jump_triggered=True on env 0 only arms env 0.
  ctrl.step(
    projected_gravity_b=grav_flat,
    base_ang_vel_b=gyro_calm,
    pred_aux_state=aux_air,
    a_skill3=a3,
    a_skill0=a0,
    jump_triggered=torch.tensor([True, False]),
  )
  assert bool(ctrl.jump_event_seen[0]) and not bool(ctrl.jump_event_seen[1])

  modes_env0: list[int] = []
  for _ in range(14):
    act = ctrl.step(
      projected_gravity_b=grav_flat,
      base_ang_vel_b=gyro_calm,
      pred_aux_state=aux_flat,
      a_skill3=a3,
      a_skill0=a0,
      jump_triggered=torch.tensor([True, False]),
    )
    modes_env0.append(int(ctrl.mode[0].item()))
    assert int(ctrl.mode[1].item()) == MODE_JUMP

  assert MODE_BLENDING in modes_env0
  assert modes_env0[-1] == MODE_SKILL0_ACTIVE
  assert torch.allclose(act[0], a0[0])
  dur_steps = int((ctrl.handover_complete_step[0] - ctrl.handover_start_step[0]).item())
  assert dur_steps * ctrl_cfg.step_dt <= ctrl_cfg.handover_window_s + 1e-6

  accept_cfg = Stage1JumpAcceptanceConfig()
  v_pass = evaluate_stage1_jump_trace(_make_synthetic_jump_trace(), accept_cfg)
  assert v_pass["passed"] is True
  assert v_pass["landed"] is True
  summary = summarize_stage1_jump_trials([v_pass], accept_cfg)
  assert summary["passes_gate"] is True

  v_never = evaluate_stage1_jump_trace(_make_synthetic_jump_trace(land_step=1000), accept_cfg)
  assert "never_landed" in v_never["failures"]

  v_premature = evaluate_stage1_jump_trace(
    _make_synthetic_jump_trace(land_step=75, blend_start=58, blend_end=67), accept_cfg
  )
  assert "premature_handover" in v_premature["failures"]

  v_slow = evaluate_stage1_jump_trace(
    _make_synthetic_jump_trace(blend_start=58, blend_end=73), accept_cfg
  )
  assert "handover_window_exceeded" in v_slow["failures"]

  v_tilt = evaluate_stage1_jump_trace(
    _make_synthetic_jump_trace(tilt_during_handover_deg=25.0), accept_cfg
  )
  assert "handover_tilt_exceeded" in v_tilt["failures"]

  v_contact = evaluate_stage1_jump_trace(
    _make_synthetic_jump_trace(upper_contact_val=4.0), accept_cfg
  )
  assert "upper_contact" in v_contact["failures"]

  v_lat = evaluate_stage1_jump_trace(
    _make_synthetic_jump_trace(root_y_val=1.6), accept_cfg
  )
  assert "corridor_exit" in v_lat["failures"]
  assert not torch.cuda.is_initialized()


def test_eval_skill3_takeover_preflight_and_node224_ctl() -> None:
  parser = ctl.build_parser()
  parsed = parser.parse_args(
    [
      "start",
      "--job-id",
      "skill3_test",
      "--task",
      "Unitree-Go2-Blind-Command-Jump",
      "--version",
      "s3",
      "--total-iterations",
      "1501",
      "--no-warm-start-load-critic",
    ]
  )
  assert parsed.task == "Unitree-Go2-Blind-Command-Jump"
  assert parsed.warm_start_load_critic is False

  if not STAGING_7_0_CKPT.is_file():
    pytest.skip(f"Missing staging checkpoint: {STAGING_7_0_CKPT}")

  clean_env = {"PATH": os.environ.get("PATH", ""), "CUDA_VISIBLE_DEVICES": ""}
  proc = subprocess.run(
    [
      sys.executable,
      "scripts/eval_skill3_takeover.py",
      "--skill0-checkpoint",
      str(STAGING_7_0_CKPT),
      "--skill3-checkpoint",
      str(STAGING_7_0_CKPT),
      "--device",
      "cpu",
      "--preflight",
    ],
    cwd=str(REPO_ROOT),
    env=clean_env,
    capture_output=True,
    text=True,
    check=False,
  )
  assert proc.returncode == 0, f"eval_skill3_takeover preflight failed: {proc.stderr}"
  assert "SKILL3_TAKEOVER_PREFLIGHT_OK" in proc.stdout
  assert not torch.cuda.is_initialized()
