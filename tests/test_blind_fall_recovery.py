"""CPU unit and integration tests for Stage 3A Skill #5 (Unitree-Go2-Blind-Fall-Recovery)."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import math
import os
from pathlib import Path
import subprocess
import sys

from src.mujoco_warp_runtime import configure_runtime

configure_runtime()

from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
import numpy as np
import pytest
import torch

from mjlab.utils.lab_api.math import euler_xyz_from_quat, quat_from_euler_xyz, wrap_to_pi
from scripts import node224_ctl
from scripts.eval_skill5_takeover import verify_compiled_fall_raycasts
import src.tasks
from src.experiment_control.blind_training import validate_blind_actor_config
from src.tasks.blind_parkour.env_cfgs import unitree_go2_blind_fall_recovery_env_cfg
from src.tasks.blind_parkour.fall_mdp import (
  FallRecoveryCommand,
  fall_recovery_completed_timeout,
  fall_recovery_privileged_state,
  fall_recovery_terrain_levels,
  out_of_recovery_arena,
  recovery_upright_orientation,
  recovery_upper_contact_penalty,
)
from src.tasks.blind_parkour.fall_terrains import roll_deg_for_difficulty
from src.tasks.blind_parkour.takeover import (
  FallRecoveryTakeoverControllerConfig,
  MODE_BLENDING,
  MODE_RECOVER,
  MODE_SKILL0_ACTIVE,
  ProprioceptiveFallRecoveryTakeoverController,
  Stage1FallRecoveryAcceptanceConfig,
  evaluate_stage1_fall_recovery_trace,
  summarize_stage1_fall_recovery_trials,
)
from src.tasks.velocity.rl.runner import VelocityOnPolicyRunner

REPO_ROOT = Path(__file__).resolve().parents[1]
STAGING_7_0_CKPT = REPO_ROOT / "sim2sim/staging/7.0_model_3000/model_3000.pt"


def _make_fall_trace(
  *,
  t_steps: int = 300,
  step_dt: float = 0.02,
  init_roll_deg: float = 180.0,
  deck_z_m: float = 0.0,
) -> dict[str, np.ndarray | float]:
  steps = np.arange(t_steps)
  mode = np.full(t_steps, MODE_RECOVER, dtype=np.int64)
  mode[120:129] = MODE_BLENDING
  mode[129:] = MODE_SKILL0_ACTIVE
  upright = np.empty(t_steps, dtype=np.float64)
  upright[:30] = -0.95
  upright[30:90] = np.linspace(-0.95, math.cos(math.radians(5.0)), 60)
  upright[90:] = math.cos(math.radians(3.0))
  root_z = np.where(steps < 90, 0.15, 0.32)
  upper = np.where(steps < 90, 40.0, 0.0)
  return {
    "root_x_m": steps * 0.011,
    "root_y_m": np.zeros(t_steps),
    "root_z_m": root_z,
    "upright_z": upright,
    "vx_mps": np.where(steps < 100, 0.0, 0.55),
    "cmd_vx_mps": np.where(steps < 100, 0.0, 0.55),
    "upper_contact_n": upper,
    "mode": mode,
    "init_roll_deg": init_roll_deg,
    "deck_z_m": deck_z_m,
    "origin_y_m": 0.0,
    "deck_half_y_m": 5.0,
    "step_dt": step_dt,
  }


def test_roll_deg_for_difficulty_monotone_and_bounds() -> None:
  r0 = roll_deg_for_difficulty(0.0)
  rmid = roll_deg_for_difficulty(0.65)
  r1 = roll_deg_for_difficulty(1.0)
  assert math.isclose(r0, 55.0, abs_tol=1e-6)
  assert math.isclose(rmid, 135.0, abs_tol=1e-6)
  assert math.isclose(r1, 180.0, abs_tol=1e-6)
  assert r0 < rmid < r1
  vals = [roll_deg_for_difficulty(d) for d in np.linspace(0.0, 1.0, 11)]
  assert all(a <= b for a, b in zip(vals, vals[1:]))

  with pytest.raises(ValueError, match="Invalid roll bounds"):
    roll_deg_for_difficulty(0.5, min_roll_deg=-5.0)
  with pytest.raises(ValueError, match="Invalid roll bounds"):
    roll_deg_for_difficulty(0.5, max_roll_deg=185.0)
  with pytest.raises(ValueError, match="Invalid roll bounds"):
    roll_deg_for_difficulty(0.5, min_roll_deg=120.0, max_roll_deg=60.0)


def test_blind_fall_recovery_registration_blindness_and_terminations() -> None:
  src.tasks.register_tasks()
  train_cfg = load_env_cfg("Unitree-Go2-Blind-Fall-Recovery", play=False)
  play_cfg = load_env_cfg("Unitree-Go2-Blind-Fall-Recovery", play=True)
  rl_cfg = load_rl_cfg("Unitree-Go2-Blind-Fall-Recovery")
  assert train_cfg.scene.terrain is not None
  assert play_cfg.scene.terrain is not None
  assert rl_cfg.experiment_name == "go2_blind_parkour"

  validate_blind_actor_config(train_cfg)
  validate_blind_actor_config(play_cfg)

  actor_obs = train_cfg.observations["actor"]
  critic_obs = train_cfg.observations["critic"]
  assert "fall_recovery_privileged_state" not in actor_obs.terms
  assert "fall_recovery_privileged_state" in critic_obs.terms

  for banned in (
    "fell_over",
    "base_ground_contact",
    "thigh_ground_contact",
    "leg_self_collision",
  ):
    assert banned not in train_cfg.terminations
    assert banned not in play_cfg.terminations
  assert "recovery_completed" in train_cfg.terminations
  assert "out_of_recovery_arena" in train_cfg.terminations
  assert train_cfg.rewards["body_ang_vel"].weight == pytest.approx(-0.015)
  assert train_cfg.rewards["recovery_upper_contact_penalty"].weight == pytest.approx(-3.0)
  assert "amp" not in train_cfg.observations
  assert "amp_gate" not in train_cfg.observations

  leaked = deepcopy(train_cfg)
  leaked.observations["actor"].terms["fall_recovery_privileged_state"] = ObservationTermCfg(
    func=fall_recovery_privileged_state,
    params={"command_name": "twist"},
  )
  with pytest.raises(RuntimeError, match="unapproved sensor/function"):
    validate_blind_actor_config(leaked)


def test_fall_recovery_reset_physics_command_and_mdp_helpers() -> None:
  rolls = [90.0, 180.0]
  cfg = unitree_go2_blind_fall_recovery_env_cfg(
    play=True,
    eval_roll_deg=rolls,
    seed=42,
  )
  cfg.scene.num_envs = 2
  validate_blind_actor_config(cfg)

  env = ManagerBasedRlEnv(cfg, device="cpu")
  try:
    ray_checks = verify_compiled_fall_raycasts(env, rolls)
    assert len(ray_checks) == 2
    assert all(abs(c["ray_spawn_z_m"]) < 1e-4 for c in ray_checks)
    assert all(abs(c["ray_runout_z_m"]) < 1e-4 for c in ray_checks)

    terrain = env.scene.terrain
    assert terrain is not None and terrain.terrain_origins is not None
    cols = torch.tensor([0, 1], dtype=torch.long)
    terrain.terrain_levels[:] = 0
    terrain.terrain_types[:] = cols
    terrain.env_origins[:] = terrain.terrain_origins[0, cols]

    obs, _ = env.reset()
    assert obs["actor"].shape == (2, 24, 47)
    assert torch.isfinite(obs["actor"]).all()
    assert "critic" in obs and obs["critic"].shape[1] >= 4

    robot = env.scene["robot"]
    cmd = env.command_manager.get_term("twist")
    assert isinstance(cmd, FallRecoveryCommand)

    up_z_init = -robot.data.projected_gravity_b[:, 2]
    assert abs(float(up_z_init[0].item())) <= 0.15
    assert float(up_z_init[1].item()) <= -0.95
    assert bool(cmd.ever_fallen.all().item())
    assert not bool(cmd.ever_stood_up.any().item())
    assert torch.allclose(cmd.command[:, 0], torch.zeros(2))
    assert float(cmd.init_roll_deg[0].item()) == pytest.approx(90.0)
    assert float(cmd.init_roll_deg[1].item()) == pytest.approx(180.0)
    assert float(robot.data.root_link_pos_w[0, 2] - cmd.deck_z_w[0]) == pytest.approx(
      0.155041 + 0.008, abs=0.015
    )
    assert float(robot.data.root_link_pos_w[1, 2] - cmd.deck_z_w[1]) == pytest.approx(
      0.0570 + 0.008, abs=0.015
    )

    # Settle fallen bodies for several real physics steps onto flat pad: no NaNs, bounded smooth resting shell load.
    for _ in range(5):
      obs, _, _, _, _ = env.step(torch.zeros(2, 12))
      assert torch.isfinite(obs["actor"]).all()
      assert torch.isfinite(robot.data.root_link_pos_w).all()
    pen_fallen = recovery_upper_contact_penalty(env)
    assert torch.isfinite(pen_fallen).all()
    assert bool((pen_fallen >= 0.0).all().item())
    assert bool((pen_fallen < 4.0).all().item())

    # Place robot in nominal standing posture over pad and step until feet load >= 3.
    stand_pos = torch.stack(
      [
        terrain.env_origins[:, 0],
        terrain.env_origins[:, 1],
        cmd.deck_z_w + 0.30,
      ],
      dim=-1,
    )
    stand_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    robot.write_root_link_pose_to_sim(torch.cat([stand_pos, stand_quat], dim=-1))
    robot.write_root_link_velocity_to_sim(torch.zeros(2, 6))
    robot.write_joint_state_to_sim(robot.data.default_joint_pos.clone(), torch.zeros(2, 12))
    env.sim.forward()
    for _ in range(6):
      env.step(torch.zeros(2, 12))
    assert bool(cmd.ever_stood_up.all().item())
    assert torch.allclose(cmd.command[:, 0], cmd.target_vx)
    assert torch.allclose(recovery_upper_contact_penalty(env), torch.zeros(2))

    priv = fall_recovery_privileged_state(env, command_name="twist")
    assert priv.shape == (2, 4) and torch.isfinite(priv).all()

    # Check out_of_recovery_arena and timeout termination helpers.
    assert not bool(out_of_recovery_arena(env, command_name="twist").any().item())
    oob_pos = robot.data.root_link_pos_w.clone()
    oob_pos[0, 1] = terrain.env_origins[0, 1] + cmd.deck_half_y[0] + 0.50
    robot.write_root_link_pose_to_sim(torch.cat([oob_pos, stand_quat], dim=-1))
    env.sim.forward()
    oob = out_of_recovery_arena(env, command_name="twist")
    assert bool(oob[0].item()) and not bool(oob[1].item())

    cmd.completed[0] = False
    cmd.completed[1] = True
    cmd.standup_hold_s[1] = 2.0
    to = fall_recovery_completed_timeout(env, command_name="twist", runout_hold_s=1.50)
    assert not bool(to[0].item()) and bool(to[1].item())

    # Regression: standup_hold_s accumulates cleanly with 2+ loaded feet and resets when tilted < cos(20 deg).
    cmd.ever_fallen[:] = True
    cmd.ever_stood_up[:] = True
    cmd.standup_hold_s[:] = 0.25
    tilt_rad = torch.full((2,), math.radians(30.0))
    tilt_quat = quat_from_euler_xyz(tilt_rad, torch.zeros(2), torch.zeros(2))
    robot.write_root_link_pose_to_sim(torch.cat([stand_pos, tilt_quat], dim=-1))
    env.sim.forward()
    env.step(torch.zeros(2, 12))
    assert float(cmd.standup_hold_s[0].item()) == pytest.approx(0.0)

    # Regression: linear-in-angle recovery_upright_orientation retains strong gradient near 180 deg.
    q180 = quat_from_euler_xyz(torch.full((2,), math.pi), torch.zeros(2), torch.zeros(2))
    robot.write_root_link_pose_to_sim(torch.cat([stand_pos, q180], dim=-1))
    env.sim.forward()
    r180 = float(recovery_upright_orientation(env)[0].item())
    q170 = quat_from_euler_xyz(torch.full((2,), math.radians(170.0)), torch.zeros(2), torch.zeros(2))
    robot.write_root_link_pose_to_sim(torch.cat([stand_pos, q170], dim=-1))
    env.sim.forward()
    r170 = float(recovery_upright_orientation(env)[0].item())
    assert (r170 - r180) >= 0.04

    # Regression: command_manager.reset(env_ids) refreshes init_roll_deg, init_yaw, and ever_fallen.
    cmd.cfg.eval_roll_deg = None
    new_yaw = torch.tensor([0.75, -0.45])
    new_quat = quat_from_euler_xyz(
      torch.tensor([math.radians(170.0), math.radians(95.0)]),
      torch.zeros(2),
      new_yaw,
    )
    robot.write_root_link_pose_to_sim(torch.cat([stand_pos, new_quat], dim=-1))
    env.sim.forward()
    env.command_manager.reset(torch.tensor([0, 1], dtype=torch.long))
    assert float(cmd.init_roll_deg[0].item()) == pytest.approx(170.0, abs=1.0)
    assert float(cmd.init_roll_deg[1].item()) == pytest.approx(95.0, abs=1.0)
    assert float(cmd.init_yaw[0].item()) == pytest.approx(0.75, abs=0.05)
    assert bool(cmd.ever_fallen.all().item())
  finally:
    env.close()


def test_fall_recovery_curriculum_slice_safe_and_warm_start_from_70(tmp_path: Path) -> None:
  cfg = unitree_go2_blind_fall_recovery_env_cfg(play=False, num_rows=4, num_cols=2, seed=42)
  cfg.scene.num_envs = 2
  env = ManagerBasedRlEnv(cfg, device="cpu")
  try:
    env.reset()
    terrain = env.scene.terrain
    assert terrain is not None
    cmd = env.command_manager.get_term("twist")
    assert isinstance(cmd, FallRecoveryCommand)

    env.common_step_counter = 0
    stats0 = fall_recovery_terrain_levels(env, slice(None), command_name="twist")
    assert set(stats0) == {"mean_level", "max_level", "mean_roll_deg"}

    env.common_step_counter = 10
    terrain.terrain_levels[:] = torch.tensor([1, 2], dtype=torch.long)
    cmd.completed[:] = torch.tensor([True, False])
    cmd.ever_stood_up[:] = torch.tensor([True, False])
    cmd.max_upright_z[:] = torch.tensor([0.99, 0.10])
    stats1 = fall_recovery_terrain_levels(
      env, torch.tensor([0, 1], dtype=torch.long), command_name="twist", replay_prob=0.0
    )
    assert int(terrain.terrain_levels[0].item()) == 2
    assert int(terrain.terrain_levels[1].item()) == 1
    assert float(stats1["mean_roll_deg"].item()) > 0.0

    # Regression: real env.step() auto-reset runs dt==0 capture after sim.forward().
    robot = env.scene["robot"]
    cmd.completed[0] = True
    cmd.standup_hold_s[0] = 2.0
    cmd.completed[1] = False
    cmd.standup_hold_s[1] = 0.0
    env.step(torch.zeros(2, 12))
    _, _, post_yaw = euler_xyz_from_quat(robot.data.root_link_quat_w)
    assert float(cmd.init_roll_deg[0].item()) >= 30.0
    assert bool(cmd.ever_fallen[0].item())
    assert abs(float(wrap_to_pi(cmd.init_yaw[0:1] - post_yaw[0:1]).item())) < 1e-3
  finally:
    env.close()

  if not STAGING_7_0_CKPT.exists():
    pytest.skip(f"Missing staging checkpoint: {STAGING_7_0_CKPT}")

  src.tasks.register_tasks()
  warm_cfg = unitree_go2_blind_fall_recovery_env_cfg(play=False, num_rows=2, num_cols=2, seed=42)
  warm_cfg.scene.num_envs = 2
  rl_cfg = load_rl_cfg("Unitree-Go2-Blind-Fall-Recovery")
  rl_cfg.logger = "tensorboard"
  warm_env = ManagerBasedRlEnv(warm_cfg, device="cpu")
  vec_env = RslRlVecEnvWrapper(warm_env, clip_actions=rl_cfg.clip_actions)
  try:
    runner = VelocityOnPolicyRunner(vec_env, asdict(rl_cfg), str(tmp_path / "warm"), "cpu")
    runner.load_warm_start(str(STAGING_7_0_CKPT), load_critic=False, map_location="cpu")
    assert runner.current_learning_iteration == 0
  finally:
    vec_env.close()


def test_proprioceptive_fall_recovery_takeover_controller_and_trace_evaluator() -> None:
  ctrl = ProprioceptiveFallRecoveryTakeoverController(
    2,
    device="cpu",
    cfg=FallRecoveryTakeoverControllerConfig(
      step_dt=0.02,
      handover_window_s=0.10,
      min_recover_time_s=0.10,
      confirm_steps=3,
    ),
  )
  ang_vel = torch.zeros(2, 3)
  a5 = torch.ones(2, 12)
  a0 = torch.full((2, 12), 2.0)

  # Env 0 starts fallen (supine); Env 1 starts upright and never fell.
  grav_init = torch.tensor([[0.0, 0.0, 0.95], [0.0, 0.0, -1.0]])
  aux_crouch = torch.zeros(2, 16)
  aux_crouch[:, 0:4] = 1.0
  aux_crouch[:, 8:12] = 0.15

  for _ in range(8):
    out = ctrl.step(
      projected_gravity_b=grav_init,
      base_ang_vel_b=ang_vel,
      pred_aux_state=aux_crouch,
      a_skill5=a5,
      a_skill0=a0,
    )
    assert torch.all(ctrl.mode == MODE_RECOVER)
    assert torch.allclose(out, a5)
  assert bool(ctrl.fall_event_seen[0].item()) and not bool(ctrl.fall_event_seen[1].item())

  # Even upright, crouched knees (< 0.33) or <2 loaded feet block handover.
  grav_up = torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]])
  for _ in range(5):
    ctrl.step(
      projected_gravity_b=grav_up,
      base_ang_vel_b=ang_vel,
      pred_aux_state=aux_crouch,
      a_skill5=a5,
      a_skill0=a0,
    )
    assert int(ctrl.mode[0].item()) == MODE_RECOVER

  aux_one_foot = torch.zeros(2, 16)
  aux_one_foot[:, 0:1] = 1.0
  aux_one_foot[:, 8:12] = 0.50
  for _ in range(5):
    ctrl.step(
      projected_gravity_b=grav_up,
      base_ang_vel_b=ang_vel,
      pred_aux_state=aux_one_foot,
      a_skill5=a5,
      a_skill0=a0,
    )
    assert int(ctrl.mode[0].item()) == MODE_RECOVER

  # Upright + 2+ loaded feet (diagonal trot) + stood knees -> Env 0 blends -> Skill #0, Env 1 stays MODE_RECOVER.
  aux_two_feet = torch.zeros(2, 16)
  aux_two_feet[:, 0:2] = 1.0
  aux_two_feet[:, 8:12] = 0.50
  modes_env0: list[int] = []
  for _ in range(10):
    out = ctrl.step(
      projected_gravity_b=grav_up,
      base_ang_vel_b=ang_vel,
      pred_aux_state=aux_two_feet,
      a_skill5=a5,
      a_skill0=a0,
    )
    modes_env0.append(int(ctrl.mode[0].item()))
    assert int(ctrl.mode[1].item()) == MODE_RECOVER
  assert MODE_BLENDING in modes_env0
  assert modes_env0[-1] == MODE_SKILL0_ACTIVE
  assert torch.allclose(out[0], a0[0])

  accept = Stage1FallRecoveryAcceptanceConfig(eval_roll_deg=(90.0, 180.0), step_dt=0.02)
  # Passes even with 40 N upper_contact_n during pre-handover push-off phase!
  v_ok = evaluate_stage1_fall_recovery_trace(_make_fall_trace(init_roll_deg=180.0), accept)
  assert v_ok["passed"] and v_ok["stood_upright"]
  assert v_ok["recovery_time_s"] == pytest.approx(2.40)

  # Fails upper_contact ONLY if contact happens at or after handover start.
  t_hit = _make_fall_trace(init_roll_deg=90.0)
  t_hit["upper_contact_n"][125] = 5.0
  v_hit = evaluate_stage1_fall_recovery_trace(t_hit, accept)
  assert "upper_contact" in v_hit["failures"]

  t_never = _make_fall_trace()
  t_never["upright_z"] = np.full(300, -0.9)
  assert "never_stood_upright" in evaluate_stage1_fall_recovery_trace(t_never, accept)["failures"]

  t_prem = _make_fall_trace()
  t_prem["mode"][20:29] = MODE_BLENDING
  t_prem["mode"][29:] = MODE_SKILL0_ACTIVE
  assert "premature_handover" in evaluate_stage1_fall_recovery_trace(t_prem, accept)["failures"]

  t_slow_rec = _make_fall_trace(t_steps=480)
  t_slow_rec["mode"] = np.full(480, MODE_RECOVER, dtype=np.int64)
  t_slow_rec["mode"][300:309] = MODE_BLENDING
  t_slow_rec["mode"][309:] = MODE_SKILL0_ACTIVE
  t_slow_rec["upright_z"] = np.full(480, math.cos(math.radians(3.0)))
  t_slow_rec["root_z_m"] = np.full(480, 0.32)
  t_slow_rec["upper_contact_n"] = np.zeros(480)
  t_slow_rec["vx_mps"] = np.full(480, 0.55)
  t_slow_rec["cmd_vx_mps"] = np.full(480, 0.55)
  assert "recovery_too_slow" in evaluate_stage1_fall_recovery_trace(t_slow_rec, accept)["failures"]

  t_slow_blend = _make_fall_trace()
  t_slow_blend["mode"][120:136] = MODE_BLENDING
  t_slow_blend["mode"][136:] = MODE_SKILL0_ACTIVE
  assert "handover_window_exceeded" in evaluate_stage1_fall_recovery_trace(t_slow_blend, accept)["failures"]

  summary = summarize_stage1_fall_recovery_trials([v_ok, v_hit], accept)
  assert summary["total"] == 2 and summary["passed_count"] == 1
  assert "180.0deg" in summary["by_height"] and "90.0deg" in summary["by_height"]


def test_node224_ctl_and_standalone_eval_skill5_preflight() -> None:
  args = node224_ctl.build_parser().parse_args(
    [
      "start",
      "--job-id",
      "skill5_recover_v1",
      "--task",
      "Unitree-Go2-Blind-Fall-Recovery",
      "--version",
      "him_blind_skill5_v1",
      "--total-iterations",
      "1501",
      "--no-warm-start-load-critic",
    ]
  )
  assert args.cmd == "start"
  assert args.task == "Unitree-Go2-Blind-Fall-Recovery"
  assert args.version == "him_blind_skill5_v1"

  skill0_ckpt = REPO_ROOT / "sim2sim/staging/7.1_model_200/model_200.pt"
  if not skill0_ckpt.exists():
    pytest.skip(f"Missing Skill #0 checkpoint: {skill0_ckpt}")

  env_vars = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
  env_vars["CUDA_VISIBLE_DEVICES"] = ""
  proc = subprocess.run(
    [
      sys.executable,
      str(REPO_ROOT / "scripts/eval_skill5_takeover.py"),
      "--skill0-checkpoint",
      str(skill0_ckpt),
      "--skill5-checkpoint",
      str(skill0_ckpt),
      "--preflight",
    ],
    cwd=str(REPO_ROOT),
    env=env_vars,
    capture_output=True,
    text=True,
    check=False,
  )
  assert proc.returncode == 0, proc.stderr or proc.stdout
  assert "SKILL5_TAKEOVER_PREFLIGHT_OK" in proc.stdout
