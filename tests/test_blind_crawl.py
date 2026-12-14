"""CPU unit and integration tests for Stage 3A Skill #4 (Unitree-Go2-Blind-Crawl)."""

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

from scripts import node224_ctl
from scripts.eval_skill4_takeover import verify_compiled_crawl_raycasts
import src.tasks
from src.experiment_control.blind_training import validate_blind_actor_config
from src.tasks.blind_parkour.crawl_mdp import (
  CommandCrawlCommand,
  crawl_completed_timeout,
  crawl_privileged_state,
  crawl_terrain_levels,
  out_of_crawl_corridor,
)
from src.tasks.blind_parkour.crawl_terrains import (
  CRAWL_BEAM_GEOM_PREFIX,
  clearance_for_difficulty,
)
from src.tasks.blind_parkour.env_cfgs import unitree_go2_blind_crawl_env_cfg
from src.tasks.blind_parkour.takeover import (
  CrawlTakeoverControllerConfig,
  MODE_BLENDING,
  MODE_CRAWL,
  MODE_SKILL0_ACTIVE,
  ProprioceptiveCrawlTakeoverController,
  Stage1CrawlAcceptanceConfig,
  evaluate_stage1_crawl_trace,
  summarize_stage1_crawl_trials,
)
from src.tasks.velocity.rl.runner import VelocityOnPolicyRunner

REPO_ROOT = Path(__file__).resolve().parents[1]
STAGING_7_0_CKPT = REPO_ROOT / "sim2sim/staging/7.0_model_3000/model_3000.pt"


def _make_crawl_trace(
  *,
  t_steps: int = 280,
  step_dt: float = 0.02,
  tunnel_end_x_m: float = 2.8,
  clearance_m: float = 0.26,
  deck_z_m: float = 0.0,
) -> dict[str, np.ndarray | float]:
  steps = np.arange(t_steps)
  mode = np.full(t_steps, MODE_CRAWL, dtype=np.int64)
  mode[110:119] = MODE_BLENDING
  mode[119:] = MODE_SKILL0_ACTIVE
  root_x = 1.6 + steps * 0.015
  root_z = np.where((steps >= 50) & (steps < 105), 0.19, 0.31)
  return {
    "root_x_m": root_x,
    "root_y_m": np.zeros(t_steps),
    "root_z_m": root_z,
    "upright_z": np.full(t_steps, math.cos(math.radians(4.0))),
    "vx_mps": np.full(t_steps, 0.65),
    "cmd_vx_mps": np.full(t_steps, 0.65),
    "upper_contact_n": np.zeros(t_steps),
    "mode": mode,
    "tunnel_end_x_m": tunnel_end_x_m,
    "clearance_m": clearance_m,
    "deck_z_m": deck_z_m,
    "origin_y_m": 0.0,
    "deck_half_y_m": 1.3,
    "step_dt": step_dt,
  }


def test_clearance_for_difficulty_monotone_and_bounds() -> None:
  c0 = clearance_for_difficulty(0.0)
  cmid = clearance_for_difficulty(0.65)
  c1 = clearance_for_difficulty(1.0)
  assert math.isclose(c0, 0.40, abs_tol=1e-6)
  assert math.isclose(cmid, 0.30, abs_tol=1e-6)
  assert math.isclose(c1, 0.26, abs_tol=1e-6)
  assert c0 > cmid > c1
  vals = [clearance_for_difficulty(d) for d in np.linspace(0.0, 1.0, 11)]
  assert all(a >= b for a, b in zip(vals, vals[1:]))

  with pytest.raises(ValueError, match="max_clearance_m"):
    clearance_for_difficulty(0.5, max_clearance_m=0.25, min_clearance_m=0.30)


def test_blind_crawl_registration_and_strict_47x24_blindness() -> None:
  src.tasks.register_tasks()
  train_cfg = load_env_cfg("Unitree-Go2-Blind-Crawl", play=False)
  play_cfg = load_env_cfg("Unitree-Go2-Blind-Crawl", play=True)
  rl_cfg = load_rl_cfg("Unitree-Go2-Blind-Crawl")
  assert train_cfg.scene.terrain is not None
  assert play_cfg.scene.terrain is not None
  assert rl_cfg.experiment_name == "go2_blind_parkour"

  validate_blind_actor_config(train_cfg)
  validate_blind_actor_config(play_cfg)

  actor_obs = train_cfg.observations["actor"]
  critic_obs = train_cfg.observations["critic"]
  assert "crawl_privileged_state" not in actor_obs.terms
  assert "crawl_privileged_state" in critic_obs.terms

  leaked = deepcopy(train_cfg)
  leaked.observations["actor"].terms["crawl_privileged_state"] = ObservationTermCfg(
    func=crawl_privileged_state,
    params={"command_name": "twist"},
  )
  with pytest.raises(RuntimeError, match="unapproved sensor/function"):
    validate_blind_actor_config(leaked)


def test_crawl_compiled_raycasts_beams_command_and_mdp_helpers() -> None:
  clearances = [0.30, 0.26]
  cfg = unitree_go2_blind_crawl_env_cfg(
    play=True,
    eval_clearances_m=clearances,
    seed=42,
  )
  cfg.scene.num_envs = 2
  validate_blind_actor_config(cfg)

  env = ManagerBasedRlEnv(cfg, device="cpu")
  try:
    ray_checks = verify_compiled_crawl_raycasts(env, clearances)
    assert len(ray_checks) == 2
    assert all(abs(item["ray_floor_height_m"]) < 1e-4 for item in ray_checks)
    assert math.isclose(ray_checks[0]["ray_ceiling_clearance_m"], 0.30, abs_tol=1e-4)
    assert math.isclose(ray_checks[1]["ray_ceiling_clearance_m"], 0.26, abs_tol=1e-4)

    mj_model = env.sim.mj_model
    beam_geoms = [
      gid
      for gid in range(mj_model.ngeom)
      if (mj_model.geom(gid).name or "").startswith(CRAWL_BEAM_GEOM_PREFIX)
    ]
    assert len(beam_geoms) >= 2
    for gid in beam_geoms:
      assert int(mj_model.geom_group[gid]) == 1
      assert int(mj_model.geom_contype[gid]) == 1
      assert int(mj_model.geom_conaffinity[gid]) == 1

    terrain = env.scene.terrain
    assert terrain is not None and terrain.terrain_origins is not None
    cols = torch.tensor([0, 1], dtype=torch.long)
    terrain.terrain_levels[:] = 0
    terrain.terrain_types[:] = cols
    terrain.env_origins[:] = terrain.terrain_origins[0, cols]

    obs, _ = env.reset()
    assert obs["actor"].shape == (2, 24, 47)
    assert "critic" in obs and obs["critic"].shape[1] >= 4

    cmd = env.command_manager.get_term("twist")
    assert isinstance(cmd, CommandCrawlCommand)
    cmd._refresh_env_crawl_cache(torch.tensor([0, 1], dtype=torch.long))
    assert math.isclose(float(cmd.crouch_depth_m[0].item()), 0.10, abs_tol=1e-4)
    assert math.isclose(float(cmd.crouch_depth_m[1].item()), 0.14, abs_tol=1e-4)

    # First compute after reset clears _just_reset so active pose transitions take effect.
    cmd.compute(0.02)

    robot = env.scene["robot"]
    base_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)

    # 1) Well before tunnel: crouch_active is False and command[:, 1] == 0.
    pre_pos = torch.stack(
      [
        cmd.tunnel_start_x_w - cmd.pre_crouch_lead_m - 0.50,
        terrain.env_origins[:, 1],
        cmd.deck_z_w + 0.32,
      ],
      dim=-1,
    )
    robot.write_root_link_pose_to_sim(torch.cat([pre_pos, base_quat], dim=-1))
    env.sim.forward()
    cmd.compute(0.02)
    assert not bool(cmd.crouch_active.any().item())
    assert torch.allclose(cmd.command[:, 1], torch.zeros(2))

    # 2) Inside crouch window: crouch_active is True and command[:, 1] matches crouch_depth_m.
    mid_pos = torch.stack(
      [
        0.5 * (cmd.tunnel_start_x_w + cmd.tunnel_end_x_w),
        terrain.env_origins[:, 1],
        cmd.deck_z_w + 0.19,
      ],
      dim=-1,
    )
    robot.write_root_link_pose_to_sim(torch.cat([mid_pos, base_quat], dim=-1))
    env.sim.forward()
    cmd.compute(0.02)
    assert bool(cmd.crouch_active.all().item())
    assert bool(cmd.ever_entered_crawl.all().item())
    assert torch.allclose(cmd.command[:, 1], cmd.crouch_depth_m)

    priv_mid = crawl_privileged_state(env, command_name="twist")
    assert priv_mid.shape == (2, 4)
    assert torch.allclose(priv_mid[:, 1], torch.tensor([0.30, 0.26]), atol=1e-3)

    # 3) Past post-crouch tail & exit margin at standing height: crouch clears, exited True.
    post_pos = torch.stack(
      [
        cmd.tunnel_end_x_w + cmd.cfg.post_crouch_tail_m + 0.25,
        terrain.env_origins[:, 1],
        cmd.deck_z_w + 0.32,
      ],
      dim=-1,
    )
    robot.write_root_link_pose_to_sim(torch.cat([post_pos, base_quat], dim=-1))
    env.sim.forward()
    cmd.compute(0.02)
    assert not bool(cmd.crouch_active.any().item())
    assert torch.allclose(cmd.command[:, 1], torch.zeros(2))
    assert bool(cmd.ever_exited_tunnel.all().item())

    # Termination helpers: nominal inside corridor -> False; lateral exit -> True.
    assert not bool(out_of_crawl_corridor(env, command_name="twist").any().item())
    oob_pos = post_pos.clone()
    oob_pos[0, 1] = terrain.env_origins[0, 1] + cmd.deck_half_y[0] + 0.40
    robot.write_root_link_pose_to_sim(torch.cat([oob_pos, base_quat], dim=-1))
    env.sim.forward()
    oob = out_of_crawl_corridor(env, command_name="twist")
    assert bool(oob[0].item()) and not bool(oob[1].item())

    cmd.completed[0] = False
    cmd.ever_exited_tunnel[0] = False
    cmd.completed[1] = True
    cmd.standup_hold_s[1] = 2.0
    timeout = crawl_completed_timeout(env, command_name="twist", runout_hold_s=1.50)
    assert not bool(timeout[0].item()) and bool(timeout[1].item())
  finally:
    env.close()


def test_crawl_curriculum_slice_safe_and_warm_start_from_70(tmp_path: Path) -> None:
  cfg = unitree_go2_blind_crawl_env_cfg(play=False, num_rows=4, num_cols=2, seed=42)
  cfg.scene.num_envs = 2
  env = ManagerBasedRlEnv(cfg, device="cpu")
  try:
    env.reset()
    terrain = env.scene.terrain
    assert terrain is not None
    cmd = env.command_manager.get_term("twist")
    assert isinstance(cmd, CommandCrawlCommand)

    env.common_step_counter = 0
    stats0 = crawl_terrain_levels(env, slice(None), command_name="twist")
    assert set(stats0) == {"mean_level", "max_level", "mean_clearance_m"}

    env.common_step_counter = 10
    terrain.terrain_levels[:] = torch.tensor([1, 2], dtype=torch.long)
    cmd.completed[:] = torch.tensor([True, False])
    cmd.ever_exited_tunnel[:] = torch.tensor([True, False])
    cmd.max_progress_x[:] = torch.tensor([6.0, 0.5])
    stats1 = crawl_terrain_levels(
      env, torch.tensor([0, 1], dtype=torch.long), command_name="twist", replay_prob=0.0
    )
    assert int(terrain.terrain_levels[0].item()) == 2
    assert int(terrain.terrain_levels[1].item()) == 1
    assert float(stats1["max_level"].item()) >= 1.0
  finally:
    env.close()

  if not STAGING_7_0_CKPT.exists():
    pytest.skip(f"Missing staging checkpoint: {STAGING_7_0_CKPT}")

  src.tasks.register_tasks()
  warm_cfg = unitree_go2_blind_crawl_env_cfg(play=False, num_rows=2, num_cols=2, seed=42)
  warm_cfg.scene.num_envs = 2
  rl_cfg = load_rl_cfg("Unitree-Go2-Blind-Crawl")
  rl_cfg.logger = "tensorboard"
  warm_env = ManagerBasedRlEnv(warm_cfg, device="cpu")
  vec_env = RslRlVecEnvWrapper(warm_env, clip_actions=rl_cfg.clip_actions)
  try:
    runner = VelocityOnPolicyRunner(vec_env, asdict(rl_cfg), str(tmp_path / "warm"), "cpu")
    runner.load_warm_start(str(STAGING_7_0_CKPT), load_critic=False, map_location="cpu")
    assert runner.current_learning_iteration == 0
  finally:
    vec_env.close()


def test_proprioceptive_crawl_takeover_controller_and_trace_evaluator() -> None:
  ctrl = ProprioceptiveCrawlTakeoverController(
    2,
    device="cpu",
    cfg=CrawlTakeoverControllerConfig(
      step_dt=0.02,
      handover_window_s=0.10,
      min_crawl_time_s=0.10,
      confirm_steps=3,
    ),
  )
  grav = torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]])
  ang_vel = torch.zeros(2, 3)
  a4 = torch.ones(2, 12)
  a0 = torch.full((2, 12), 2.0)

  # Env 0 enters tunnel with low knees; Env 1 never enters tunnel.
  aux_crouch = torch.zeros(2, 16)
  aux_crouch[:, 0:4] = 1.0
  aux_crouch[0, 8:12] = 0.15
  aux_crouch[1, 8:12] = 0.50

  # While crouch_active=True on Env 0, handover must stay latched in MODE_CRAWL.
  for _ in range(8):
    out = ctrl.step(
      projected_gravity_b=grav,
      base_ang_vel_b=ang_vel,
      pred_aux_state=aux_crouch,
      a_skill4=a4,
      a_skill0=a0,
      crouch_active=torch.tensor([True, False]),
    )
    assert torch.all(ctrl.mode == MODE_CRAWL)
    assert torch.allclose(out, a4)

  # After crouch_active flips False, knees are STILL crouched (< 0.33) -> still blocked.
  for _ in range(5):
    ctrl.step(
      projected_gravity_b=grav,
      base_ang_vel_b=ang_vel,
      pred_aux_state=aux_crouch,
      a_skill4=a4,
      a_skill0=a0,
      crouch_active=torch.tensor([False, False]),
    )
    assert int(ctrl.mode[0].item()) == MODE_CRAWL
    assert int(ctrl.mode[1].item()) == MODE_CRAWL

  # Now knees stand up >= 0.33 and posture settles flat: Env 0 blends -> Skill #0;
  # Env 1 stays MODE_CRAWL because require_crawl_event=True and it never crawled.
  aux_stand = torch.zeros(2, 16)
  aux_stand[:, 0:4] = 1.0
  aux_stand[:, 8:12] = 0.50
  modes_env0: list[int] = []
  for _ in range(10):
    out = ctrl.step(
      projected_gravity_b=grav,
      base_ang_vel_b=ang_vel,
      pred_aux_state=aux_stand,
      a_skill4=a4,
      a_skill0=a0,
      crouch_active=torch.tensor([False, False]),
    )
    modes_env0.append(int(ctrl.mode[0].item()))
    assert int(ctrl.mode[1].item()) == MODE_CRAWL
  assert MODE_BLENDING in modes_env0
  assert modes_env0[-1] == MODE_SKILL0_ACTIVE
  assert torch.allclose(out[0], a0[0])

  accept = Stage1CrawlAcceptanceConfig(clearances_m=(0.30, 0.26), step_dt=0.02)
  pass_trace = _make_crawl_trace()
  verdict_ok = evaluate_stage1_crawl_trace(pass_trace, accept)
  assert verdict_ok["passed"] and verdict_ok["exited_and_stood"]

  no_exit_trace = _make_crawl_trace()
  no_exit_trace["root_x_m"] = np.full(280, 1.8)
  v_no_exit = evaluate_stage1_crawl_trace(no_exit_trace, accept)
  assert "never_exited_and_stood" in v_no_exit["failures"]

  premature_trace = _make_crawl_trace()
  premature_trace["mode"][20:29] = MODE_BLENDING
  premature_trace["mode"][29:] = MODE_SKILL0_ACTIVE
  v_prem = evaluate_stage1_crawl_trace(premature_trace, accept)
  assert "premature_handover" in v_prem["failures"]

  slow_blend_trace = _make_crawl_trace()
  slow_blend_trace["mode"][110:125] = MODE_BLENDING
  slow_blend_trace["mode"][125:] = MODE_SKILL0_ACTIVE
  v_slow = evaluate_stage1_crawl_trace(slow_blend_trace, accept)
  assert "handover_window_exceeded" in v_slow["failures"]

  upper_hit_trace = _make_crawl_trace()
  upper_hit_trace["upper_contact_n"][60] = 2.5
  v_hit = evaluate_stage1_crawl_trace(upper_hit_trace, accept)
  assert "upper_contact" in v_hit["failures"]

  oob_trace = _make_crawl_trace()
  oob_trace["root_y_m"][90] = 2.5
  v_oob = evaluate_stage1_crawl_trace(oob_trace, accept)
  assert "corridor_exit" in v_oob["failures"]

  summary = summarize_stage1_crawl_trials([verdict_ok, v_hit], accept)
  assert summary["total"] == 2 and summary["passed_count"] == 1

  # Pure-proprioceptive fallback (crouch_active=None) arms on low knee_height_scaled
  # and hands over once knee_height_scaled recovers above threshold.
  ctrl_blind = ProprioceptiveCrawlTakeoverController(
    1,
    device="cpu",
    cfg=CrawlTakeoverControllerConfig(
      step_dt=0.02,
      handover_window_s=0.10,
      min_crawl_time_s=0.06,
      confirm_steps=2,
    ),
  )
  grav1 = grav[:1]
  ang1 = ang_vel[:1]
  for _ in range(4):
    ctrl_blind.step(
      projected_gravity_b=grav1,
      base_ang_vel_b=ang1,
      pred_aux_state=aux_crouch[:1],
      a_skill4=a4[:1],
      a_skill0=a0[:1],
      crouch_active=None,
    )
    assert int(ctrl_blind.mode[0].item()) == MODE_CRAWL
  assert bool(ctrl_blind.crawl_event_seen[0].item())
  for _ in range(8):
    ctrl_blind.step(
      projected_gravity_b=grav1,
      base_ang_vel_b=ang1,
      pred_aux_state=aux_stand[:1],
      a_skill4=a4[:1],
      a_skill0=a0[:1],
      crouch_active=None,
    )
  assert int(ctrl_blind.mode[0].item()) == MODE_SKILL0_ACTIVE


def test_node224_ctl_and_standalone_eval_skill4_preflight() -> None:
  args = node224_ctl.build_parser().parse_args(
    [
      "start",
      "--job-id",
      "skill4_crawl_v1",
      "--task",
      "Unitree-Go2-Blind-Crawl",
      "--version",
      "him_blind_skill4_v1",
      "--total-iterations",
      "1501",
      "--no-warm-start-load-critic",
    ]
  )
  assert args.cmd == "start"
  assert args.task == "Unitree-Go2-Blind-Crawl"
  assert args.version == "him_blind_skill4_v1"

  skill0_ckpt = REPO_ROOT / "sim2sim/staging/7.1_model_200/model_200.pt"
  if not skill0_ckpt.exists():
    pytest.skip(f"Missing Skill #0 checkpoint: {skill0_ckpt}")

  env_vars = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
  env_vars["CUDA_VISIBLE_DEVICES"] = ""
  proc = subprocess.run(
    [
      sys.executable,
      str(REPO_ROOT / "scripts/eval_skill4_takeover.py"),
      "--skill0-checkpoint",
      str(skill0_ckpt),
      "--skill4-checkpoint",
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
  assert "SKILL4_TAKEOVER_PREFLIGHT_OK" in proc.stdout
