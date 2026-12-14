"""Pure-CPU unit tests for Stage II-A compiled 6-skill blind parkour gauntlet & router."""

from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(REPO_ROOT))

from src.mujoco_warp_runtime import configure_runtime

configure_runtime()

import math
import subprocess

import numpy as np
import pytest
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import list_tasks
import src.tasks
from scripts.eval_stage2a_gauntlet import (
  _make_synthetic_gauntlet_passing_trace,
  run_stage2a_gauntlet_evaluation,
  verify_compiled_gauntlet_raycasts,
)
from scripts.record_gauntlet_video import (
  build_gauntlet_video_env_cfg,
  record_gauntlet_video,
)
from src.experiment_control.blind_training import validate_blind_actor_config
from src.tasks.blind_parkour.env_cfgs import unitree_go2_blind_parkour_gauntlet_env_cfg
from src.tasks.blind_parkour.gauntlet_terrains import GAUNTLET_COURSES
from src.tasks.blind_parkour.router import (
  NUM_SKILLS,
  SKILL_CLIMB,
  SKILL_CRAWL,
  SKILL_DROP,
  SKILL_JUMP,
  SKILL_LOCO,
  SKILL_RECOVER,
  Stage2AGauntletAcceptanceConfig,
  UnifiedBlindParkourRouter,
  UnifiedRouterConfig,
  evaluate_stage2a_gauntlet_trace,
  prepare_expert_actor_hist,
  summarize_stage2a_gauntlet_trials,
)


def _resolve_staging_checkpoints() -> tuple[Path, ...] | None:
  staging = REPO_ROOT / "sim2sim" / "staging"
  folders = (
    ("7.1_model_200", "model_200.pt"),
    ("skill1_model_200", "model_200.pt"),
    ("skill2_model_300", "model_300.pt"),
    ("skill3_model_300", "model_300.pt"),
    ("skill4_model_300", "model_300.pt"),
    ("skill5_model_200", "model_200.pt"),
  )
  resolved: list[Path] = []
  for folder, fname in folders:
    d = staging / folder
    cand = d / fname
    if not cand.is_file() and d.is_dir():
      pts = sorted(d.glob("model_*.pt"))
      if pts:
        cand = pts[0]
    if cand.is_file() and (cand.parent / "params" / "agent.yaml").is_file():
      resolved.append(cand)
  if len(resolved) == NUM_SKILLS:
    return tuple(resolved)

  # Staging dirs for individual skills may omit params/agent.yaml; 7.1/7.0 share the exact 47x24+16D arch.
  for fallback in (
    staging / "7.1_model_200" / "model_200.pt",
    staging / "7.0_model_3000" / "model_3000.pt",
  ):
    if fallback.is_file() and (fallback.parent / "params" / "agent.yaml").is_file():
      return (fallback,) * NUM_SKILLS
  return None


def test_gauntlet_env_registration_and_blind_contract() -> None:
  src.tasks.register_tasks()
  assert "Unitree-Go2-Blind-Parkour-Gauntlet" in list_tasks()
  assert set(GAUNTLET_COURSES.keys()) == {"easy", "hard"}

  cfg = unitree_go2_blind_parkour_gauntlet_env_cfg(play=True)
  validate_blind_actor_config(cfg)
  assert cfg.observations["actor"].history_length == 24
  assert "gauntlet_privileged_state" in cfg.observations["critic"].terms
  assert "gauntlet_privileged_state" not in cfg.observations["actor"].terms
  assert cfg.commands["twist"].crawl_tail_m == pytest.approx(0.35)
  assert cfg.terminations["gauntlet_completed"].params["runout_hold_s"] >= 5.0
  assert cfg.episode_length_s >= 70.0
  for forbidden_term in (
    "fell_over",
    "base_ground_contact",
    "thigh_ground_contact",
    "leg_self_collision",
  ):
    assert forbidden_term not in cfg.terminations

  vcfg = build_gauntlet_video_env_cfg(("easy", "hard"))
  assert vcfg.scene.num_envs == 1
  validate_blind_actor_config(vcfg)
  assert not torch.cuda.is_initialized()


def test_compiled_gauntlet_raycasts_easy_and_hard() -> None:
  src.tasks.register_tasks()
  cfg = unitree_go2_blind_parkour_gauntlet_env_cfg(play=True, courses=("easy", "hard"))
  cfg.scene.num_envs = 2
  env = ManagerBasedRlEnv(cfg, device="cpu")
  try:
    checks = verify_compiled_gauntlet_raycasts(env, ("easy", "hard"))
    assert len(checks) == 2
    assert checks[0]["course"] == "easy"
    assert checks[0]["ray_plat_z_m"] == pytest.approx(0.25, abs=1e-3)
    assert checks[0]["ray_lower_z_m"] == pytest.approx(-0.10, abs=1e-3)
    assert checks[0]["ray_crawl_clearance_m"] == pytest.approx(0.30, abs=1e-3)
    assert checks[0]["beam_geom_group"] == 1
    assert checks[1]["course"] == "hard"
    assert checks[1]["ray_plat_z_m"] == pytest.approx(0.30, abs=1e-3)
    assert checks[1]["ray_lower_z_m"] == pytest.approx(-0.20, abs=1e-3)
    assert checks[1]["ray_crawl_clearance_m"] == pytest.approx(0.26, abs=1e-3)
    assert checks[1]["beam_geom_group"] == 1

    # Verify GauntletCommand lane centering steers negative yaw_cmd when shifted +Y from origin.
    env.reset()
    cmd = env.command_manager.get_term("twist")
    robot = env.scene["robot"]
    terrain = env.scene.terrain
    assert terrain is not None and terrain.env_origins is not None
    cmd.ever_stood_up[:] = True
    save_pose = robot.data.root_link_pose_w.clone()
    shifted = save_pose.clone()
    shifted[:, 1] = terrain.env_origins[:, 1] + 0.50
    shifted[:, 3:7] = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    robot.write_root_link_pose_to_sim(shifted)
    env.sim.forward()
    cmd._update_command_vector()
    assert bool((cmd.command[:, 2] < -0.05).all())
    robot.write_root_link_pose_to_sim(save_pose)
    env.sim.forward()
  finally:
    env.close()
  assert not torch.cuda.is_initialized()


def test_prepare_expert_actor_hist_command_channel_isolation() -> None:
  base = torch.randn(3, 24, 47)
  base[:, :, 7] = 0.0
  j_hist = torch.full((3, 24), 0.60)
  c_hist = torch.full((3, 24), 0.14)

  for sid in (SKILL_LOCO, SKILL_CLIMB, SKILL_DROP, SKILL_RECOVER):
    out = prepare_expert_actor_hist(base, skill_id=sid, jump_cmd_hist=j_hist, crawl_cmd_hist=c_hist)
    assert torch.equal(out, base)

  out_j = prepare_expert_actor_hist(base, skill_id=SKILL_JUMP, jump_cmd_hist=j_hist, crawl_cmd_hist=c_hist)
  assert torch.allclose(out_j[:, :, 7], j_hist)
  assert torch.equal(out_j[:, :, :7], base[:, :, :7])
  assert torch.equal(out_j[:, :, 8:], base[:, :, 8:])

  out_c = prepare_expert_actor_hist(base, skill_id=SKILL_CRAWL, jump_cmd_hist=j_hist, crawl_cmd_hist=c_hist)
  assert torch.allclose(out_c[:, :, 7], c_hist)
  assert torch.equal(out_c[:, :, :7], base[:, :, :7])
  assert torch.equal(out_c[:, :, 8:], base[:, :, 8:])
  assert not torch.cuda.is_initialized()


def test_router_state_machine_full_chain_and_emergency_fall() -> None:
  cfg = UnifiedRouterConfig(step_dt=0.02, handover_window_s=0.20, reentry_cooldown_s=0.60)
  router = UnifiedBlindParkourRouter(1, device="cpu", cfg=cfg)
  actions_by_skill = torch.arange(NUM_SKILLS, dtype=torch.float32).view(1, NUM_SKILLS, 1).expand(1, NUM_SKILLS, 12).clone()

  def _obs(
    *,
    upright_z: float = 0.995,
    pitch_deg: float = 0.0,
    ang_vel_xy: float = 0.05,
    cmd_vx: float = 0.55,
    pred_vx: float = 0.55,
    contacts: float = 4.0,
    foot_h: float = 0.10,
    knee_h: float = 0.38,
    slope_fwd: float = 0.0,
    step_prot: float = 0.0,
    jump_trig: bool = False,
    crawl_trig: bool = False,
  ) -> torch.Tensor:
    pitch_rad = math.radians(pitch_deg)
    sin_p = math.sin(pitch_rad)
    pz = -float(upright_z)
    # Positive pitch_deg denotes nose UP -> negative projected_gravity_b[0].
    px = -sin_p * max(abs(pz), 1e-4) / max(math.cos(pitch_rad), 1e-4)
    py_sq = max(0.0, 1.0 - min(1.0, px * px + pz * pz))
    proj_g = torch.tensor([[px, math.sqrt(py_sq), pz]], dtype=torch.float32)
    ang_v = torch.tensor([[ang_vel_xy, 0.0, 0.0]], dtype=torch.float32)
    aux = torch.zeros((1, 16), dtype=torch.float32)
    n_c = int(round(contacts))
    aux[0, :n_c] = 1.0
    aux[0, 4:8] = foot_h
    aux[0, 8:12] = knee_h
    aux[0, 12] = slope_fwd
    aux[0, 15] = step_prot
    return router.step(
      projected_gravity_b=proj_g,
      base_ang_vel_b=ang_v,
      cmd_vx=torch.tensor([cmd_vx]),
      pred_vel_b=torch.tensor([[pred_vx, 0.0, 0.0]]),
      pred_aux_state=aux,
      jump_trigger_active=torch.tensor([jump_trig]),
      crawl_trigger_active=torch.tensor([crawl_trig]),
      actions_by_skill=actions_by_skill,
    )

  # 1. Spawn inverted (180 deg) -> immediate Skill #5 without waiting.
  act0 = _obs(upright_z=-0.99, knee_h=0.20, cmd_vx=0.0, pred_vx=0.0)
  assert int(router.active_skill[0]) == SKILL_RECOVER
  assert torch.allclose(act0, actions_by_skill[:, SKILL_RECOVER])

  # Recover upright past recover_min_time_s (0.50s = 25 steps) + 10 confirm steps -> blends to #0 in 10 steps.
  for _ in range(45):
    _obs(upright_z=0.995, knee_h=0.38, cmd_vx=0.55, pred_vx=0.55)
  assert int(router.active_skill[0]) == SKILL_LOCO
  assert not bool(router.blending[0])

  # Pass reentry cooldown (> 0.60s = 30 steps) on flat.
  for _ in range(32):
    _obs()
  assert int(router.active_skill[0]) == SKILL_LOCO

  # 2. Autonomous wall stall -> Skill #1 Climb.
  for _ in range(5):
    _obs(cmd_vx=0.55, pred_vx=0.05, step_prot=0.30, slope_fwd=0.25, pitch_deg=12.0)
  assert int(router.active_skill[0]) == SKILL_CLIMB
  # Blend completes in <= 10 steps (0.20 s) and respects smooth blend bounds.
  blend_steps = 0
  while bool(router.blending[0]):
    a = _obs(pitch_deg=12.0, slope_fwd=0.25, step_prot=0.40)
    assert float(a[0, 0]) <= float(SKILL_CLIMB) + 1e-5
    blend_steps += 1
  assert 1 <= blend_steps <= 10

  # Climb peak seen + settled past climb_min_time_s (1.0s) + confirm -> back to #0.
  for _ in range(60):
    _obs(pitch_deg=15.0 if _ < 5 else 2.0, slope_fwd=0.30 if _ < 5 else 0.05, step_prot=0.42 if _ < 5 else 0.05)
  assert int(router.active_skill[0]) == SKILL_LOCO
  for _ in range(32):
    _obs()

  # 3. Autonomous cliff unweight -> Skill #2 Drop.
  for _ in range(15):
    _obs(contacts=1.0, foot_h=0.52, pitch_deg=-12.0)
  assert int(router.active_skill[0]) == SKILL_DROP
  for _ in range(70):
    _obs(contacts=0.0 if _ < 12 else 4.0, foot_h=0.55 if _ < 12 else 0.10, pitch_deg=-15.0 if _ < 12 else 1.0)
  assert int(router.active_skill[0]) == SKILL_LOCO
  for _ in range(32):
    _obs()

  # 4. Jump trigger -> Skill #3 Jump (fast 3-step 0.06s ballistic entry blend) -> exit to #0 (10-step blend).
  _obs(jump_trig=True, cmd_vx=0.95, pred_vx=0.95)
  assert int(router.active_skill[0]) == SKILL_JUMP
  assert bool(router.blending[0])
  assert float(router.blend_alpha[0]) == pytest.approx(1.0 / 3.0, abs=1e-5)
  _obs(jump_trig=True, cmd_vx=0.95, pred_vx=0.95)
  assert bool(router.blending[0])
  assert float(router.blend_alpha[0]) == pytest.approx(2.0 / 3.0, abs=1e-5)
  _obs(jump_trig=True, cmd_vx=0.95, pred_vx=0.95)
  assert not bool(router.blending[0])
  assert float(router.blend_alpha[0]) == pytest.approx(1.0, abs=1e-5)
  for _ in range(9):
    _obs(jump_trig=True, cmd_vx=0.95, pred_vx=0.95)
  assert int(router.active_skill[0]) == SKILL_JUMP
  for _ in range(25):
    _obs(jump_trig=False, contacts=0.0 if _ < 10 else 4.0, foot_h=0.55 if _ < 10 else 0.10)
  _obs(jump_trig=False, contacts=4.0, foot_h=0.10)
  exit_blend = 0
  while bool(router.blending[0]):
    _obs(jump_trig=False, contacts=4.0, foot_h=0.10)
    exit_blend += 1
    if exit_blend > 20:
      break
  for _ in range(20):
    _obs(jump_trig=False, contacts=4.0, foot_h=0.10)
  assert int(router.active_skill[0]) == SKILL_LOCO
  assert not bool(router.blending[0])
  for _ in range(32):
    _obs()

  # 5. Crawl trigger -> Skill #4 Crawl -> crouch seen -> exit to #0.
  for _ in range(12):
    _obs(crawl_trig=True, knee_h=0.24)
  assert int(router.active_skill[0]) == SKILL_CRAWL
  for _ in range(55):
    _obs(crawl_trig=(_ < 5), knee_h=0.24 if _ < 5 else 0.38)
  assert int(router.active_skill[0]) == SKILL_LOCO

  # 6. Mid-run transient/steep pitch (upright_z=0.25) stays in Loco; sustained capsize (<=0.18 x 6) triggers #5.
  for _ in range(6):
    _obs(upright_z=0.25, knee_h=0.20)
  assert int(router.active_skill[0]) != SKILL_RECOVER
  for _ in range(6):
    _obs(upright_z=0.15, knee_h=0.20)
  assert int(router.active_skill[0]) == SKILL_RECOVER
  assert bool(router.fall_event_seen[0])
  assert not torch.cuda.is_initialized()


def test_router_three_proprioceptive_guards() -> None:
  cfg = UnifiedRouterConfig(step_dt=0.02, handover_window_s=0.20, reentry_cooldown_s=0.60)
  actions_by_skill = torch.arange(NUM_SKILLS, dtype=torch.float32).view(1, NUM_SKILLS, 1).expand(1, NUM_SKILLS, 12).clone()

  def _step_router(
    router: UnifiedBlindParkourRouter,
    *,
    upright_z: float = 0.995,
    pitch_deg: float = 0.0,
    cmd_vx: float = 0.55,
    pred_vx: float = 0.55,
    contacts: float = 4.0,
    foot_h: float = 0.10,
    slope_fwd: float = 0.0,
    step_prot: float = 0.0,
    jump_trig: bool = False,
  ) -> None:
    pitch_rad = math.radians(pitch_deg)
    sin_p = math.sin(pitch_rad)
    pz = -float(upright_z)
    px = -sin_p * max(abs(pz), 1e-4) / max(math.cos(pitch_rad), 1e-4)
    py_sq = max(0.0, 1.0 - min(1.0, px * px + pz * pz))
    proj_g = torch.tensor([[px, math.sqrt(py_sq), pz]], dtype=torch.float32)
    ang_v = torch.tensor([[0.05, 0.0, 0.0]], dtype=torch.float32)
    aux = torch.zeros((1, 16), dtype=torch.float32)
    aux[0, : int(round(contacts))] = 1.0
    aux[0, 4:8] = foot_h
    aux[0, 8:12] = 0.38
    aux[0, 12] = slope_fwd
    aux[0, 15] = step_prot
    router.step(
      projected_gravity_b=proj_g,
      base_ang_vel_b=ang_v,
      cmd_vx=torch.tensor([cmd_vx]),
      pred_vel_b=torch.tensor([[pred_vx, 0.0, 0.0]]),
      pred_aux_state=aux,
      jump_trigger_active=torch.tensor([jump_trig]),
      crawl_trigger_active=torch.tensor([False]),
      actions_by_skill=actions_by_skill,
    )

  # 1. Guard 1: Upward wall foot lift never misfires 0 -> 2 (DROP); enters 1 (CLIMB) when stalled.
  r1 = UnifiedBlindParkourRouter(1, device="cpu", cfg=cfg)
  _step_router(r1)  # initialize on flat
  for _ in range(8):
    _step_router(r1, contacts=1.0, foot_h=0.52, pitch_deg=5.0, cmd_vx=0.55, pred_vx=0.10)
    assert int(r1.active_skill[0]) != SKILL_DROP
  assert int(r1.active_skill[0]) == SKILL_CLIMB

  # 2. Guard 2: Steep 75-deg pitch (upright_z=0.25) in Skill #2 DROP does not hijack into Skill #5;
  #    sustained capsize (upright_z=0.15 x 6 steps) triggers Skill #5.
  r2 = UnifiedBlindParkourRouter(1, device="cpu", cfg=cfg)
  _step_router(r2)
  for _ in range(3):
    _step_router(r2, contacts=1.0, foot_h=0.52, pitch_deg=-12.0)
  assert int(r2.active_skill[0]) == SKILL_DROP
  for _ in range(8):
    _step_router(r2, upright_z=0.25, pitch_deg=-12.0)
  assert int(r2.active_skill[0]) == SKILL_DROP
  for _ in range(6):
    _step_router(r2, upright_z=0.15)
  assert int(r2.active_skill[0]) == SKILL_RECOVER

  # 3. Guard 3: Fast run-up acceleration (cmd_vx=0.95, pred_vx=0.69, pitch=10) & flat trot stay in LOCO;
  #    6 steps of frontal bumper stall enters CLIMB.
  r3 = UnifiedBlindParkourRouter(1, device="cpu", cfg=cfg)
  _step_router(r3)
  for _ in range(10):
    _step_router(r3, cmd_vx=0.95, pred_vx=0.69, pitch_deg=10.0)
    assert int(r3.active_skill[0]) == SKILL_LOCO
  for _ in range(15):
    _step_router(r3, cmd_vx=0.55, pred_vx=0.45)
  assert int(r3.active_skill[0]) == SKILL_LOCO
  for i in range(5):
    _step_router(r3, cmd_vx=0.55, pred_vx=0.28, step_prot=0.0, slope_fwd=0.0, pitch_deg=0.0)
    assert int(r3.active_skill[0]) == SKILL_LOCO, f"Triggered prematurely at step {i}"
  _step_router(r3, cmd_vx=0.55, pred_vx=0.28, step_prot=0.0, slope_fwd=0.0, pitch_deg=0.0)
  assert int(r3.active_skill[0]) == SKILL_CLIMB

  # 4. Asymmetric fast ballistic entry blend (3 steps = 0.06s: 1/3 -> 2/3 -> 1.0) vs full 10-step exit blend.
  r4 = UnifiedBlindParkourRouter(1, device="cpu", cfg=cfg)
  _step_router(r4)
  _step_router(r4, jump_trig=True, cmd_vx=0.95, pred_vx=0.95)
  assert int(r4.active_skill[0]) == SKILL_JUMP and bool(r4.blending[0])
  assert float(r4.blend_alpha[0]) == pytest.approx(1.0 / 3.0, abs=1e-5)
  _step_router(r4, jump_trig=True, cmd_vx=0.95, pred_vx=0.95)
  assert bool(r4.blending[0])  # blend_step_counter == 2 < 3
  assert float(r4.blend_alpha[0]) == pytest.approx(2.0 / 3.0, abs=1e-5)
  _step_router(r4, jump_trig=True, cmd_vx=0.95, pred_vx=0.95)
  assert not bool(r4.blending[0])  # blend_step_counter == 3 -> done in 0.06s
  assert float(r4.blend_alpha[0]) == pytest.approx(1.0, abs=1e-5)
  for _ in range(42):
    _step_router(r4, jump_trig=False, contacts=4.0, foot_h=0.10)
    if int(r4.active_skill[0]) == SKILL_LOCO:
      break
  assert int(r4.active_skill[0]) == SKILL_LOCO
  assert int(r4.blend_total_steps[0]) == 10

  # Guard 4: Drop cue ignores low-speed climb-wall unweighting (pred_vx < 0.45) and triggers in 1 step at cliff.
  r5 = UnifiedBlindParkourRouter(1, device="cpu", cfg=cfg)
  _step_router(r5)
  for _ in range(4):
    _step_router(r5, pred_vx=0.36, contacts=1.0, foot_h=0.32, pitch_deg=-6.0)
    assert int(r5.active_skill[0]) == SKILL_LOCO
  _step_router(r5, pred_vx=0.55, contacts=1.0, foot_h=0.28, pitch_deg=-6.0)
  assert int(r5.active_skill[0]) == SKILL_DROP
  assert bool(r5.blending[0])
  assert float(r5.blend_alpha[0]) == pytest.approx(1.0 / 3.0, abs=1e-5)
  _step_router(r5, pred_vx=0.55, contacts=1.0, foot_h=0.35, pitch_deg=-10.0)
  assert float(r5.blend_alpha[0]) == pytest.approx(2.0 / 3.0, abs=1e-5)
  _step_router(r5, pred_vx=0.55, contacts=0.0, foot_h=0.45, pitch_deg=-14.0)
  assert not bool(r5.blending[0])
  assert float(r5.blend_alpha[0]) == pytest.approx(1.0, abs=1e-5)
  assert not torch.cuda.is_initialized()


def test_evaluate_stage2a_gauntlet_trace_pass_and_failures() -> None:
  cfg = Stage2AGauntletAcceptanceConfig(courses=("easy", "hard"), step_dt=0.02)
  base = _make_synthetic_gauntlet_passing_trace(dt=0.02)
  v_ok = evaluate_stage2a_gauntlet_trace(base, cfg)
  assert v_ok["passed"] is True
  assert v_ok["failures"] == []
  assert all(
    v_ok[k] is True
    for k in ("recovered_upright", "climbed_platform", "dropped_to_lower", "cleared_gap", "crawled_and_stood")
  )
  summary = summarize_stage2a_gauntlet_trials([v_ok], cfg)
  assert summary["passes_gate"] is True

  # Corridor exit failure.
  bad_corr = {**base, "root_y_m": np.full_like(base["root_y_m"], 2.5)}
  assert "corridor_exit" in evaluate_stage2a_gauntlet_trace(bad_corr, cfg)["failures"]

  # Failed platform climb (stays at z=0.10 forever past plat_x).
  bad_climb = {**base, "root_z_m": np.where(base["root_x_m"] >= 4.0, 0.10, base["root_z_m"])}
  assert "failed_platform_climb" in evaluate_stage2a_gauntlet_trace(bad_climb, cfg)["failures"]

  # Failed gap jump (never reaches gap_end_x).
  bad_gap = {**base, "root_x_m": np.minimum(base["root_x_m"], 14.8)}
  assert "failed_gap_jump" in evaluate_stage2a_gauntlet_trace(bad_gap, cfg)["failures"]

  # Failed tunnel crawl standup (never stands up past tunnel_end_x).
  bad_crawl = {**base, "root_z_m": np.where(base["root_x_m"] >= 19.0, -0.05, base["root_z_m"])}
  assert "failed_tunnel_crawl" in evaluate_stage2a_gauntlet_trace(bad_crawl, cfg)["failures"]

  # Insufficient final steady horizon (exited tunnel at step ~2058, cut off at 2150 < 150 steady steps).
  short = {k: (v[:2150] if isinstance(v, np.ndarray) else v) for k, v in base.items()}
  assert "insufficient_final_steady_horizon" in evaluate_stage2a_gauntlet_trace(short, cfg)["failures"]

  # Upper body contact during final steady runout.
  bad_upper = {**base, "upper_contact_n": base["upper_contact_n"].copy()}
  bad_upper["upper_contact_n"][2070] = 5.0
  assert "upper_contact_during_final_steady" in evaluate_stage2a_gauntlet_trace(bad_upper, cfg)["failures"]

  # Reverted skill during final steady runout.
  bad_rev = {**base, "skill_id": base["skill_id"].copy()}
  bad_rev["skill_id"][2070] = SKILL_CRAWL
  assert "mode_reverted_during_final_steady" in evaluate_stage2a_gauntlet_trace(bad_rev, cfg)["failures"]
  assert not torch.cuda.is_initialized()


def test_stage2a_cpu_preflight_and_cli_help() -> None:
  clean_env = {"PATH": subprocess.os.environ.get("PATH", ""), "CUDA_VISIBLE_DEVICES": ""}
  for script_rel in ("scripts/eval_stage2a_gauntlet.py", "scripts/record_gauntlet_video.py"):
    proc = subprocess.run(
      [sys.executable, script_rel, "--help"],
      cwd=str(REPO_ROOT),
      env=clean_env,
      capture_output=True,
      text=True,
      check=False,
    )
    assert proc.returncode == 0, f"{script_rel} failed: {proc.stderr}"

  ckpts = _resolve_staging_checkpoints()
  if ckpts is None:
    pytest.skip("Missing local sim2sim/staging skill checkpoints for CPU preflight")

  eval_res = run_stage2a_gauntlet_evaluation(
    skill_checkpoints=ckpts,
    courses=("easy", "hard"),
    trials_per_course=1,
    device="cpu",
    preflight=True,
  )
  assert eval_res["preflight"] is True
  assert len(eval_res["raycast_checks"]) == 2
  assert eval_res["synthetic_pass_check"]["passed"] is True

  vid_res = record_gauntlet_video(
    skill_checkpoints=ckpts,
    courses=("easy", "hard"),
    device="cpu",
    preflight=True,
  )
  assert vid_res["preflight"] is True
  assert vid_res["frames_written"] == 0
  assert len(vid_res["raycast_checks"]) == 2
  assert len(vid_res["segments"]) == 2
  assert not torch.cuda.is_initialized()
