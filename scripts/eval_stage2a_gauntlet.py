"""Evaluate Stage II-A pure-proprioceptive 6-skill chained parkour gauntlet."""

from __future__ import annotations

from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(_REPO_ROOT))

from src.mujoco_warp_runtime import configure_runtime

configure_runtime()

import argparse
import json
import math
from typing import Any, Sequence

import mujoco
import numpy as np
from tensordict import TensorDict
import torch

from mjlab.envs import ManagerBasedRlEnv
import src.tasks
from src.benchmarks.blind_loco.policy import load_policy
from src.experiment_control.blind_training import validate_blind_actor_config
from src.tasks.blind_parkour.env_cfgs import unitree_go2_blind_parkour_gauntlet_env_cfg
from src.tasks.blind_parkour.gauntlet_mdp import GauntletCommand
from src.tasks.blind_parkour.gauntlet_terrains import resolve_gauntlet_courses
from src.tasks.blind_parkour.router import (
  NUM_SKILLS,
  SKILL_CLIMB,
  SKILL_CRAWL,
  SKILL_DROP,
  SKILL_JUMP,
  SKILL_LOCO,
  SKILL_NAMES,
  SKILL_RECOVER,
  Stage2AGauntletAcceptanceConfig,
  UnifiedBlindParkourRouter,
  UnifiedRouterConfig,
  evaluate_stage2a_gauntlet_trace,
  prepare_expert_actor_hist,
  summarize_stage2a_gauntlet_trials,
)


def _sensor_max_force_n(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  sensor = env.scene[sensor_name]
  data = sensor.data
  if data.force is not None:
    return torch.linalg.norm(data.force, dim=-1).reshape(env.num_envs, -1).max(dim=-1).values
  if data.force_history is not None:
    return (
      torch.linalg.norm(data.force_history, dim=-1).reshape(env.num_envs, -1).max(dim=-1).values
    )
  assert data.found is not None
  return data.found.reshape(env.num_envs, -1).any(dim=-1).float() * 100.0


def load_gauntlet_experts(
  checkpoint_paths: Sequence[Path],
  *,
  device: str,
) -> tuple[tuple[Any, ...], int, list[dict[str, Any]]]:
  """Load Skills #0..#5 and enforce identical blind actor history and >=16D aux encoder."""
  if len(checkpoint_paths) != NUM_SKILLS:
    raise ValueError(f"Expected {NUM_SKILLS} skill checkpoints (#0..#5), got {len(checkpoint_paths)}")

  actors: list[Any] = []
  metas: list[dict[str, Any]] = []
  hist_len: int | None = None
  for sid, ckpt_path in enumerate(checkpoint_paths):
    actor, h_len, meta = load_policy(ckpt_path, device=device)
    if hist_len is None:
      hist_len = int(h_len)
    elif int(h_len) != hist_len:
      raise ValueError(
        f"History length mismatch at {SKILL_NAMES[sid]}: got {h_len}, expected {hist_len}"
      )
    if getattr(actor.source_encoder, "aux_state_dim", 0) < 16:
      raise ValueError(
        f"{SKILL_NAMES[sid]} source_encoder must expose >=16D predicted aux_state"
      )
    actors.append(actor)
    metas.append(meta)
  assert hist_len is not None
  return tuple(actors), hist_len, metas


def verify_compiled_gauntlet_raycasts(
  env: ManagerBasedRlEnv,
  courses: Sequence[str],
  *,
  tol_m: float = 1e-3,
) -> list[dict[str, Any]]:
  """Audit compiled MjModel gauntlet slabs, gap void, and group=1 crawl beam via ``mj_ray``."""
  resolved = resolve_gauntlet_courses(courses)
  terrain = env.scene.terrain
  assert terrain is not None and terrain.terrain_origins is not None
  cmd = env.command_manager.get_term("twist")
  assert isinstance(cmd, GauntletCommand) and cmd._catalog is not None

  model = env.sim.mj_model
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)

  geomid = np.zeros(1, dtype=np.int32)
  ray_down = np.array([0.0, 0.0, -1.0], dtype=np.float64)
  ray_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
  grp0 = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
  grp_all = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
  origins = terrain.terrain_origins[0].detach().cpu().numpy()

  findings: list[dict[str, Any]] = []
  for col, spec in enumerate(resolved):
    ox, oy, oz = origins[col].tolist()
    plat_x_rel = float(cmd._catalog.plat_x_rel[0, col].item())
    drop_x_rel = float(cmd._catalog.drop_x_rel[0, col].item())
    gap_s_rel = float(cmd._catalog.gap_start_x_rel[0, col].item())
    gap_e_rel = float(cmd._catalog.gap_end_x_rel[0, col].item())
    tun_s_rel = float(cmd._catalog.tunnel_start_x_rel[0, col].item())
    tun_e_rel = float(cmd._catalog.tunnel_end_x_rel[0, col].item())
    lower_z_expected = float(spec.platform_height_m - spec.drop_height_m)

    def _ray_z_rel(x_rel: float, grp: np.ndarray, up: bool = False, z_start_rel: float = 2.0) -> tuple[float, int]:
      p = np.array([ox + x_rel, oy, oz + z_start_rel], dtype=np.float64)
      direction = ray_up if up else ray_down
      d = mujoco.mj_ray(model, data, p, direction, grp, 1, -1, geomid)
      if d < 0:
        return float("nan"), -1
      z_hit = (p[2] + d - oz) if up else (p[2] - d - oz)
      g_grp = int(model.geom_group[int(geomid[0])]) if geomid[0] >= 0 else -1
      return float(z_hit), g_grp

    start_z, _ = _ray_z_rel(0.5, grp0)
    plat_z, _ = _ray_z_rel(0.5 * (plat_x_rel + drop_x_rel), grp0)
    lower_z, _ = _ray_z_rel(0.5 * (drop_x_rel + gap_s_rel), grp0)
    gap_z, _ = _ray_z_rel(0.5 * (gap_s_rel + gap_e_rel), grp0)
    tunnel_floor_z, _ = _ray_z_rel(0.5 * (tun_s_rel + tun_e_rel), grp0)
    ceiling_z, beam_grp = _ray_z_rel(
      0.5 * (tun_s_rel + tun_e_rel),
      grp_all,
      up=True,
      z_start_rel=lower_z_expected + 0.05,
    )
    land_z, _ = _ray_z_rel(tun_e_rel + 1.5, grp0)

    if not np.isfinite(start_z) or abs(start_z - 0.0) > tol_m:
      raise RuntimeError(f"Course {spec.name}: start_z expected 0.0m, got {start_z}")
    if not np.isfinite(plat_z) or abs(plat_z - spec.platform_height_m) > tol_m:
      raise RuntimeError(f"Course {spec.name}: plat_z expected {spec.platform_height_m}m, got {plat_z}")
    if not np.isfinite(lower_z) or abs(lower_z - lower_z_expected) > tol_m:
      raise RuntimeError(f"Course {spec.name}: lower_z expected {lower_z_expected}m, got {lower_z}")
    if np.isfinite(gap_z) and gap_z > (lower_z_expected - 0.5):
      raise RuntimeError(f"Course {spec.name}: gap void missing, hit at {gap_z}m")
    if not np.isfinite(tunnel_floor_z) or abs(tunnel_floor_z - lower_z_expected) > tol_m:
      raise RuntimeError(
        f"Course {spec.name}: tunnel group=0 floor corrupted ({tunnel_floor_z} vs {lower_z_expected})"
      )
    beam_clearance = ceiling_z - lower_z_expected if np.isfinite(ceiling_z) else float("nan")
    if not np.isfinite(beam_clearance) or abs(beam_clearance - spec.crawl_clearance_m) > tol_m:
      raise RuntimeError(
        f"Course {spec.name}: beam clearance expected {spec.crawl_clearance_m}m, got {beam_clearance}"
      )
    if beam_grp != 1:
      raise RuntimeError(f"Course {spec.name}: beam expected geom_group=1, got {beam_grp}")
    if not np.isfinite(land_z) or abs(land_z - lower_z_expected) > tol_m:
      raise RuntimeError(f"Course {spec.name}: land_z expected {lower_z_expected}m, got {land_z}")

    findings.append(
      {
        "col": col,
        "course": spec.name,
        "ray_start_z_m": start_z,
        "ray_plat_z_m": plat_z,
        "ray_lower_z_m": lower_z,
        "ray_gap_z_m": None if not np.isfinite(gap_z) else gap_z,
        "ray_tunnel_floor_z_m": tunnel_floor_z,
        "ray_crawl_clearance_m": beam_clearance,
        "beam_geom_group": beam_grp,
        "ray_land_z_m": land_z,
      }
    )
  return findings


def step_router_with_experts(
  *,
  router: UnifiedBlindParkourRouter,
  actors: Sequence[Any],
  actor_hist: torch.Tensor,
  cmd: GauntletCommand,
  robot: Any,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
  """Run 6 blind experts with isolated `#3/#4` command histories and advance `UnifiedBlindParkourRouter`."""
  if not torch.isfinite(actor_hist).all():
    raise RuntimeError("Non-finite actor observation encountered during rollout")

  n_envs = actor_hist.shape[0]
  router.push_command_channels(
    jump_active=cmd.jump_trigger_active,
    jump_gap_width_m=cmd.jump_gap_width_m,
    crawl_active=cmd.crawl_trigger_active,
    crawl_crouch_depth_m=cmd.crawl_crouch_depth_m,
  )

  actions: list[torch.Tensor] = []
  pred_vels: list[torch.Tensor] = []
  pred_auxs: list[torch.Tensor] = []
  for sid, actor in enumerate(actors):
    hist_i = prepare_expert_actor_hist(
      actor_hist,
      skill_id=sid,
      jump_cmd_hist=router.cmd_hist_jump,
      crawl_cmd_hist=router.cmd_hist_crawl,
    )
    td_i = TensorDict({"actor": hist_i}, batch_size=[n_envs])
    pred_vel_i, _, pred_aux_i = actor.source_encoder.encode_all(hist_i)
    act_i = actor(td_i)
    if not (torch.isfinite(pred_vel_i).all() and torch.isfinite(pred_aux_i).all() and torch.isfinite(act_i).all()):
      raise RuntimeError(f"Non-finite prediction from {SKILL_NAMES[sid]}")
    actions.append(act_i)
    pred_vels.append(pred_vel_i)
    pred_auxs.append(pred_aux_i)

  actions_by_skill = torch.stack(actions, dim=1)
  pred_vel_stack = torch.stack(pred_vels, dim=1)
  pred_aux_stack = torch.stack(pred_auxs, dim=1)

  batch_idx = torch.arange(n_envs, device=actor_hist.device)
  active_pre = router.active_skill
  active_pred_vel = pred_vel_stack[batch_idx, active_pre]
  active_pred_aux = pred_aux_stack[batch_idx, active_pre]

  action = router.step(
    projected_gravity_b=robot.data.projected_gravity_b,
    base_ang_vel_b=robot.data.root_link_ang_vel_b,
    cmd_vx=cmd.command[:, 0],
    pred_vel_b=active_pred_vel,
    pred_aux_state=active_pred_aux,
    jump_trigger_active=cmd.jump_trigger_active,
    crawl_trigger_active=cmd.crawl_trigger_active,
    actions_by_skill=actions_by_skill,
  )
  return action, {
    "skill0_pred_vel": pred_vel_stack[:, SKILL_LOCO],
    "skill0_pred_aux": pred_aux_stack[:, SKILL_LOCO],
    "active_pred_vel": active_pred_vel,
    "active_pred_aux": active_pred_aux,
  }


def _summarize_probe_window(rows: list[dict[str, float]]) -> dict[str, Any]:
  if not rows:
    return {"count": 0}
  out: dict[str, Any] = {"count": len(rows)}
  keys = (
    "pred_vx",
    "cmd_vx",
    "pred_contacts",
    "foot_height_max",
    "knee_height_scaled",
    "slope_fwd",
    "step_protrusion",
    "pitch_deg",
    "upright_z",
  )
  for k in keys:
    vals = np.asarray([r[k] for r in rows], dtype=np.float64)
    out[k] = {
      "min": round(float(np.min(vals)), 4),
      "p50": round(float(np.percentile(vals, 50)), 4),
      "p90": round(float(np.percentile(vals, 90)), 4),
      "max": round(float(np.max(vals)), 4),
    }
  return out


def _make_synthetic_gauntlet_passing_trace(dt: float = 0.02) -> dict[str, Any]:
  """Construct a deterministic 6-skill synthetic trace verifying acceptance evaluator logic."""
  t_steps = 2500
  idx = np.arange(t_steps)
  x = np.linspace(1.5, 25.0, t_steps)
  z = np.full(t_steps, 0.32, dtype=np.float64)
  z[:40] = 0.14
  z[(idx >= 400) & (idx < 900)] = 0.62
  z[(idx >= 1650) & (idx < 1900)] = 0.08
  z[idx >= 1900] = 0.12

  up_z = np.full(t_steps, math.cos(math.radians(4.0)), dtype=np.float64)
  up_z[:25] = -0.95
  up_z[25:45] = np.linspace(-0.95, math.cos(math.radians(4.0)), 20)

  skill_id = np.zeros(t_steps, dtype=np.int64)
  blending = np.zeros(t_steps, dtype=bool)
  skill_id[:40] = SKILL_RECOVER
  blending[40:50] = True
  skill_id[300:400] = SKILL_CLIMB
  blending[400:410] = True
  skill_id[880:940] = SKILL_DROP
  blending[940:950] = True
  skill_id[1350:1430] = SKILL_JUMP
  blending[1430:1440] = True
  skill_id[1650:1900] = SKILL_CRAWL
  blending[1900:1910] = True

  upper_n = np.zeros(t_steps, dtype=np.float64)
  upper_n[:35] = 40.0

  return {
    "course": "hard",
    "init_roll_deg": 180.0,
    "root_x_m": x,
    "root_y_m": np.zeros(t_steps),
    "root_z_m": z,
    "upright_z": up_z,
    "vx_mps": np.where(idx < 50, 0.0, 0.55),
    "cmd_vx_mps": np.where(idx < 50, 0.0, 0.55),
    "upper_contact_n": upper_n,
    "skill_id": skill_id,
    "blending": blending,
    "origin_y_m": 0.0,
    "corridor_half_y_m": 2.0,
    "plat_x_m": 4.5,
    "plat_z_m": 0.30,
    "drop_x_m": 9.5,
    "lower_z_m": -0.20,
    "gap_end_x_m": 15.1,
    "tunnel_end_x_m": 20.5,
    "step_dt": dt,
  }


def run_stage2a_gauntlet_evaluation(
  *,
  skill_checkpoints: Sequence[Path],
  courses: Sequence[str],
  trials_per_course: int,
  device: str,
  preflight: bool,
  probe_triggers: bool = False,
  router_cfg: UnifiedRouterConfig | None = None,
  seed: int = 42,
) -> dict[str, Any]:
  """Run live MuJoCo rollout across Stage II-A compiled 6-skill courses."""
  src.tasks.register_tasks()
  torch.manual_seed(int(seed))
  np.random.seed(int(seed))
  resolved_courses = resolve_gauntlet_courses(courses)
  course_names = tuple(s.name for s in resolved_courses)
  actors, _hist_len, metas = load_gauntlet_experts(skill_checkpoints, device=device)

  n_cols = len(resolved_courses)
  effective_trials = 1 if preflight else (min(trials_per_course, 2) if probe_triggers else trials_per_course)
  n_envs = n_cols * effective_trials

  cfg = unitree_go2_blind_parkour_gauntlet_env_cfg(
    play=True,
    courses=course_names,
    seed=int(seed),
  )
  cfg.scene.num_envs = n_envs
  validate_blind_actor_config(cfg)

  env = ManagerBasedRlEnv(cfg, device=device)
  try:
    ray_checks = verify_compiled_gauntlet_raycasts(env, course_names)

    terrain = env.scene.terrain
    assert terrain is not None and terrain.terrain_origins is not None
    cols = torch.arange(n_envs, device=device) % n_cols
    terrain.terrain_levels[:] = 0
    terrain.terrain_types[:] = cols
    terrain.env_origins[:] = terrain.terrain_origins[0, cols]

    obs, _ = env.reset()
    cmd = env.command_manager.get_term("twist")
    assert isinstance(cmd, GauntletCommand)
    cmd._refresh_env_gauntlet_cache(torch.arange(n_envs, device=device))

    robot = env.scene["robot"]
    step_dt = float(env.step_dt)
    r_cfg = router_cfg or UnifiedRouterConfig(step_dt=step_dt)
    router = UnifiedBlindParkourRouter(n_envs, device=device, cfg=r_cfg)

    max_steps = 30 if preflight else int(round(68.0 / step_dt))
    per_env_traces: list[dict[str, list[Any]]] = [
      {
        "root_x_m": [],
        "root_y_m": [],
        "root_z_m": [],
        "upright_z": [],
        "vx_mps": [],
        "cmd_vx_mps": [],
        "upper_contact_n": [],
        "skill_id": [],
        "blending": [],
      }
      for _ in range(n_envs)
    ]
    probe_windows: list[dict[str, list[dict[str, float]]]] = [
      {
        "post_recover_flat": [],
        "plat_wall_approach": [],
        "on_plat_flat": [],
        "drop_edge": [],
        "lower_flat": [],
        "tunnel": [],
        "final_runout": [],
      }
      for _ in range(n_envs)
    ]
    transitions: list[list[dict[str, Any]]] = [[] for _ in range(n_envs)]
    prev_skills = router.active_skill.detach().cpu().numpy().copy()

    alive = np.ones(n_envs, dtype=bool)
    ended_reasons = ["horizon" for _ in range(n_envs)]

    course_arr = [resolved_courses[int(c)].name for c in cols.detach().cpu().tolist()]
    init_roll_arr = cmd.init_roll_deg.detach().cpu().numpy().copy()
    origin_x_arr = terrain.env_origins[:, 0].detach().cpu().numpy().copy()
    origin_y_arr = terrain.env_origins[:, 1].detach().cpu().numpy().copy()
    corridor_hy_arr = cmd.corridor_half_y.detach().cpu().numpy().copy()
    plat_x_arr = cmd.plat_x_w.detach().cpu().numpy().copy()
    plat_z_arr = cmd.plat_z_w.detach().cpu().numpy().copy()
    drop_x_arr = cmd.drop_x_w.detach().cpu().numpy().copy()
    lower_z_arr = cmd.lower_z_w.detach().cpu().numpy().copy()
    gap_start_arr = cmd.gap_start_x_w.detach().cpu().numpy().copy()
    gap_end_arr = cmd.gap_end_x_w.detach().cpu().numpy().copy()
    tun_start_arr = cmd.tunnel_start_x_w.detach().cpu().numpy().copy()
    tun_end_arr = cmd.tunnel_end_x_w.detach().cpu().numpy().copy()

    with torch.inference_mode():
      for step_idx in range(max_steps):
        if not alive.any():
          break

        action, aux_diag = step_router_with_experts(
          router=router,
          actors=actors,
          actor_hist=obs["actor"],
          cmd=cmd,
          robot=robot,
        )

        root_pos = robot.data.root_link_pos_w.detach().cpu().numpy()
        proj_g = robot.data.projected_gravity_b.detach().cpu().numpy()
        up_z = -proj_g[:, 2]
        vx_np = robot.data.root_link_lin_vel_b[:, 0].detach().cpu().numpy()
        cmd_vx_np = cmd.command[:, 0].detach().cpu().numpy()
        upper_np = torch.maximum(
          _sensor_max_force_n(env, "base_ground_touch"),
          _sensor_max_force_n(env, "thigh_ground_touch"),
        ).detach().cpu().numpy()
        skill_np = router.active_skill.detach().cpu().numpy()
        blend_np = router.blending.detach().cpu().numpy()

        s0_vel = aux_diag["skill0_pred_vel"].detach().cpu().numpy()
        s0_aux = aux_diag["skill0_pred_aux"].detach().cpu().numpy()

        for i in np.flatnonzero(alive):
          buf = per_env_traces[i]
          buf["root_x_m"].append(float(root_pos[i, 0]))
          buf["root_y_m"].append(float(root_pos[i, 1]))
          buf["root_z_m"].append(float(root_pos[i, 2]))
          buf["upright_z"].append(float(up_z[i]))
          buf["vx_mps"].append(float(vx_np[i]))
          buf["cmd_vx_mps"].append(float(cmd_vx_np[i]))
          buf["upper_contact_n"].append(float(upper_np[i]))
          buf["skill_id"].append(int(skill_np[i]))
          buf["blending"].append(bool(blend_np[i]))

          if int(skill_np[i]) != int(prev_skills[i]):
            pitch_deg = float(math.degrees(math.atan2(proj_g[i, 0], max(-proj_g[i, 2], 1e-4))))
            transitions[i].append(
              {
                "step": step_idx,
                "t_s": round(step_idx * step_dt, 2),
                "x_rel_m": round(float(root_pos[i, 0] - origin_x_arr[i]), 3),
                "from": int(prev_skills[i]),
                "to": int(skill_np[i]),
                "pred_vx": round(float(s0_vel[i, 0]), 3),
                "cmd_vx": round(float(cmd_vx_np[i]), 3),
                "step_prot": round(float(s0_aux[i, 15]), 3),
                "slope_fwd": round(abs(float(s0_aux[i, 12])), 3),
                "foot_h_max": round(float(np.max(s0_aux[i, 4:8])), 3),
                "pitch_deg": round(pitch_deg, 2),
              }
            )
            prev_skills[i] = int(skill_np[i])

          if probe_triggers:
            rx = float(root_pos[i, 0])
            pitch_deg = float(math.degrees(math.atan2(proj_g[i, 0], max(-proj_g[i, 2], 1e-4))))
            sample = {
              "pred_vx": float(s0_vel[i, 0]),
              "cmd_vx": float(cmd_vx_np[i]),
              "pred_contacts": float((s0_aux[i, 0:4] >= r_cfg.confirm_foot_contact_thresh).sum()),
              "foot_height_max": float(np.max(s0_aux[i, 4:8])),
              "knee_height_scaled": float(np.mean(s0_aux[i, 8:12])),
              "slope_fwd": abs(float(s0_aux[i, 12])),
              "step_protrusion": float(s0_aux[i, 15]),
              "pitch_deg": pitch_deg,
              "upright_z": float(up_z[i]),
            }
            if bool(cmd.ever_stood_up[i].item()) and rx < plat_x_arr[i] - 0.55:
              probe_windows[i]["post_recover_flat"].append(sample)
            elif plat_x_arr[i] - 0.55 <= rx <= plat_x_arr[i] + 0.35:
              probe_windows[i]["plat_wall_approach"].append(sample)
            elif plat_x_arr[i] + 0.55 <= rx <= drop_x_arr[i] - 0.40:
              probe_windows[i]["on_plat_flat"].append(sample)
            elif drop_x_arr[i] - 0.40 < rx <= drop_x_arr[i] + 0.50:
              probe_windows[i]["drop_edge"].append(sample)
            elif drop_x_arr[i] + 0.65 <= rx < gap_start_arr[i] - 0.40:
              probe_windows[i]["lower_flat"].append(sample)
            elif tun_start_arr[i] - 0.25 <= rx <= tun_end_arr[i] + 0.20:
              probe_windows[i]["tunnel"].append(sample)
            elif rx > tun_end_arr[i] + 0.40:
              probe_windows[i]["final_runout"].append(sample)

        obs, _, terminated, truncated, _ = env.step(action)
        term_np = terminated.detach().cpu().numpy()
        trunc_np = truncated.detach().cpu().numpy()
        ended = term_np | trunc_np
        for i in np.flatnonzero(alive & ended):
          ended_reasons[i] = "terminated" if bool(term_np[i]) else "truncated"
        alive &= ~ended

    accept_cfg = Stage2AGauntletAcceptanceConfig(
      courses=course_names,
      step_dt=step_dt,
    )
    trial_results: list[dict[str, Any]] = []
    for i in range(n_envs):
      single_trace: dict[str, Any] = {
        k: np.asarray(v) for k, v in per_env_traces[i].items()
      }
      single_trace["course"] = course_arr[i]
      single_trace["init_roll_deg"] = float(init_roll_arr[i])
      single_trace["origin_y_m"] = float(origin_y_arr[i])
      single_trace["corridor_half_y_m"] = float(corridor_hy_arr[i])
      single_trace["plat_x_m"] = float(plat_x_arr[i])
      single_trace["plat_z_m"] = float(plat_z_arr[i])
      single_trace["drop_x_m"] = float(drop_x_arr[i])
      single_trace["lower_z_m"] = float(lower_z_arr[i])
      single_trace["gap_end_x_m"] = float(gap_end_arr[i])
      single_trace["tunnel_end_x_m"] = float(tun_end_arr[i])
      single_trace["step_dt"] = step_dt
      verdict = evaluate_stage2a_gauntlet_trace(single_trace, accept_cfg)
      verdict["trial_idx"] = i
      verdict["ended_reason"] = ended_reasons[i]
      verdict["max_x_rel_m"] = round(
        float(np.max(single_trace["root_x_m"]) - origin_x_arr[i]), 3
      )
      verdict["transitions"] = transitions[i]
      trial_results.append(verdict)

    summary = summarize_stage2a_gauntlet_trials(trial_results, accept_cfg)
    payload: dict[str, Any] = {
      "preflight": bool(preflight),
      "probe_triggers": bool(probe_triggers),
      "device": device,
      "seed": int(seed),
      "courses": list(course_names),
      "trials_per_course": effective_trials,
      "skill_checkpoints": {str(sid): metas[sid]["path"] for sid in range(NUM_SKILLS)},
      "raycast_checks": ray_checks,
      "summary": summary,
      "trials": trial_results,
    }

    if probe_triggers:
      payload["probe_summaries"] = [
        {
          "trial_idx": i,
          "course": course_arr[i],
          "max_x_rel_m": trial_results[i]["max_x_rel_m"],
          "ended_reason": ended_reasons[i],
          "failures": trial_results[i]["failures"],
          "transitions": transitions[i],
          "windows": {w_name: _summarize_probe_window(w_rows) for w_name, w_rows in probe_windows[i].items()},
        }
        for i in range(n_envs)
      ]

    if preflight:
      syn_verdict = evaluate_stage2a_gauntlet_trace(
        _make_synthetic_gauntlet_passing_trace(dt=step_dt),
        accept_cfg,
      )
      if not syn_verdict["passed"]:
        raise RuntimeError(f"Synthetic Stage II-A gauntlet preflight failed: {syn_verdict}")
      payload["synthetic_pass_check"] = syn_verdict

    return payload
  finally:
    env.close()


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--skill0-checkpoint", type=Path, required=True)
  parser.add_argument("--skill1-checkpoint", type=Path, required=True)
  parser.add_argument("--skill2-checkpoint", type=Path, required=True)
  parser.add_argument("--skill3-checkpoint", type=Path, required=True)
  parser.add_argument("--skill4-checkpoint", type=Path, required=True)
  parser.add_argument("--skill5-checkpoint", type=Path, required=True)
  parser.add_argument("--courses", nargs="+", default=["easy", "hard"])
  parser.add_argument("--trials-per-course", type=int, default=32)
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--device", default="cpu")
  parser.add_argument("--output-json", type=Path, default=None)
  parser.add_argument("--preflight", action="store_true")
  parser.add_argument("--probe-triggers", action="store_true")
  args = parser.parse_args(argv)

  ckpts = (
    args.skill0_checkpoint,
    args.skill1_checkpoint,
    args.skill2_checkpoint,
    args.skill3_checkpoint,
    args.skill4_checkpoint,
    args.skill5_checkpoint,
  )
  report = run_stage2a_gauntlet_evaluation(
    skill_checkpoints=ckpts,
    courses=args.courses,
    trials_per_course=args.trials_per_course,
    device=args.device,
    preflight=args.preflight,
    probe_triggers=args.probe_triggers,
    seed=args.seed,
  )

  if args.output_json is not None:
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

  if args.preflight:
    print(json.dumps(report["raycast_checks"]))
    print("STAGE2A_GAUNTLET_PREFLIGHT_OK")
    return 0

  if args.probe_triggers:
    print(json.dumps({"summary": report["summary"], "probe_summaries": report["probe_summaries"]}, indent=2))
    return 0

  print(json.dumps(report["summary"], indent=2))
  return 0 if report["summary"]["passes_gate"] else 2


if __name__ == "__main__":
  raise SystemExit(main())
