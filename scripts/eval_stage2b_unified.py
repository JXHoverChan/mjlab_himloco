"""Evaluate Stage II-B single unified pure-proprioceptive blind parkour policy (zero router)."""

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

import numpy as np
import torch

from mjlab.envs import ManagerBasedRlEnv
import src.tasks
from scripts.eval_stage2a_gauntlet import (
  _make_synthetic_gauntlet_passing_trace,
  _sensor_max_force_n,
  verify_compiled_gauntlet_raycasts,
)
from src.experiment_control.blind_training import validate_blind_actor_config
from src.tasks.blind_parkour.env_cfgs import unitree_go2_blind_parkour_gauntlet_env_cfg
from src.tasks.blind_parkour.gauntlet_mdp import GauntletCommand
from src.tasks.blind_parkour.gauntlet_terrains import resolve_gauntlet_courses
from src.tasks.blind_parkour.router import (
  Stage2AGauntletAcceptanceConfig,
  evaluate_stage2a_gauntlet_trace,
  summarize_stage2a_gauntlet_trials,
)
from src.tasks.blind_parkour.unified_policy import (
  ParkourCommandHistory,
  UnifiedBlindParkourPolicy,
  load_unified_parkour_policy,
)


def evaluate_unified_policy_on_env(
  *,
  env: ManagerBasedRlEnv,
  policy: UnifiedBlindParkourPolicy,
  courses: Sequence[str],
  hist_len: int = 24,
  num_eval_envs: int | None = None,
  preflight: bool = False,
) -> dict[str, Any]:
  """Roll out a single unified Stage II-B policy cleanly with zero router switching."""
  resolved_courses = resolve_gauntlet_courses(courses)
  course_names = tuple(s.name for s in resolved_courses)
  n_cols = len(resolved_courses)
  n_envs = env.num_envs
  n_eval = n_envs if num_eval_envs is None else min(int(num_eval_envs), n_envs)

  terrain = env.scene.terrain
  assert terrain is not None and terrain.terrain_origins is not None
  cols = torch.arange(n_envs, device=env.device) % n_cols
  terrain.terrain_levels[:] = 0
  terrain.terrain_types[:] = cols
  terrain.env_origins[:] = terrain.terrain_origins[0, cols]

  obs, _ = env.reset()
  cmd = env.command_manager.get_term("twist")
  assert isinstance(cmd, GauntletCommand)
  cmd._refresh_env_gauntlet_cache(torch.arange(n_envs, device=env.device))

  robot = env.scene["robot"]
  step_dt = float(env.step_dt)
  cmd_hist = ParkourCommandHistory(n_envs, history_length=hist_len, device=env.device)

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
    for _ in range(n_eval)
  ]
  transitions: list[list[dict[str, Any]]] = [[] for _ in range(n_eval)]
  raw_skill_traces: list[list[int]] = [[] for _ in range(n_eval)]
  prev_skills = np.zeros(n_eval, dtype=np.int64)
  telemetry_ema_alpha = 0.25
  ema_logits: torch.Tensor | None = None

  alive = np.ones(n_eval, dtype=bool)
  ended_reasons = ["horizon" for _ in range(n_eval)]

  course_arr = [resolved_courses[int(c)].name for c in cols[:n_eval].detach().cpu().tolist()]
  init_roll_arr = cmd.init_roll_deg[:n_eval].detach().cpu().numpy().copy()
  origin_x_arr = terrain.env_origins[:n_eval, 0].detach().cpu().numpy().copy()
  origin_y_arr = terrain.env_origins[:n_eval, 1].detach().cpu().numpy().copy()
  corridor_hy_arr = cmd.corridor_half_y[:n_eval].detach().cpu().numpy().copy()
  plat_x_arr = cmd.plat_x_w[:n_eval].detach().cpu().numpy().copy()
  plat_z_arr = cmd.plat_z_w[:n_eval].detach().cpu().numpy().copy()
  drop_x_arr = cmd.drop_x_w[:n_eval].detach().cpu().numpy().copy()
  lower_z_arr = cmd.lower_z_w[:n_eval].detach().cpu().numpy().copy()
  gap_end_arr = cmd.gap_end_x_w[:n_eval].detach().cpu().numpy().copy()
  tun_end_arr = cmd.tunnel_end_x_w[:n_eval].detach().cpu().numpy().copy()

  policy_was_training = policy.training
  policy.eval()
  try:
    with torch.no_grad():
      for step_idx in range(max_steps):
        if not alive.any():
          break

        cmd_hist.push(
          jump_active=cmd.jump_trigger_active,
          jump_gap_width_m=cmd.jump_gap_width_m,
          crawl_active=cmd.crawl_trigger_active,
          crawl_crouch_depth_m=cmd.crawl_crouch_depth_m,
        )
        out = policy.forward_all(obs["actor"], cmd_hist.tensor, detach_encoder=True)
        action = out["action"]
        if not torch.isfinite(action).all():
          raise RuntimeError("Non-finite action emitted by unified policy during rollout")

        # Telemetry-only skill classifier prediction (never used to control actions).
        raw_logits = out["skill_logits"][:n_eval]
        ema_logits = (
          raw_logits.clone()
          if ema_logits is None
          else (1.0 - telemetry_ema_alpha) * ema_logits + telemetry_ema_alpha * raw_logits
        )
        pred_skill_np = ema_logits.argmax(dim=-1).detach().cpu().numpy()
        raw_skill_np = raw_logits.argmax(dim=-1).detach().cpu().numpy()
        pred_vel_np = out["pred_vel"][:n_eval].detach().cpu().numpy()
        root_pos = robot.data.root_link_pos_w[:n_eval].detach().cpu().numpy()
        proj_g = robot.data.projected_gravity_b[:n_eval].detach().cpu().numpy()
        up_z = -proj_g[:, 2]
        vx_np = robot.data.root_link_lin_vel_b[:n_eval, 0].detach().cpu().numpy()
        cmd_vx_np = cmd.command[:n_eval, 0].detach().cpu().numpy()
        upper_np = torch.maximum(
          _sensor_max_force_n(env, "base_ground_touch"),
          _sensor_max_force_n(env, "thigh_ground_touch"),
        )[:n_eval].detach().cpu().numpy()

        for i in np.flatnonzero(alive):
          buf = per_env_traces[i]
          buf["root_x_m"].append(float(root_pos[i, 0]))
          buf["root_y_m"].append(float(root_pos[i, 1]))
          buf["root_z_m"].append(float(root_pos[i, 2]))
          buf["upright_z"].append(float(up_z[i]))
          buf["vx_mps"].append(float(vx_np[i]))
          buf["cmd_vx_mps"].append(float(cmd_vx_np[i]))
          buf["upper_contact_n"].append(float(upper_np[i]))
          buf["skill_id"].append(int(pred_skill_np[i]))
          buf["blending"].append(False)
          raw_skill_traces[i].append(int(raw_skill_np[i]))

          if int(pred_skill_np[i]) != int(prev_skills[i]):
            pitch_deg = float(math.degrees(math.atan2(proj_g[i, 0], max(-proj_g[i, 2], 1e-4))))
            transitions[i].append(
              {
                "step": step_idx,
                "t_s": round(step_idx * step_dt, 2),
                "x_rel_m": round(float(root_pos[i, 0] - origin_x_arr[i]), 3),
                "from": int(prev_skills[i]),
                "to": int(pred_skill_np[i]),
                "pred_vx": round(float(pred_vel_np[i, 0]), 3),
                "cmd_vx": round(float(cmd_vx_np[i]), 3),
                "pitch_deg": round(pitch_deg, 2),
              }
            )
            prev_skills[i] = int(pred_skill_np[i])

        obs, _, terminated, truncated, _ = env.step(action)
        term_np = terminated[:n_eval].detach().cpu().numpy()
        trunc_np = truncated[:n_eval].detach().cpu().numpy()
        ended = term_np | trunc_np
        for i in np.flatnonzero(alive & ended):
          ended_reasons[i] = "terminated" if bool(term_np[i]) else "truncated"
        alive &= ~ended
  finally:
    if policy_was_training:
      policy.train()

  accept_cfg = Stage2AGauntletAcceptanceConfig(courses=course_names, step_dt=step_dt)
  trial_results: list[dict[str, Any]] = []
  raw_argmax_passed_count = 0
  for i in range(n_eval):
    single_trace: dict[str, Any] = {k: np.asarray(v) for k, v in per_env_traces[i].items()}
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
    raw_trace = dict(single_trace)
    raw_trace["skill_id"] = np.asarray(raw_skill_traces[i])
    raw_verdict = evaluate_stage2a_gauntlet_trace(raw_trace, accept_cfg)
    if raw_verdict["passed"]:
      raw_argmax_passed_count += 1
    verdict["raw_argmax_passed"] = bool(raw_verdict["passed"])
    verdict["trial_idx"] = i
    verdict["ended_reason"] = ended_reasons[i]
    verdict["max_x_rel_m"] = round(float(np.max(single_trace["root_x_m"]) - origin_x_arr[i]), 3)
    verdict["transitions"] = transitions[i]
    trial_results.append(verdict)

  summary = summarize_stage2a_gauntlet_trials(trial_results, accept_cfg)
  summary["raw_argmax_passed_count"] = int(raw_argmax_passed_count)
  summary["telemetry_ema_alpha"] = float(telemetry_ema_alpha)
  return {"summary": summary, "trials": trial_results}


def run_stage2b_evaluation(
  *,
  checkpoint: Path | None,
  courses: Sequence[str],
  trials_per_course: int,
  device: str,
  preflight: bool,
  seed: int = 42,
) -> dict[str, Any]:
  """Evaluate single Stage II-B checkpoint on compiled 6-skill parkour gauntlet."""
  if preflight and checkpoint is None:
    syn = evaluate_stage2a_gauntlet_trace(
      _make_synthetic_gauntlet_passing_trace(dt=0.02),
      Stage2AGauntletAcceptanceConfig(courses=tuple(courses), step_dt=0.02),
    )
    if not syn["passed"]:
      raise RuntimeError(f"Synthetic Stage II-B preflight failed: {syn}")
    return {"preflight": True, "synthetic_pass_check": syn, "summary": {"passes_gate": True}}

  assert checkpoint is not None
  src.tasks.register_tasks()
  torch.manual_seed(int(seed))
  np.random.seed(int(seed))
  resolved_courses = resolve_gauntlet_courses(courses)
  course_names = tuple(s.name for s in resolved_courses)
  policy, hist_len, meta = load_unified_parkour_policy(checkpoint, device=device)

  effective_trials = 1 if preflight else trials_per_course
  n_envs = len(resolved_courses) * effective_trials
  cfg = unitree_go2_blind_parkour_gauntlet_env_cfg(play=True, courses=course_names, seed=int(seed))
  cfg.scene.num_envs = n_envs
  validate_blind_actor_config(cfg)

  env = ManagerBasedRlEnv(cfg, device=device)
  try:
    ray_checks = verify_compiled_gauntlet_raycasts(env, course_names)
    res = evaluate_unified_policy_on_env(
      env=env,
      policy=policy,
      courses=course_names,
      hist_len=hist_len,
      num_eval_envs=n_envs,
      preflight=preflight,
    )
    payload: dict[str, Any] = {
      "protocol": "stage2b_unified_blind_parkour_v1",
      "preflight": bool(preflight),
      "device": device,
      "seed": int(seed),
      "courses": list(course_names),
      "trials_per_course": effective_trials,
      "checkpoint": meta["path"],
      "checkpoint_sha256": meta["sha256"],
      "raycast_checks": ray_checks,
      "summary": res["summary"],
      "trials": res["trials"],
    }
    return payload
  finally:
    env.close()


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint", type=Path, default=None)
  parser.add_argument("--courses", nargs="+", default=["easy", "hard"])
  parser.add_argument("--trials-per-course", type=int, default=32)
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--device", default="cpu")
  parser.add_argument("--output-json", type=Path, default=None)
  parser.add_argument("--preflight", action="store_true")
  args = parser.parse_args(argv)

  if not args.preflight and args.checkpoint is None:
    parser.error("--checkpoint is required unless --preflight is set")

  report = run_stage2b_evaluation(
    checkpoint=args.checkpoint,
    courses=args.courses,
    trials_per_course=args.trials_per_course,
    device=args.device,
    preflight=args.preflight,
    seed=args.seed,
  )
  if args.output_json is not None:
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

  if args.preflight:
    print("STAGE2B_EVAL_PREFLIGHT_OK")
    return 0

  print(json.dumps(report["summary"], indent=2))
  return 0 if report["summary"]["passes_gate"] else 2


if __name__ == "__main__":
  raise SystemExit(main())
