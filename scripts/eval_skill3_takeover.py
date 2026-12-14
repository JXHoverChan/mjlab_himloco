"""Evaluate Stage I closed-loop Skill #3 (commanded jump) -> Frozen Skill #0 handover."""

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
from typing import Any

import mujoco
import numpy as np
from tensordict import TensorDict
import torch

from mjlab.envs import ManagerBasedRlEnv
import src.tasks
from src.benchmarks.blind_loco.policy import load_policy
from src.experiment_control.blind_training import validate_blind_actor_config
from src.tasks.blind_parkour.env_cfgs import unitree_go2_blind_command_jump_env_cfg
from src.tasks.blind_parkour.jump_mdp import CommandJumpCommand
from src.tasks.blind_parkour.jump_terrains import JUMP_PIT_DEPTH_M
from src.tasks.blind_parkour.takeover import (
  JumpTakeoverControllerConfig,
  ProprioceptiveJumpTakeoverController,
  Stage1JumpAcceptanceConfig,
  evaluate_stage1_jump_trace,
  summarize_stage1_jump_trials,
)


def verify_compiled_jump_raycasts(
  env: ManagerBasedRlEnv, expected_widths_m: list[float], *, tol_m: float = 1e-4
) -> list[dict[str, float]]:
  """Confirm compiled MuJoCo launch (0.0 m), pit (-0.60 m), and landing (0.0 m) via ``mj_ray``."""
  terrain = env.scene.terrain
  assert terrain is not None and terrain.terrain_origins is not None
  cmd = env.command_manager.get_term("twist")
  assert isinstance(cmd, CommandJumpCommand) and cmd._catalog is not None

  model = env.sim.mj_model
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)

  geomid = np.zeros(1, dtype=np.int32)
  ray_dir = np.array([0.0, 0.0, -1.0], dtype=np.float64)
  geomgroup = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
  origins = terrain.terrain_origins[0].detach().cpu().numpy()

  findings: list[dict[str, float]] = []
  for col, expected_w in enumerate(expected_widths_m):
    ox, oy, oz = origins[col].tolist()
    gap_start_rel = float(cmd._catalog.gap_start_x_rel[0, col].item())
    gap_end_rel = float(cmd._catalog.gap_end_x_rel[0, col].item())
    gap_w = float(cmd._catalog.gap_width[0, col].item())
    land_end_rel = float(cmd._catalog.landing_end_x_rel[0, col].item())

    p_launch = np.array([ox + 0.3, oy, oz + 2.0], dtype=np.float64)
    d_launch = mujoco.mj_ray(model, data, p_launch, ray_dir, geomgroup, 1, -1, geomid)
    launch_z = float(p_launch[2] - d_launch - oz) if d_launch >= 0 else float("nan")

    pit_mid_x = ox + 0.5 * (gap_start_rel + gap_end_rel)
    p_pit = np.array([pit_mid_x, oy, oz + 2.0], dtype=np.float64)
    d_pit = mujoco.mj_ray(model, data, p_pit, ray_dir, geomgroup, 1, -1, geomid)
    pit_z = float(p_pit[2] - d_pit - oz) if d_pit >= 0 else float("nan")

    land_mid_x = ox + 0.5 * (gap_end_rel + land_end_rel)
    p_land = np.array([land_mid_x, oy, oz + 2.0], dtype=np.float64)
    d_land = mujoco.mj_ray(model, data, p_land, ray_dir, geomgroup, 1, -1, geomid)
    land_z = float(p_land[2] - d_land - oz) if d_land >= 0 else float("nan")

    if not np.isfinite(launch_z) or abs(launch_z) > tol_m:
      raise RuntimeError(f"Column {col} launch top expected 0.0m, got {launch_z:.5f}m")
    if not np.isfinite(pit_z) or abs(pit_z + JUMP_PIT_DEPTH_M) > tol_m:
      raise RuntimeError(
        f"Column {col} pit floor expected -{JUMP_PIT_DEPTH_M:.2f}m, got {pit_z:.5f}m"
      )
    if not np.isfinite(land_z) or abs(land_z) > tol_m:
      raise RuntimeError(f"Column {col} landing slab expected 0.0m, got {land_z:.5f}m")
    if abs(gap_w - float(expected_w)) > max(tol_m, 1e-3):
      raise RuntimeError(
        f"Column {col} gap width expected {expected_w:.4f}m, got {gap_w:.5f}m"
      )
    findings.append(
      {
        "col": float(col),
        "expected_gap_width_m": float(expected_w),
        "catalog_gap_width_m": gap_w,
        "ray_launch_height_m": launch_z,
        "ray_pit_height_m": pit_z,
        "ray_landing_height_m": land_z,
      }
    )
  return findings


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


def run_stage1_jump_evaluation(
  *,
  skill0_checkpoint: Path,
  skill3_checkpoint: Path,
  gap_widths_m: list[float],
  trials_per_width: int,
  device: str,
  preflight: bool,
) -> dict[str, Any]:
  """Run live MuJoCo CPU/GPU rollout for Stage I Skill #3 -> Frozen Skill #0."""
  src.tasks.register_tasks()

  actor_s0, hist_s0, meta_s0 = load_policy(skill0_checkpoint, device=device)
  actor_s3, hist_s3, meta_s3 = load_policy(skill3_checkpoint, device=device)
  if hist_s0 != hist_s3:
    raise ValueError(f"History mismatch between Skill #0 ({hist_s0}) and Skill #3 ({hist_s3})")
  if getattr(actor_s3.source_encoder, "aux_state_dim", 0) < 16:
    raise ValueError(
      "Skill #3 source_encoder must expose >= 16D predicted aux_state for proprioceptive takeover"
    )

  n_cols = len(gap_widths_m)
  n_envs = n_cols if preflight else n_cols * trials_per_width
  cfg = unitree_go2_blind_command_jump_env_cfg(
    play=True,
    eval_widths_m=gap_widths_m,
    seed=42,
  )
  cfg.scene.num_envs = n_envs
  validate_blind_actor_config(cfg)

  env = ManagerBasedRlEnv(cfg, device=device)
  try:
    ray_checks = verify_compiled_jump_raycasts(env, gap_widths_m)

    terrain = env.scene.terrain
    assert terrain is not None and terrain.terrain_origins is not None
    cols = torch.arange(n_envs, device=device) % n_cols
    terrain.terrain_levels[:] = 0
    terrain.terrain_types[:] = cols
    terrain.env_origins[:] = terrain.terrain_origins[0, cols]

    obs, _ = env.reset()
    cmd = env.command_manager.get_term("twist")
    assert isinstance(cmd, CommandJumpCommand)
    cmd._refresh_env_jump_cache(torch.arange(n_envs, device=device))

    robot = env.scene["robot"]
    controller = ProprioceptiveJumpTakeoverController(
      n_envs,
      device=device,
      cfg=JumpTakeoverControllerConfig(step_dt=float(env.step_dt)),
    )

    max_steps = 25 if preflight else int(round(11.5 / float(env.step_dt)))
    per_env_traces: list[dict[str, list[float | int]]] = [
      {
        "root_x_m": [],
        "root_y_m": [],
        "root_z_m": [],
        "upright_z": [],
        "vx_mps": [],
        "cmd_vx_mps": [],
        "upper_contact_n": [],
        "mode": [],
      }
      for _ in range(n_envs)
    ]
    alive = np.ones(n_envs, dtype=bool)
    gap_end_x_arr = cmd.gap_end_x_w.detach().cpu().numpy().copy()
    width_arr = cmd.gap_width_m.detach().cpu().numpy().copy()
    land_z_arr = cmd.landing_z_w.detach().cpu().numpy().copy()
    origin_y_arr = terrain.env_origins[:, 1].detach().cpu().numpy().copy()
    half_y_arr = cmd.deck_half_y.detach().cpu().numpy().copy()

    with torch.inference_mode():
      for _step in range(max_steps):
        if not alive.any():
          break
        actor_hist = obs["actor"]
        if not torch.isfinite(actor_hist).all():
          raise RuntimeError("Non-finite actor observation encountered during rollout")
        td = TensorDict({"actor": actor_hist}, batch_size=[n_envs])
        _, _, pred_aux = actor_s3.source_encoder.encode_all(actor_hist)
        a_s3 = actor_s3(td)
        a_s0 = actor_s0(td)
        if not (torch.isfinite(pred_aux).all() and torch.isfinite(a_s3).all() and torch.isfinite(a_s0).all()):
          raise RuntimeError("Non-finite policy or aux_state prediction during rollout")

        action = controller.step(
          projected_gravity_b=robot.data.projected_gravity_b,
          base_ang_vel_b=robot.data.root_link_ang_vel_b,
          pred_aux_state=pred_aux,
          a_skill3=a_s3,
          a_skill0=a_s0,
          jump_triggered=cmd.triggered,
        )

        root_pos = robot.data.root_link_pos_w.detach().cpu().numpy()
        up_z = (-robot.data.projected_gravity_b[:, 2]).detach().cpu().numpy()
        vx_np = robot.data.root_link_lin_vel_w[:, 0].detach().cpu().numpy()
        cmd_vx_np = cmd.target_vx.detach().cpu().numpy()
        upper_np = torch.maximum(
          _sensor_max_force_n(env, "base_ground_touch"),
          _sensor_max_force_n(env, "thigh_ground_touch"),
        ).detach().cpu().numpy()
        mode_np = controller.mode.detach().cpu().numpy()

        for i in np.flatnonzero(alive):
          buf = per_env_traces[i]
          buf["root_x_m"].append(float(root_pos[i, 0]))
          buf["root_y_m"].append(float(root_pos[i, 1]))
          buf["root_z_m"].append(float(root_pos[i, 2]))
          buf["upright_z"].append(float(up_z[i]))
          buf["vx_mps"].append(float(vx_np[i]))
          buf["cmd_vx_mps"].append(float(cmd_vx_np[i]))
          buf["upper_contact_n"].append(float(upper_np[i]))
          buf["mode"].append(int(mode_np[i]))

        obs, _, terminated, truncated, _ = env.step(action)
        ended = (terminated | truncated).detach().cpu().numpy()
        alive &= ~ended

    accept_cfg = Stage1JumpAcceptanceConfig(
      gap_widths_m=tuple(gap_widths_m),
      step_dt=float(env.step_dt),
    )

    trial_results: list[dict[str, Any]] = []
    for i in range(n_envs):
      single_trace: dict[str, Any] = {
        k: np.asarray(v) for k, v in per_env_traces[i].items()
      }
      single_trace["gap_end_x_m"] = float(gap_end_x_arr[i])
      single_trace["gap_width_m"] = float(width_arr[i])
      single_trace["landing_z_m"] = float(land_z_arr[i])
      single_trace["origin_y_m"] = float(origin_y_arr[i])
      single_trace["deck_half_y_m"] = float(half_y_arr[i])
      single_trace["step_dt"] = float(env.step_dt)
      trial_results.append(evaluate_stage1_jump_trace(single_trace, accept_cfg))

    summary = summarize_stage1_jump_trials(trial_results, accept_cfg)
    payload: dict[str, Any] = {
      "preflight": bool(preflight),
      "device": device,
      "skill0_checkpoint": meta_s0["path"],
      "skill3_checkpoint": meta_s3["path"],
      "raycast_checks": ray_checks,
      "summary": summary,
      "trials": trial_results,
    }

    if preflight:
      t_syn = 240
      dt = float(env.step_dt)
      steps_idx = np.arange(t_syn)
      syn_mode = np.zeros(t_syn, dtype=np.int64)
      syn_mode[60:68] = 1
      syn_mode[68:] = 2
      syn_x = 1.6 + steps_idx * 0.025
      syn_z = np.full(t_syn, 0.30)
      syn_trace = {
        "root_x_m": syn_x,
        "root_y_m": np.zeros(t_syn),
        "root_z_m": syn_z,
        "upright_z": np.full(t_syn, math.cos(math.radians(4.0))),
        "vx_mps": np.full(t_syn, 0.90),
        "cmd_vx_mps": np.full(t_syn, 0.90),
        "upper_contact_n": np.zeros(t_syn),
        "mode": syn_mode,
        "gap_end_x_m": 2.6,
        "gap_width_m": 0.60,
        "landing_z_m": 0.0,
        "origin_y_m": 0.0,
        "deck_half_y_m": 1.3,
        "step_dt": dt,
      }
      syn_verdict = evaluate_stage1_jump_trace(syn_trace, accept_cfg)
      if not syn_verdict["passed"]:
        raise RuntimeError(f"Synthetic Stage I jump preflight check failed: {syn_verdict}")
      payload["synthetic_pass_check"] = syn_verdict

    return payload
  finally:
    env.close()


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--skill0-checkpoint", type=Path, required=True)
  parser.add_argument("--skill3-checkpoint", type=Path, required=True)
  parser.add_argument("--gap-widths", type=float, nargs="+", default=[0.40, 0.60])
  parser.add_argument("--trials-per-width", type=int, default=8)
  parser.add_argument("--device", default="cpu")
  parser.add_argument("--output-json", type=Path, default=None)
  parser.add_argument("--preflight", action="store_true")
  args = parser.parse_args(argv)

  report = run_stage1_jump_evaluation(
    skill0_checkpoint=args.skill0_checkpoint,
    skill3_checkpoint=args.skill3_checkpoint,
    gap_widths_m=list(args.gap_widths),
    trials_per_width=args.trials_per_width,
    device=args.device,
    preflight=args.preflight,
  )

  if args.output_json is not None:
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2) + "\n")

  if args.preflight:
    print(json.dumps(report["raycast_checks"]))
    print("SKILL3_TAKEOVER_PREFLIGHT_OK")
    return 0

  print(json.dumps(report["summary"], indent=2))
  return 0 if report["summary"]["passes_gate"] else 2


if __name__ == "__main__":
  raise SystemExit(main())
