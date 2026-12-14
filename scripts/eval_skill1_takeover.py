"""Evaluate Stage I closed-loop Skill #1 -> Frozen Skill #0 platform climb handover."""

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
from src.tasks.blind_parkour.env_cfgs import unitree_go2_blind_platform_climb_env_cfg
from src.tasks.blind_parkour.mdp import PlatformClimbCommand
from src.tasks.blind_parkour.takeover import (
  ProprioceptiveTakeoverController,
  Stage1AcceptanceConfig,
  TakeoverControllerConfig,
  evaluate_stage1_takeover_trace,
  summarize_stage1_trials,
)


def verify_compiled_platform_raycasts(
  env: ManagerBasedRlEnv, expected_heights_m: list[float], *, tol_m: float = 1e-4
) -> list[dict[str, float]]:
  """Confirm compiled MuJoCo deck and approach surface heights via ``mj_ray``."""
  terrain = env.scene.terrain
  assert terrain is not None and terrain.terrain_origins is not None
  cmd = env.command_manager.get_term("twist")
  assert isinstance(cmd, PlatformClimbCommand) and cmd._catalog is not None

  model = env.sim.mj_model
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)

  geomid = np.zeros(1, dtype=np.int32)
  ray_dir = np.array([0.0, 0.0, -1.0], dtype=np.float64)
  geomgroup = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
  origins = terrain.terrain_origins[0].detach().cpu().numpy()

  findings: list[dict[str, float]] = []
  for col, expected_h in enumerate(expected_heights_m):
    ox, oy, oz = origins[col].tolist()
    step_x_rel = float(cmd._catalog.step_x_rel[0, col].item())
    deck_end_rel = float(cmd._catalog.deck_end_x_rel[0, col].item())

    # Raycast approach surface near spawn.
    p_app = np.array([ox + 0.3, oy, oz + 2.0], dtype=np.float64)
    d_app = mujoco.mj_ray(model, data, p_app, ray_dir, geomgroup, 1, -1, geomid)
    app_z = float(p_app[2] - d_app - oz) if d_app >= 0 else float("nan")

    # Raycast midpoint of elevated deck.
    deck_mid_x = ox + 0.5 * (step_x_rel + deck_end_rel)
    p_deck = np.array([deck_mid_x, oy, oz + 2.0], dtype=np.float64)
    d_deck = mujoco.mj_ray(model, data, p_deck, ray_dir, geomgroup, 1, -1, geomid)
    deck_z = float(p_deck[2] - d_deck - oz) if d_deck >= 0 else float("nan")

    if not np.isfinite(app_z) or abs(app_z) > tol_m:
      raise RuntimeError(f"Column {col} approach surface expected 0.0m, got {app_z:.5f}m")
    if not np.isfinite(deck_z) or abs(deck_z - expected_h) > tol_m:
      raise RuntimeError(
        f"Column {col} deck surface expected {expected_h:.4f}m, got {deck_z:.5f}m"
      )
    findings.append(
      {"col": float(col), "expected_height_m": expected_h, "ray_deck_height_m": deck_z}
    )
  return findings


def _sensor_max_force_n(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  sensor = env.scene[sensor_name]
  data = sensor.data
  if data.force_history is not None:
    return (
      torch.linalg.norm(data.force_history, dim=-1).reshape(env.num_envs, -1).max(dim=-1).values
    )
  if data.force is not None:
    return torch.linalg.norm(data.force, dim=-1).reshape(env.num_envs, -1).max(dim=-1).values
  assert data.found is not None
  return data.found.reshape(env.num_envs, -1).any(dim=-1).float() * 100.0


def run_stage1_evaluation(
  *,
  skill0_checkpoint: Path,
  skill1_checkpoint: Path,
  platform_heights_m: list[float],
  trials_per_height: int,
  device: str,
  preflight: bool,
  random_trigger_lead: bool = False,
  trigger_lead_range: tuple[float, float] = (0.25, 0.85),
) -> dict[str, Any]:
  """Run live MuJoCo CPU/GPU rollout for Stage I Skill #1 -> Frozen Skill #0."""
  src.tasks.register_tasks()

  actor_s0, hist_s0, meta_s0 = load_policy(skill0_checkpoint, device=device)
  actor_s1, hist_s1, meta_s1 = load_policy(skill1_checkpoint, device=device)
  if hist_s0 != hist_s1:
    raise ValueError(f"History mismatch between Skill #0 ({hist_s0}) and Skill #1 ({hist_s1})")
  if getattr(actor_s1.source_encoder, "aux_state_dim", 0) < 16:
    raise ValueError(
      "Skill #1 source_encoder must expose >= 16D predicted aux_state for proprioceptive takeover"
    )

  n_cols = len(platform_heights_m)
  n_envs = n_cols if preflight else n_cols * trials_per_height
  cfg = unitree_go2_blind_platform_climb_env_cfg(
    play=True,
    eval_heights_m=platform_heights_m,
    seed=42,
  )
  if random_trigger_lead and not preflight:
    cfg.commands["twist"].deterministic_trigger = False
    cfg.commands["twist"].trigger_lead_range_m = (
      float(trigger_lead_range[0]),
      float(trigger_lead_range[1]),
    )
  cfg.scene.num_envs = n_envs
  validate_blind_actor_config(cfg)

  env = ManagerBasedRlEnv(cfg, device=device)
  try:
    ray_checks = verify_compiled_platform_raycasts(env, platform_heights_m)

    terrain = env.scene.terrain
    assert terrain is not None and terrain.terrain_origins is not None
    cols = torch.arange(n_envs, device=device) % n_cols
    terrain.terrain_levels[:] = 0
    terrain.terrain_types[:] = cols
    terrain.env_origins[:] = terrain.terrain_origins[0, cols]

    obs, _ = env.reset()
    cmd = env.command_manager.get_term("twist")
    assert isinstance(cmd, PlatformClimbCommand)
    cmd._refresh_env_platform_cache(torch.arange(n_envs, device=device))

    robot = env.scene["robot"]
    controller = ProprioceptiveTakeoverController(
      n_envs,
      device=device,
      cfg=TakeoverControllerConfig(step_dt=float(env.step_dt)),
    )

    max_steps = 25 if preflight else int(round(13.5 / float(env.step_dt)))
    per_env_traces: list[dict[str, list[float | int | bool]]] = [
      {
        "root_x_m": [],
        "root_y_m": [],
        "root_z_m": [],
        "upright_z": [],
        "vx_mps": [],
        "cmd_vx_mps": [],
        "upper_contact_n": [],
        "hip_contact_n": [],
        "head_lidar_contact_n": [],
        "base_torso_contact_n": [],
        "thigh_contact_n": [],
        "triggered": [],
        "mode": [],
      }
      for _ in range(n_envs)
    ]
    alive = np.ones(n_envs, dtype=bool)
    step_x_arr = cmd.step_x_w.detach().cpu().numpy().copy()
    height_arr = cmd.platform_height_m.detach().cpu().numpy().copy()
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
        actor_hist_s0 = actor_hist.clone()
        actor_hist_s0[:, :, 7] = 0.0
        td_s0 = TensorDict({"actor": actor_hist_s0}, batch_size=[n_envs])
        _, _, pred_aux = actor_s1.source_encoder.encode_all(actor_hist)
        a_s1 = actor_s1(td)
        a_s0 = actor_s0(td_s0)
        if not (torch.isfinite(pred_aux).all() and torch.isfinite(a_s1).all() and torch.isfinite(a_s0).all()):
          raise RuntimeError("Non-finite policy or aux_state prediction during rollout")

        action = controller.step(
          projected_gravity_b=robot.data.projected_gravity_b,
          base_ang_vel_b=robot.data.root_link_ang_vel_b,
          pred_aux_state=pred_aux,
          a_skill1=a_s1,
          a_skill0=a_s0,
          climb_triggered=cmd.triggered,
        )

        # Record physical state paired with controller mode before env.step() auto-reset.
        root_pos = robot.data.root_link_pos_w.detach().cpu().numpy()
        up_z = (-robot.data.projected_gravity_b[:, 2]).detach().cpu().numpy()
        vx_np = robot.data.root_link_lin_vel_w[:, 0].detach().cpu().numpy()
        cmd_vx_np = cmd.target_vx.detach().cpu().numpy()
        hip_t = _sensor_max_force_n(env, "hip_ground_touch")
        head_t = _sensor_max_force_n(env, "head_lidar_touch")
        torso_t = _sensor_max_force_n(env, "base_torso_touch")
        thigh_t = _sensor_max_force_n(env, "thigh_ground_touch")
        upper_np = torch.maximum(_sensor_max_force_n(env, "base_ground_touch"), thigh_t).detach().cpu().numpy()
        hip_np = hip_t.detach().cpu().numpy()
        head_np = head_t.detach().cpu().numpy()
        torso_np = torso_t.detach().cpu().numpy()
        thigh_np = thigh_t.detach().cpu().numpy()
        trig_np = cmd.triggered.detach().cpu().numpy()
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
          buf["hip_contact_n"].append(float(hip_np[i]))
          buf["head_lidar_contact_n"].append(float(head_np[i]))
          buf["base_torso_contact_n"].append(float(torso_np[i]))
          buf["thigh_contact_n"].append(float(thigh_np[i]))
          buf["triggered"].append(bool(trig_np[i]))
          buf["mode"].append(int(mode_np[i]))

        obs, _, terminated, truncated, _ = env.step(action)
        ended = (terminated | truncated).detach().cpu().numpy()
        alive &= ~ended

    # Evaluate recorded rollout traces.
    accept_cfg = Stage1AcceptanceConfig(
      platform_heights_m=tuple(platform_heights_m),
      step_dt=float(env.step_dt),
    )

    trial_results: list[dict[str, Any]] = []
    for i in range(n_envs):
      single_trace: dict[str, Any] = {
        k: np.asarray(v) for k, v in per_env_traces[i].items()
      }
      single_trace["step_x_m"] = float(step_x_arr[i])
      single_trace["platform_height_m"] = float(height_arr[i])
      single_trace["origin_y_m"] = float(origin_y_arr[i])
      single_trace["deck_half_y_m"] = float(half_y_arr[i])
      trial_results.append(evaluate_stage1_takeover_trace(single_trace, accept_cfg))

    summary = summarize_stage1_trials(trial_results, accept_cfg)
    payload: dict[str, Any] = {
      "preflight": bool(preflight),
      "random_trigger_lead": bool(random_trigger_lead),
      "trigger_lead_range_m": [float(trigger_lead_range[0]), float(trigger_lead_range[1])],
      "device": device,
      "skill0_checkpoint": meta_s0["path"],
      "skill1_checkpoint": meta_s1["path"],
      "raycast_checks": ray_checks,
      "summary": summary,
      "trials": trial_results,
    }

    if preflight:
      # Exercise full synthetic pass path of trace evaluator in addition to live rollout.
      t_syn = 220
      dt = float(env.step_dt)
      steps_idx = np.arange(t_syn)
      syn_mode = np.zeros(t_syn, dtype=np.int64)
      syn_mode[55:63] = 1
      syn_mode[63:] = 2
      syn_x = np.where(steps_idx >= 50, 2.75 + (steps_idx - 50) * 0.013, 1.6 + steps_idx * 0.015)
      syn_z = np.where(steps_idx >= 50, 0.30 + 0.30, 0.30)
      syn_trace = {
        "root_x_m": syn_x,
        "root_y_m": np.zeros(t_syn),
        "root_z_m": syn_z,
        "upright_z": np.full(t_syn, math.cos(math.radians(4.0))),
        "vx_mps": np.full(t_syn, 0.65),
        "cmd_vx_mps": np.full(t_syn, 0.65),
        "upper_contact_n": np.zeros(t_syn),
        "hip_contact_n": np.zeros(t_syn),
        "head_lidar_contact_n": np.zeros(t_syn),
        "base_torso_contact_n": np.zeros(t_syn),
        "thigh_contact_n": np.zeros(t_syn),
        "triggered": steps_idx >= 25,
        "mode": syn_mode,
        "step_x_m": 2.4,
        "platform_height_m": 0.30,
        "origin_y_m": 0.0,
        "deck_half_y_m": 1.3,
        "step_dt": dt,
      }
      syn_verdict = evaluate_stage1_takeover_trace(syn_trace, accept_cfg)
      if not syn_verdict["passed"]:
        raise RuntimeError(f"Synthetic Stage I preflight check failed: {syn_verdict}")
      payload["synthetic_pass_check"] = syn_verdict

    return payload
  finally:
    env.close()


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--skill0-checkpoint", type=Path, required=True)
  parser.add_argument("--skill1-checkpoint", type=Path, required=True)
  parser.add_argument("--platform-heights", type=float, nargs="+", default=[0.25, 0.30])
  parser.add_argument("--trials-per-height", type=int, default=8)
  parser.add_argument("--random-trigger-lead", action="store_true")
  parser.add_argument("--trigger-lead-range", type=float, nargs=2, default=[0.25, 0.85])
  parser.add_argument("--device", default="cpu")
  parser.add_argument("--output-json", type=Path, default=None)
  parser.add_argument("--preflight", action="store_true")
  args = parser.parse_args(argv)

  report = run_stage1_evaluation(
    skill0_checkpoint=args.skill0_checkpoint,
    skill1_checkpoint=args.skill1_checkpoint,
    platform_heights_m=list(args.platform_heights),
    trials_per_height=args.trials_per_height,
    device=args.device,
    preflight=args.preflight,
    random_trigger_lead=args.random_trigger_lead,
    trigger_lead_range=(float(args.trigger_lead_range[0]), float(args.trigger_lead_range[1])),
  )

  if args.output_json is not None:
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2) + "\n")

  if args.preflight:
    print(json.dumps(report["raycast_checks"]))
    print("SKILL1_TAKEOVER_PREFLIGHT_OK")
    return 0

  print(json.dumps(report["summary"], indent=2))
  return 0 if report["summary"]["passes_gate"] else 2


if __name__ == "__main__":
  raise SystemExit(main())
