"""Evaluate Stage I closed-loop Skill #5 (blind fall recovery) -> Frozen Skill #0 handover."""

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
from scripts.eval_skill1_takeover import _sensor_max_force_n
from src.benchmarks.blind_loco.policy import load_policy
from src.experiment_control.blind_training import validate_blind_actor_config
from src.tasks.blind_parkour.env_cfgs import unitree_go2_blind_fall_recovery_env_cfg
from src.tasks.blind_parkour.fall_mdp import FallRecoveryCommand
from src.tasks.blind_parkour.takeover import (
  FallRecoveryTakeoverControllerConfig,
  ProprioceptiveFallRecoveryTakeoverController,
  Stage1FallRecoveryAcceptanceConfig,
  evaluate_stage1_fall_recovery_trace,
  summarize_stage1_fall_recovery_trials,
)


def verify_compiled_fall_raycasts(
  env: ManagerBasedRlEnv, expected_roll_deg: list[float], *, tol_m: float = 1e-4
) -> list[dict[str, float]]:
  """Confirm compiled flat recovery pad top surface (z = 0.0 m) across eval columns via ``mj_ray``."""
  terrain = env.scene.terrain
  assert terrain is not None and terrain.terrain_origins is not None
  cmd = env.command_manager.get_term("twist")
  assert isinstance(cmd, FallRecoveryCommand) and cmd._catalog is not None

  model = env.sim.mj_model
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)

  geomid = np.zeros(1, dtype=np.int32)
  ray_down = np.array([0.0, 0.0, -1.0], dtype=np.float64)
  geomgroup = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
  origins = terrain.terrain_origins[0].detach().cpu().numpy()

  findings: list[dict[str, float]] = []
  for col, roll_deg in enumerate(expected_roll_deg):
    ox, oy, oz = origins[col].tolist()
    p_spawn = np.array([ox, oy, oz + 2.0], dtype=np.float64)
    d_spawn = mujoco.mj_ray(model, data, p_spawn, ray_down, geomgroup, 1, -1, geomid)
    spawn_z = float(p_spawn[2] - d_spawn - oz) if d_spawn >= 0 else float("nan")

    p_fwd = np.array([ox + 3.0, oy, oz + 2.0], dtype=np.float64)
    d_fwd = mujoco.mj_ray(model, data, p_fwd, ray_down, geomgroup, 1, -1, geomid)
    fwd_z = float(p_fwd[2] - d_fwd - oz) if d_fwd >= 0 else float("nan")

    if not np.isfinite(spawn_z) or abs(spawn_z) > tol_m:
      raise RuntimeError(f"Column {col} spawn pad z expected 0.0m, got {spawn_z:.5f}m")
    if not np.isfinite(fwd_z) or abs(fwd_z) > tol_m:
      raise RuntimeError(f"Column {col} runout pad z expected 0.0m, got {fwd_z:.5f}m")
    findings.append(
      {
        "col": float(col),
        "expected_roll_deg": float(roll_deg),
        "ray_spawn_z_m": spawn_z,
        "ray_runout_z_m": fwd_z,
      }
    )
  return findings


def run_stage1_fall_recovery_evaluation(
  *,
  skill0_checkpoint: Path,
  skill5_checkpoint: Path,
  eval_roll_deg: list[float],
  trials_per_angle: int,
  device: str,
  preflight: bool,
) -> dict[str, Any]:
  """Run live MuJoCo CPU/GPU rollout for Stage I Skill #5 -> Frozen Skill #0."""
  src.tasks.register_tasks()

  actor_s0, hist_s0, meta_s0 = load_policy(skill0_checkpoint, device=device)
  actor_s5, hist_s5, meta_s5 = load_policy(skill5_checkpoint, device=device)
  if hist_s0 != hist_s5:
    raise ValueError(f"History mismatch between Skill #0 ({hist_s0}) and Skill #5 ({hist_s5})")
  if getattr(actor_s5.source_encoder, "aux_state_dim", 0) < 16:
    raise ValueError(
      "Skill #5 source_encoder must expose >= 16D predicted aux_state for proprioceptive takeover"
    )

  n_cols = len(eval_roll_deg)
  n_envs = n_cols if preflight else n_cols * trials_per_angle
  cfg = unitree_go2_blind_fall_recovery_env_cfg(
    play=True,
    eval_roll_deg=eval_roll_deg,
    seed=42,
  )
  cfg.scene.num_envs = n_envs
  validate_blind_actor_config(cfg)

  env = ManagerBasedRlEnv(cfg, device=device)
  try:
    ray_checks = verify_compiled_fall_raycasts(env, eval_roll_deg)

    terrain = env.scene.terrain
    assert terrain is not None and terrain.terrain_origins is not None
    cols = torch.arange(n_envs, device=device) % n_cols
    terrain.terrain_levels[:] = 0
    terrain.terrain_types[:] = cols
    terrain.env_origins[:] = terrain.terrain_origins[0, cols]

    obs, _ = env.reset()
    cmd = env.command_manager.get_term("twist")
    assert isinstance(cmd, FallRecoveryCommand)

    robot = env.scene["robot"]
    controller = ProprioceptiveFallRecoveryTakeoverController(
      n_envs,
      device=device,
      cfg=FallRecoveryTakeoverControllerConfig(step_dt=float(env.step_dt)),
    )

    max_steps = 25 if preflight else int(round(12.5 / float(env.step_dt)))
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
    init_roll_arr = cmd.init_roll_deg.detach().cpu().numpy().copy()
    deck_z_arr = cmd.deck_z_w.detach().cpu().numpy().copy()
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
        _, _, pred_aux = actor_s5.source_encoder.encode_all(actor_hist)
        a_s5 = actor_s5(td)
        a_s0 = actor_s0(td)
        if not (torch.isfinite(pred_aux).all() and torch.isfinite(a_s5).all() and torch.isfinite(a_s0).all()):
          raise RuntimeError("Non-finite policy or aux_state prediction during rollout")

        action = controller.step(
          projected_gravity_b=robot.data.projected_gravity_b,
          base_ang_vel_b=robot.data.root_link_ang_vel_b,
          pred_aux_state=pred_aux,
          a_skill5=a_s5,
          a_skill0=a_s0,
        )

        root_pos = robot.data.root_link_pos_w.detach().cpu().numpy()
        up_z = (-robot.data.projected_gravity_b[:, 2]).detach().cpu().numpy()
        vx_np = robot.data.root_link_lin_vel_b[:, 0].detach().cpu().numpy()
        cmd_vx_np = cmd.command[:, 0].detach().cpu().numpy()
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

    accept_cfg = Stage1FallRecoveryAcceptanceConfig(
      eval_roll_deg=tuple(eval_roll_deg),
      step_dt=float(env.step_dt),
    )

    trial_results: list[dict[str, Any]] = []
    for i in range(n_envs):
      single_trace: dict[str, Any] = {
        k: np.asarray(v) for k, v in per_env_traces[i].items()
      }
      single_trace["init_roll_deg"] = float(init_roll_arr[i])
      single_trace["deck_z_m"] = float(deck_z_arr[i])
      single_trace["origin_y_m"] = float(origin_y_arr[i])
      single_trace["deck_half_y_m"] = float(half_y_arr[i])
      single_trace["step_dt"] = float(env.step_dt)
      trial_results.append(evaluate_stage1_fall_recovery_trace(single_trace, accept_cfg))

    summary = summarize_stage1_fall_recovery_trials(trial_results, accept_cfg)
    payload: dict[str, Any] = {
      "preflight": bool(preflight),
      "device": device,
      "skill0_checkpoint": meta_s0["path"],
      "skill5_checkpoint": meta_s5["path"],
      "raycast_checks": ray_checks,
      "summary": summary,
      "trials": trial_results,
    }

    if preflight:
      t_syn = 300
      dt = float(env.step_dt)
      steps_idx = np.arange(t_syn)
      syn_mode = np.zeros(t_syn, dtype=np.int64)
      syn_mode[120:129] = 1
      syn_mode[129:] = 2
      syn_up = np.empty(t_syn, dtype=np.float64)
      syn_up[:30] = -0.95
      syn_up[30:90] = np.linspace(-0.95, math.cos(math.radians(5.0)), 60)
      syn_up[90:] = math.cos(math.radians(3.0))
      syn_z = np.where(steps_idx < 90, 0.15, 0.32)
      syn_upper = np.where(steps_idx < 90, 50.0, 0.0)
      syn_trace = {
        "root_x_m": steps_idx * 0.011,
        "root_y_m": np.zeros(t_syn),
        "root_z_m": syn_z,
        "upright_z": syn_up,
        "vx_mps": np.where(steps_idx < 100, 0.0, 0.55),
        "cmd_vx_mps": np.where(steps_idx < 100, 0.0, 0.55),
        "upper_contact_n": syn_upper,
        "mode": syn_mode,
        "init_roll_deg": 180.0,
        "deck_z_m": 0.0,
        "origin_y_m": 0.0,
        "deck_half_y_m": 5.0,
        "step_dt": dt,
      }
      syn_verdict = evaluate_stage1_fall_recovery_trace(syn_trace, accept_cfg)
      if not syn_verdict["passed"]:
        raise RuntimeError(f"Synthetic Stage I fall-recovery preflight check failed: {syn_verdict}")
      payload["synthetic_pass_check"] = syn_verdict

    return payload
  finally:
    env.close()


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--skill0-checkpoint", type=Path, required=True)
  parser.add_argument("--skill5-checkpoint", type=Path, required=True)
  parser.add_argument("--eval-roll-deg", type=float, nargs="+", default=[90.0, 180.0])
  parser.add_argument("--trials-per-angle", type=int, default=8)
  parser.add_argument("--device", default="cpu")
  parser.add_argument("--output-json", type=Path, default=None)
  parser.add_argument("--preflight", action="store_true")
  args = parser.parse_args(argv)

  report = run_stage1_fall_recovery_evaluation(
    skill0_checkpoint=args.skill0_checkpoint,
    skill5_checkpoint=args.skill5_checkpoint,
    eval_roll_deg=list(args.eval_roll_deg),
    trials_per_angle=args.trials_per_angle,
    device=args.device,
    preflight=args.preflight,
  )

  if args.output_json is not None:
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2) + "\n")

  if args.preflight:
    print(json.dumps(report["raycast_checks"]))
    print("SKILL5_TAKEOVER_PREFLIGHT_OK")
    return 0

  print(json.dumps(report["summary"], indent=2))
  return 0 if report["summary"]["passes_gate"] else 2


if __name__ == "__main__":
  raise SystemExit(main())
