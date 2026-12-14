#!/usr/bin/env python3
"""Host-agnostic MuJoCo-Warp 28-group flat-ground nominal posture evaluator.

Reuses the exact environment construction, reset contract, substep contact
capture, and onset+settled scoring criteria from `scripts/diagnose_flat_posture.py`
and `src/experiment_control/posture_{probe,quality}.py`, without requiring the
retired HPC server hostname, SQLite ledger, or CPU-reference bundle directory.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from scripts.diagnose_flat_posture import (
  Trace,
  _action_clip,
  apply_checkpoint_action_interface,
  configuration,
  sha,
  write,
)
try:
  from sim2sim.snapshot import read_snapshot
except ModuleNotFoundError:
  from src.snapshot import read_snapshot
from src.experiment_control.posture_probe import CASES, LEGS, nominal_plan


def build_policy_action_contract(info: dict[str, Any], saved_history: int, agent: dict[str, Any]) -> dict[str, Any]:
  """Validate policy history length and action clipping against saved params."""
  history = info["history_length"]
  if type(history) is not int or history < 1 or history != saved_history:
    raise ValueError(f"Policy history ({history}) differs from saved environment ({saved_history})")
  clip = _action_clip(info.get("clip_actions"))
  saved_clip = _action_clip(agent.get("clip_actions"))
  if clip != saved_clip:
    raise ValueError(f"Policy action clipping ({clip}) differs from saved agent ({saved_clip})")
  return {
    "history_length": history,
    "clip_actions": clip,
    "action_interface": "checkpoint wrapper before physics and history; no diagnostic override",
  }


def summarize_posture_results(
  *,
  checkpoint: Path,
  device: str,
  num_envs: int,
  results: list[dict[str, Any]],
  policy_unchanged: bool,
  policy_contract: dict[str, Any],
  sensor_primary_order: list[str],
  joint_state_names: list[str],
  found_without_positive_force_samples: int,
) -> dict[str, Any]:
  """Build structured `posture_quality.json` payload matching the v2 onset schema."""
  return {
    "schema": "standalone-nominal-posture-v2-onset",
    "status": "collected",
    "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
    "checkpoint": str(checkpoint),
    "checkpoint_sha256": sha(checkpoint),
    "backend": "mjlab MuJoCo-Warp",
    "device": device,
    "num_envs": num_envs,
    "groups": 28,
    "accepted": all(r["accepted"] for r in results),
    "accepted_runs": sum(1 for r in results if r["accepted"]),
    "runs": results,
    "policy_unchanged": policy_unchanged,
    "policy_action_contract": policy_contract,
    "sensor_primary_order": sensor_primary_order,
    "measurement_leg_order": list(LEGS),
    "state_sample_phase": "post-control; command is the applied pre-control reference",
    "contact_sample_phase": "original scene.update after mj_step; no extra substep forward",
    "support_force_definition": "negative world-z of foot-to-floor netforce; original signed value retained",
    "joint_state_names": joint_state_names,
    "found_without_positive_force_samples": found_without_positive_force_samples,
    "scope": "Standalone 28-group flat nominal screen with saved robot/actuator/solver settings.",
  }


def _resolve_joint_addresses(mj_model, joint_names: list[str]) -> tuple[Any, Any]:
  import mujoco

  joint_ids = []
  for name in joint_names:
    jid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, f"robot/{name}")
    if jid < 0:
      raise ValueError(f"Missing actuated joint in compiled model: robot/{name}")
    joint_ids.append(jid)
  return mj_model.jnt_qposadr[joint_ids], mj_model.jnt_dofadr[joint_ids]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint", type=Path, required=True, help="Path to model_*.pt checkpoint.")
  parser.add_argument("--output-dir", type=Path, required=True, help="Directory for posture outputs and traces.")
  parser.add_argument("--num-envs", type=int, default=28, help="Parallel environments (>= 28, default: 28).")
  parser.add_argument("--device", default="cuda:0", help="Compute device (default: cuda:0).")
  parser.add_argument("--preflight", action="store_true", help="Validate config and contract on CPU without CUDA.")
  return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
  args = parse_args(argv)
  checkpoint = args.checkpoint.resolve()
  if not checkpoint.is_file():
    raise FileNotFoundError(f"Missing checkpoint: {checkpoint}")
  params_dir = checkpoint.parent / "params"
  saved = read_snapshot(params_dir / "env.yaml")
  agent = read_snapshot(params_dir / "agent.yaml")
  history_length = int(saved["observations"]["actor"]["history_length"])
  plan = nominal_plan(args.num_envs)
  output = args.output_dir.resolve()

  if not args.preflight:
    from src.mujoco_warp_runtime import configure_runtime

    configure_runtime()

  from src.tasks.velocity.mdp.observations import apply_saved_phase_observation

  cfg = configuration(saved, args.num_envs, history_length, output)
  phase_mode = apply_saved_phase_observation(cfg, saved)
  if args.preflight:
    import torch

    if torch.cuda.is_initialized():
      raise RuntimeError("CPU preflight initialized CUDA")
    payload = {
      "status": "passed",
      "num_envs": args.num_envs,
      "groups": 28,
      "history_length": history_length,
      "clip_actions": _action_clip(agent.get("clip_actions")),
      "nan_guard": cfg.sim.nan_guard.enabled,
      "sensor": cfg.scene.sensors[0].name,
      "track_air_time": cfg.scene.sensors[0].track_air_time,
      "phase_mode": phase_mode,
      "cuda_initialized": False,
    }
    print(json.dumps(payload, indent=2))
    return 0

  import mujoco
  import numpy as np
  import torch
  from tensordict import TensorDict

  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.utils.os import dump_yaml
  from mjlab.utils.torch import configure_torch_backends
  from src.benchmarks.blind_loco.policy import load_policy, state_sha
  from src.experiment_control.posture_quality import assess_flat_posture_with_onset
  from src.nan_diagnostics import install_nan_diagnostics

  output.mkdir(parents=True, exist_ok=True)
  configure_torch_backends()
  actor, history, info = load_policy(checkpoint, args.device)
  policy_contract = build_policy_action_contract(info, history_length, agent)
  policy_contract["phase_mode"] = phase_mode
  before_sha = state_sha(actor)
  write(output / "policy_action_contract.json", policy_contract)
  dump_yaml(output / "env.yaml", cfg)

  env = ManagerBasedRlEnv(cfg, device=args.device)
  frames = []
  try:
    guard = install_nan_diagnostics(env, task_id="Unitree-Go2-HIM-nominal-posture", log_dir=output)
    if guard is None:
      raise RuntimeError("Detailed numerical diagnostics are required")

    sensor = env.scene["feet_ground_contact"]
    primary = [name.rsplit("/", 1)[-1] for name in sensor.primary_names]
    order = [primary.index(f"{leg}_foot_collision") for leg in LEGS]
    if len(primary) != 4 or len(set(order)) != 4:
      raise ValueError(f"Foot sensor names are not bijective: {primary}")

    actual = env.sim.mj_model
    geom_ids = [mujoco.mj_name2id(actual, mujoco.mjtObj.mjOBJ_GEOM, f"robot/{leg}_foot_collision") for leg in LEGS]
    if any(g < 0 or actual.geom_type[g] != mujoco.mjtGeom.mjGEOM_SPHERE for g in geom_ids):
      raise ValueError("Clearance requires four named spherical feet")
    radii = torch.tensor(actual.geom_size[geom_ids, 0], device=env.device, dtype=torch.float32)

    env.posture_yaw = torch.as_tensor(plan["yaws"], device=env.device, dtype=torch.float32)
    command = env.command_manager.get_term("twist")
    command.schedule = torch.as_tensor(plan["schedule"], device=env.device)
    command.active.fill_(True)
    trace = Trace(env, plan["trace_ids"], order)
    env.posture_trace = trace

    values, _ = env.reset(seed=20261113)
    obs = TensorDict(values, batch_size=[env.num_envs])
    if not (torch.isfinite(env.sim.data.qpos).all() and torch.isfinite(env.sim.data.qvel).all()):
      raise RuntimeError("Nonfinite reset state")

    joint_names = list(env.scene["robot"].joint_names)
    joint_q, joint_v = _resolve_joint_addresses(actual, joint_names)

    for _step in range(plan["duration_steps"]):
      if not torch.equal(obs["actor"][:, -1, 6:9], command.command):
        raise RuntimeError("Command/history misalignment")
      applied_command = trace.selected(command.command)
      with torch.inference_mode():
        raw_actions = actor(obs)
      try:
        actions = apply_checkpoint_action_interface(raw_actions, policy_contract["clip_actions"])
      except FloatingPointError:
        torch.save({"obs": obs, "action": raw_actions}, output / "policy_nonfinite.pt")
        raise
      values, *_ = env.step(actions)
      obs = TensorDict(values, batch_size=[env.num_envs])
      q = env.scene["robot"].data.root_link_quat_w
      w, x, y, z = q.unbind(-1)
      roll = torch.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
      pitch = torch.asin(torch.clamp(2 * (w * y - z * x), -1, 1))
      yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
      frames.append(
        {
          "command": applied_command,
          "rpy": trace.selected(torch.stack((roll, pitch, yaw), -1)),
          "clearance": trace.selected(env.sim.data.geom_xpos[:, geom_ids, 2] - radii),
          "qpos": trace.selected(env.sim.data.qpos[:, joint_q]),
          "qvel": trace.selected(env.sim.data.qvel[:, joint_v]),
          "full_qpos": trace.selected(env.sim.data.qpos),
          "full_qvel": trace.selected(env.sim.data.qvel),
          "actions": trace.selected(actions),
          "raw_actions": trace.selected(raw_actions),
          "sensor_air_time": trace.selected(sensor.data.current_air_time[:, order]),
        }
      )

    if len(trace.forces) != 4000 or state_sha(actor) != before_sha:
      raise RuntimeError("Incomplete physical clocks or changed policy weights")
  finally:
    env.close()

  forces = np.stack(trace.forces)
  found = np.stack(trace.found)
  air = np.stack(trace.air)
  controls = {name: np.stack([f[name] for f in frames]) for name in frames[0]}
  np.savez_compressed(
    output / "contact_substeps.npz",
    normal_force=forces,
    sensor_signed_force_z=np.stack(trace.signed_force_z),
    found=found,
    sensor_air_time=air,
  )

  for group in range(28):
    case, seed_idx = CASES[group // 4], group % 4
    arrays = {name: array[:, group] for name, array in controls.items()}
    arrays.update(
      time=(np.arange(1000) + 1) * 0.02,
      substep_time=(np.arange(4000) + 1) * 0.005,
      substep_normal_force=forces[:, group],
    )
    np.savez_compressed(output / f"{case}_seed{seed_idx}.npz", **arrays)

  results = []
  for group in range(28):
    case, seed_idx = CASES[group // 4], group % 4
    trace_path = output / f"{case}_seed{seed_idx}.npz"
    with np.load(trace_path, allow_pickle=False) as arrays:
      assessment = assess_flat_posture_with_onset(arrays, physics_dt=0.005, standing=(case == "stand"))
    assessment.update(
      case=case,
      orientation_seed=seed_idx,
      trace=trace_path.name,
      trace_sha256=sha(trace_path),
      sensor_air_time_max_s=controls["sensor_air_time"][:, group].max(0).tolist(),
      nominal_sensor_violation_cost_mean=float(
        np.square(np.maximum(controls["sensor_air_time"][:, group] - 1.0, 0.0)).sum(-1).mean()
      ),
    )
    results.append(assessment)

  summary = summarize_posture_results(
    checkpoint=checkpoint,
    device=args.device,
    num_envs=args.num_envs,
    results=results,
    policy_unchanged=(state_sha(actor) == before_sha),
    policy_contract=policy_contract,
    sensor_primary_order=primary,
    joint_state_names=joint_names,
    found_without_positive_force_samples=int(((found > 0) & (forces <= 0)).sum()),
  )
  write(output / "posture_quality.json", summary)
  write(output / "artifact_hashes.json", {p.name: sha(p) for p in output.iterdir() if p.is_file()})
  print(
    json.dumps(
      {
        "accepted": summary["accepted"],
        "accepted_runs": summary["accepted_runs"],
        "groups": 28,
        "output": str(output / "posture_quality.json"),
      }
    ),
    flush=True,
  )
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
