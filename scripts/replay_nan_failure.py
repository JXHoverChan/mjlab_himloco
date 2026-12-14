#!/usr/bin/env python3
"""Replay a single captured physics step without launching training.

Requires model.mjb, pre_step.npz, runtime_model.npz, and summary.json from
src.nan_diagnostics. For multi-world replay, every world receives the same
captured environment state; this tests backend/batch execution, not the other
worlds' original states. ``--world-translation`` rigidly translates the replay
scene without changing relative geometry, to test coordinate-origin sensitivity.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

RUNTIME_FIELDS = (
  "actuator_acc0", "body_invweight0", "body_ipos", "body_subtreemass",
  "dof_invweight0", "geom_friction", "tendon_invweight0", "tendon_length0",
)
INPUT_FIELDS = ("time", "qpos", "qvel", "qacc_warmstart", "ctrl", "qfrc_applied", "xfrc_applied")


def load_snapshot(directory: Path):
  pre = np.load(directory / "pre_step.npz", allow_pickle=False)
  runtime = np.load(directory / "runtime_model.npz", allow_pickle=False)
  summary = json.loads((directory / "summary.json").read_text())
  model = mujoco.MjModel.from_binary_path(str(directory / "model.mjb"))
  expanded = set(summary.get("expanded_model_fields", ()))
  for name in expanded:
    if name not in runtime.files or not hasattr(model, name):
      raise ValueError(f"Missing captured model field: {name}")
    value = runtime[name]
    if value.ndim > 1 and value.shape[0] == 1:
      value = value[0]
    target = getattr(model, name)
    # Warp stores each AABB as two vec3 rows; native MuJoCo stores six
    # consecutive scalars. This is a layout conversion, not a value repair.
    if name == "geom_aabb" and value.shape == (*target.shape[:-1], 2, 3):
      value = value.reshape(target.shape)
    if value.shape != target.shape:
      raise ValueError(f"{name}: snapshot shape {value.shape}, model shape {target.shape}")
    target[...] = value
  return model, pre, runtime, summary, expanded


def translate_snapshot_world(model, pre, translation: np.ndarray) -> None:
  """Translate the entire captured scene without changing relative geometry."""
  translation = np.asarray(translation, dtype=np.float64)
  if translation.shape != (3,) or not np.isfinite(translation).all():
    raise ValueError("world translation must contain three finite values")

  moved_fixed_roots = 0
  moved_free_roots = 0
  moved_mocap_roots = 0
  for body_id in range(1, model.nbody):
    if int(model.body_parentid[body_id]) != 0:
      continue
    joint_ids = range(
      int(model.body_jntadr[body_id]),
      int(model.body_jntadr[body_id] + model.body_jntnum[body_id]),
    )
    free_joint_ids = [
      joint_id for joint_id in joint_ids
      if int(model.jnt_type[joint_id]) == int(mujoco.mjtJoint.mjJNT_FREE)
    ]
    if free_joint_ids:
      for joint_id in free_joint_ids:
        qpos_adr = int(model.jnt_qposadr[joint_id])
        pre["qpos"][:, qpos_adr:qpos_adr + 3] += translation
        moved_free_roots += 1
    elif int(model.body_mocapid[body_id]) >= 0:
      mocap_id = int(model.body_mocapid[body_id])
      pre["mocap_pos"][:, mocap_id, :] += translation
      moved_mocap_roots += 1
    else:
      model.body_pos[body_id] += translation
      moved_fixed_roots += 1

  world_geom_ids = np.flatnonzero(model.geom_bodyid == 0)
  if world_geom_ids.size:
    model.geom_pos[world_geom_ids] += translation
  print(
    "Applied common scene translation "
    f"{translation.tolist()} to {moved_fixed_roots} fixed roots, "
    f"{moved_free_roots} free roots, {moved_mocap_roots} mocap roots, "
    f"and {len(world_geom_ids)} world-body geoms"
  )


def report(name: str, values: dict[str, np.ndarray]) -> None:
  print(f"\n[{name}]")
  for key, raw in values.items():
    value = np.asarray(raw)
    if value.dtype.kind in "fc":
      finite = np.isfinite(value)
      valid = value[finite]
      bounds = "no finite values" if not valid.size else f"min={valid.min():.7g}, max={valid.max():.7g}"
      sample = f", first={value.reshape(-1)[:12].tolist()}" if key.startswith("efc.") else ""
      print(f"{key}: shape={value.shape}, finite={int(finite.sum())}/{value.size}, {bounds}{sample}")
    else:
      print(f"{key}: shape={value.shape}, values={value.reshape(-1)[:16].tolist()}")


def print_cpu_contacts(model, data) -> None:
  print("contacts:")
  for index in range(data.ncon):
    contact = data.contact[index]
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(g))
             for g in (contact.geom1, contact.geom2)]
    print(f"  {names[0]} x {names[1]} dist={contact.dist:.7g} pos={contact.pos.tolist()}")


def save_result(path: Path | None, values: dict[str, np.ndarray]) -> None:
  """Save exact replay outputs; nonfinite values are deliberately preserved."""
  if path is not None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **values)
    print(f"Replay arrays saved to: {path}")


def run_cpu(model, pre, phase: str, output_npz: Path | None = None) -> None:
  data = mujoco.MjData(model)
  data.time = float(pre["time"][0])
  for name in INPUT_FIELDS[1:]:
    getattr(data, name)[...] = pre[name][0]
  if phase == "collision":
    mujoco.mj_kinematics(model, data)
    mujoco.mj_collision(model, data)
  elif phase == "forward":
    mujoco.mj_forward(model, data)
  else:
    mujoco.mj_step(model, data)
  report(f"CPU MuJoCo {phase} result", {
    "qpos": data.qpos, "qvel": data.qvel, "qacc": data.qacc,
    "qfrc_constraint": data.qfrc_constraint,
    "efc.vel": data.efc_vel[:data.nefc],
    "efc.aref": data.efc_aref[:data.nefc],
    "efc.force": data.efc_force[:data.nefc],
  })
  print_cpu_contacts(model, data)
  save_result(output_npz, {
    "qpos": data.qpos, "qvel": data.qvel, "qacc": data.qacc,
    "qacc_smooth": data.qacc_smooth, "geom_xpos": data.geom_xpos,
    "contact.geom": np.asarray([c.geom for c in data.contact[:data.ncon]], dtype=np.int32).reshape(-1, 2),
    "contact.pos": np.asarray([c.pos for c in data.contact[:data.ncon]]).reshape(-1, 3),
    "contact.dist": np.asarray([c.dist for c in data.contact[:data.ncon]]),
    "efc.force": data.efc_force[:data.nefc],
  })


def run_warp(model, pre, runtime, summary, expanded, args) -> None:
  import mujoco_warp as mjw
  import warp as wp

  nworld, target_world = args.num_worlds, args.target_world
  if not 0 <= target_world < nworld:
    raise ValueError("target-world must be in [0, num-worlds)")

  if args.recorded_capacities:
    if nworld != int(summary["num_envs"]):
      raise ValueError("recorded capacities require num-worlds to match the captured environment count")
    capacities = summary["capacity"]
    naconmax, naccdmax = int(capacities["naconmax"]), int(capacities["naccdmax"])
    njmax, njmax_nnz, nvmax = (int(capacities[k]) for k in ("njmax", "njmax_nnz", "nvmax"))
    nconmax = nccdmax = None
  else:
    nconmax = nccdmax = args.contacts_per_world
    naconmax = naccdmax = nworld * args.contacts_per_world
    njmax = args.njmax if args.njmax is not None else (int(summary["capacity"]["njmax"]) if nworld == 1 else 64)
    njmax_nnz = args.njmax_nnz if args.njmax_nnz is not None else (int(summary["capacity"]["njmax_nnz"]) if nworld == 1 else 64 * model.nv)
    nvmax = int(summary["capacity"]["nvmax"])

  # Expand the captured environment's randomized model fields across replay
  # worlds, repeating the selected environment's values.
  batch_sizes = {name: nworld for name in expanded
                 if hasattr(model, name) and getattr(model, name).size > 0}
  with wp.ScopedDevice(args.device):
    wp_model = mjw.put_model(model, batch_sizes=batch_sizes)
    for name, size in batch_sizes.items():
      value = runtime[name]
      if value.ndim > 1 and value.shape[0] == 1:
        value = value[0]
      values = np.broadcast_to(value, (size, *value.shape)).copy()
      destination = getattr(wp_model, name)
      destination.assign(wp.array(values, dtype=destination.dtype, device=args.device))

    wp_data = mjw.make_data(
      model, nworld=nworld, nconmax=nconmax, nccdmax=nccdmax,
      njmax=njmax, njmax_nnz=njmax_nnz,
      naconmax=naconmax, naccdmax=naccdmax, nvmax=nvmax,
    )
    for name in INPUT_FIELDS:
      values = np.repeat(np.asarray(pre[name]), nworld, axis=0)
      destination = getattr(wp_data, name)
      destination.assign(wp.array(values, dtype=destination.dtype, device=args.device))

    print(f"MuJoCo={mujoco.__version__} MuJoCo-Warp={mjw.__version__} Warp={wp.__version__} device={args.device}")
    print(f"worlds={nworld} cuda_graph={args.cuda_graph} capacities: naconmax={naconmax}, njmax={njmax}, njmax_nnz={njmax_nnz}")
    def advance() -> None:
      if args.phase == "collision":
        # Stop before constraints, rewards, observations, or state integration.
        mjw.kinematics(wp_model, wp_data)
        mjw.collision(wp_model, wp_data)
      else:
        getattr(mjw, args.phase)(wp_model, wp_data)

    if args.cuda_graph:
      with wp.ScopedCapture() as capture:
        advance()
      wp.capture_launch(capture.graph)
    else:
      advance()
    wp.synchronize()

    nefc = int(wp_data.nefc.numpy()[target_world])
    report(f"MuJoCo-Warp {args.phase} result", {
      "qpos": wp_data.qpos.numpy()[target_world],
      "qvel": wp_data.qvel.numpy()[target_world],
      "qacc": wp_data.qacc.numpy()[target_world],
      "all_worlds.qpos": wp_data.qpos.numpy(),
      "all_worlds.qvel": wp_data.qvel.numpy(),
      "all_worlds.qacc": wp_data.qacc.numpy(),
      "all_worlds.overflow": wp_data.overflow.numpy(),
      "qacc_smooth": wp_data.qacc_smooth.numpy()[target_world],
      "qfrc_smooth": wp_data.qfrc_smooth.numpy()[target_world],
      "efc.Ma": wp_data.efc.Ma.numpy()[target_world],
      "qacc_warmstart": wp_data.qacc_warmstart.numpy()[target_world],
      "qfrc_constraint": wp_data.qfrc_constraint.numpy()[target_world],
      "efc.vel": wp_data.efc.vel.numpy()[target_world, :nefc],
      "efc.aref": wp_data.efc.aref.numpy()[target_world, :nefc],
      "efc.force": wp_data.efc.force.numpy()[target_world, :nefc],
    })
    overflow = int(wp_data.overflow.numpy()[target_world])
    flags = [flag.name for flag in mjw._src.types.OverflowType if overflow & int(flag)]
    print(f"nacon={int(wp_data.nacon.numpy()[0])}, nefc={nefc}, overflow={overflow} {flags}")
    world = wp_data.contact.worldid.numpy()[:int(wp_data.nacon.numpy()[0])]
    contact_ids = np.flatnonzero(world == target_world)
    print("contacts:")
    for index in contact_ids:
      geoms = wp_data.contact.geom.numpy()[index]
      names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(g)) for g in geoms]
      pos = wp_data.contact.pos.numpy()[index]
      dist = float(wp_data.contact.dist.numpy()[index])
      address = wp_data.contact.efc_address.numpy()[index].tolist()
      print(f"  index={index}: {names[0]} x {names[1]} dist={dist:.7g} pos={pos.tolist()} efc={address}")
    save_result(args.output_npz, {
      "qpos": wp_data.qpos.numpy()[target_world],
      "qvel": wp_data.qvel.numpy()[target_world],
      "qacc": wp_data.qacc.numpy()[target_world],
      "all_worlds.qpos": wp_data.qpos.numpy(),
      "all_worlds.qvel": wp_data.qvel.numpy(),
      "all_worlds.qacc": wp_data.qacc.numpy(),
      "all_worlds.overflow": wp_data.overflow.numpy(),
      "qacc_smooth": wp_data.qacc_smooth.numpy()[target_world],
      "geom_xpos": wp_data.geom_xpos.numpy()[target_world],
      "contact.geom": wp_data.contact.geom.numpy()[contact_ids],
      "contact.pos": wp_data.contact.pos.numpy()[contact_ids],
      "contact.dist": wp_data.contact.dist.numpy()[contact_ids],
      "efc.force": wp_data.efc.force.numpy()[target_world, :nefc],
      "overflow": np.asarray(overflow),
    })


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--failure-dir", type=Path, required=True)
  parser.add_argument("--backend", choices=("cpu", "warp"), default="warp")
  parser.add_argument("--phase", choices=("collision", "forward", "step"), default="step")
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--num-worlds", type=int, default=1)
  parser.add_argument("--target-world", type=int, default=0)
  parser.add_argument("--cuda-graph", action="store_true")
  parser.add_argument("--output-npz", type=Path,
                      help="save exact outputs and contacts for numerical regression comparisons")
  parser.add_argument("--recorded-capacities", action="store_true")
  parser.add_argument("--world-translation", type=float, nargs=3, metavar=("DX", "DY", "DZ"),
                      help="translate every replay world and pose by this vector")
  parser.add_argument("--contacts-per-world", type=int, default=16)
  parser.add_argument("--njmax", type=int)
  parser.add_argument("--njmax-nnz", type=int)
  args = parser.parse_args()
  directory = args.failure_dir.resolve()
  model, pre, runtime, summary, expanded = load_snapshot(directory)
  if args.world_translation is not None:
    pre = {name: pre[name].copy() for name in pre.files}
    translate_snapshot_world(model, pre, args.world_translation)
  print(f"captured physics_step={summary['attempted_physics_step']} env={summary['dumped_env_ids']} task={summary.get('lp_tasks')}")
  report("saved pre-step", {name: pre[name][0] for name in INPUT_FIELDS})
  if args.backend == "cpu":
    if args.cuda_graph:
      parser.error("cuda-graph applies only to backend=warp")
    run_cpu(model, pre, args.phase, args.output_npz)
  else:
    run_warp(model, pre, runtime, summary, expanded, args)


if __name__ == "__main__":
  main()
