"""Capture a failing physics boundary without repairing or advancing its state.

The normal mjlab position/velocity history remains available to nan_viz. Full
integration inputs are retained for the latest substep only. A failure aborts
before reset, another substep, or an optimizer update can overwrite the evidence.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import fields, is_dataclass
from datetime import datetime, timezone
from importlib import metadata
import json
import os
from pathlib import Path
import platform
from typing import Any

import mujoco
import numpy as np
import torch
import warp as wp

from mjlab.utils.nan_guard import NanGuard


# mjSTATE_INTEGRATION inputs supported by MuJoCo Warp, plus diagnostic outputs.
INTEGRATION_FIELDS = (
  "time", "qpos", "qvel", "act", "history", "qacc_warmstart", "ctrl",
  "qfrc_applied", "xfrc_applied", "eq_active", "mocap_pos", "mocap_quat", "userdata",
)
OUTPUT_FIELDS = (
  "qpos", "qvel", "qacc", "qacc_warmstart", "sensordata", "act",
  "actuator_force", "qfrc_actuator", "qfrc_smooth", "qacc_smooth", "qfrc_constraint",
)
# Match the native MuJoCo checkPos/checkVel/checkAcc criterion. This is a
# diagnostic stop, never the native automatic reset and never a task-tuned cap.
MUJOCO_STATE_LIMIT_FIELDS = ("qpos", "qvel", "qacc")
CAPACITY_FIELDS = ("naconmax", "naccdmax", "njmax", "njmax_nnz", "nvmax", "nvmax_pad", "njmax_pad")


class NanDiagnosticError(RuntimeError):
  """The first observed invalid physics boundary has been saved."""


def _json_value(value: Any) -> Any:
  if isinstance(value, (np.integer, np.bool_)):
    return value.item()
  if isinstance(value, (float, np.floating)):
    return float(value) if np.isfinite(value) else str(float(value))
  if isinstance(value, (str, int, bool)) or value is None:
    return value
  if isinstance(value, dict):
    return {str(k): _json_value(v) for k, v in value.items()}
  if isinstance(value, (tuple, list, np.ndarray)):
    return [_json_value(v) for v in value]
  raise TypeError(f"Unsupported diagnostic metadata: {type(value)}")


def _write_json(path: Path, payload: dict) -> None:
  path.write_text(json.dumps(_json_value(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def _warp_tensor(array: wp.array) -> torch.Tensor:
  # Warp's to_torch cannot wrap an empty CPU allocation in some versions.
  if array.size == 0:
    return torch.from_numpy(array.numpy()).to(str(array.device))
  return wp.to_torch(array)


def _nonfinite_masks(values: dict[str, torch.Tensor], num_envs: int) -> dict[str, torch.Tensor]:
  return {name: ~torch.isfinite(value.reshape(num_envs, -1)).all(dim=1)
          for name, value in values.items()}


def _mujoco_bad_state_masks(values: dict[str, torch.Tensor], num_envs: int) -> dict[str, torch.Tensor]:
  """Finite violations of native mju_isBad; nonfinite values are tracked separately.

  Apply MuJoCo's general integration-state limit only to qpos/qvel/qacc, not
  an invented velocity bound, a reward threshold, or arbitrary sensor units.
  Values inside this native bound can still be physically invalid: this check
  is not evidence that every finite numerical incident has been excluded.
  """
  return {name: (torch.isfinite(value) & (value.abs() > mujoco.mjMAXVAL)).reshape(num_envs, -1).any(dim=1)
          for name, value in values.items() if name in MUJOCO_STATE_LIMIT_FIELDS}


def _describe_mujoco_bad_state(values: dict[str, torch.Tensor], env_ids: list[int]) -> dict:
  result = {}
  for name in MUJOCO_STATE_LIMIT_FIELDS:
    if name not in values:
      continue
    hits = []
    for env_id in env_ids:
      array = values[name][env_id].detach().cpu().numpy()
      indexes = np.argwhere(np.isfinite(array) & (np.abs(array) > mujoco.mjMAXVAL))
      if len(indexes):
        hits.append({"env_id": env_id, "count": len(indexes),
          "indices": indexes[:32].tolist(), "values": [float(array[tuple(i)]) for i in indexes[:32]],
          "display_truncated": len(indexes) > 32})
    if hits:
      result[name] = hits
  return result


def _describe_nonfinite(values: dict[str, torch.Tensor], env_ids: list[int]) -> dict:
  """Bound the JSON display, while keeping complete tensors in NPZ files."""
  result = {}
  for name, value in values.items():
    hits = []
    for env_id in env_ids:
      array = value[env_id].detach().cpu().numpy()
      indexes = np.argwhere(~np.isfinite(array))
      if not len(indexes):
        continue
      hits.append({"env_id": env_id, "count": len(indexes),
                   "indices": indexes[:32].tolist(),
                   "values": [str(array[tuple(i)]) for i in indexes[:32]],
                   "display_truncated": len(indexes) > 32})
    if hits:
      result[name] = hits
  return result


def _warp_fields(struct: Any, prefix: str = "", spec=None):
  """Yield actual arrays with declared batching, not a shape-based guess."""
  if isinstance(struct, wp.array):
    shape = getattr(spec, "shape", ())
    batched = bool(getattr(struct, "_is_batched", False) or
                   (shape and shape[0] in ("*", "nworld")))
    yield prefix, struct, batched
  elif is_dataclass(struct):
    for field in fields(struct):
      name = f"{prefix}.{field.name}" if prefix else field.name
      yield from _warp_fields(getattr(struct, field.name), name, field.type)
  elif isinstance(struct, (tuple, list)):
    for index, value in enumerate(struct):
      yield from _warp_fields(value, f"{prefix}[{index}]")


def _export_struct(struct: Any, env_ids: list[int], num_envs: int, *, model: bool,
                   expanded_fields=frozenset()) -> tuple[dict, dict]:
  arrays, layout = {}, {}
  for name, value, batched in _warp_fields(struct):
    # mjlab explicitly registers expanded per-world model fields. This also
    # covers Warp versions which do not attach array batching metadata.
    batched = batched or (model and name in expanded_fields)
    if not model and name in (*INTEGRATION_FIELDS, *OUTPUT_FIELDS):
      batched = True  # These public Data fields have a documented world axis.
    if name.startswith("contact."):
      continue  # Contacts have a separate global index and worldid mapping.
    if not model and not batched:
      continue  # Global workspaces are not per-environment physics outputs.
    tensor = _warp_tensor(value)
    if batched:
      if value.shape[0] == num_envs:
        selected, scope = tensor[env_ids], "selected_worlds"
      elif value.shape[0] == 1:
        selected, scope = tensor, "shared"
      else:
        raise ValueError(f"Unsupported batched field {name}: {value.shape}, nworld={num_envs}")
    else:
      selected, scope = tensor, "global"
    arrays[name] = selected.detach().cpu().numpy()
    layout[name] = {"scope": scope, "original_shape": list(value.shape),
                    "saved_shape": list(arrays[name].shape), "warp_dtype": str(value.dtype)}
  return arrays, layout


def _model_constants(struct: Any, prefix: str = ""):
  if isinstance(struct, wp.array):
    return {"array_key": prefix}
  if is_dataclass(struct):
    return {field.name: _model_constants(getattr(struct, field.name),
            f"{prefix}.{field.name}" if prefix else field.name) for field in fields(struct)}
  if isinstance(struct, (tuple, list)):
    return [_model_constants(value, f"{prefix}[{index}]") for index, value in enumerate(struct)]
  if callable(struct):
    return {"python_callback": f"{struct.__module__}.{struct.__qualname__}"}
  return _json_value(struct)


class TrainingNanGuard(NanGuard):
  def __init__(self, env, *, task_id: str, log_dir: Path, rank: int = 0):
    super().__init__(env.cfg.sim.nan_guard, env.num_envs, env.sim.mj_model)
    if self.buffer_size < 1 or self.max_envs_to_dump < 1:
      raise ValueError("NaN diagnostics require buffer_size >= 1 and max_envs_to_dump >= 1")
    self.env, self.task_id, self.log_dir, self.rank = env, task_id, Path(log_dir), rank
    self.runner = None
    self.failure_dir: Path | None = None
    self._stream = (wp.stream_to_torch(wp.get_stream(env.sim.wp_device))
                    if torch.device(env.device).type == "cuda" else None)
    self._pre: dict[str, torch.Tensor] = {}
    self._peak_contacts = torch.zeros((), dtype=torch.int64, device=env.device)
    self._peak_constraints = torch.zeros((), dtype=torch.int64, device=env.device)
    self._overflow_seen = torch.zeros(env.num_envs, dtype=torch.int32, device=env.device)
    self.output_dir.mkdir(parents=True, exist_ok=True)
    packages = {}
    for name in ("mjlab", "mujoco", "mujoco-warp", "warp-lang", "torch", "rsl-rl-lib"):
      try:
        packages[name] = metadata.version(name)
      except metadata.PackageNotFoundError:
        packages[name] = "distribution metadata unavailable"
    self.runtime = {"schema": "himloco.nan_diagnostics.v1", "task_id": task_id,
                    "log_dir": str(self.log_dir.resolve()), "rank": rank,
                    "python": platform.python_version(), "packages": packages,
                    "device": str(env.device), "warp_device": str(env.sim.wp_device),
                    "cuda_build": torch.version.cuda, "num_envs": env.num_envs,
                    "physics_dt": env.physics_dt, "decimation": env.cfg.decimation,
                    "use_cuda_graph": env.sim.use_cuda_graph,
                    "expanded_model_fields": sorted(env.sim.expanded_fields),
                    "mujoco_bad_state_check": {"predicate": "mju_isBad", "finite_abs_limit": mujoco.mjMAXVAL,
                      "fields": list(MUJOCO_STATE_LIMIT_FIELDS), "automatic_reset": False},
                    "input_fields_unavailable": [n for n in INTEGRATION_FIELDS if not hasattr(env.sim.wp_data, n)],
                    "output_fields_unavailable": [n for n in OUTPUT_FIELDS if not hasattr(env.sim.wp_data, n)]}
    bank = getattr(env, "_task_terrain_bank", None)
    if bank is not None:
      self.runtime["terrain_bank"] = bank.provenance()
    if self._stream is not None:
      props = torch.cuda.get_device_properties(env.device)
      self.runtime["gpu"] = {"name": props.name, "total_memory": props.total_memory,
                             "compute_capability": [props.major, props.minor]}
    _write_json(self.output_dir / f"nan_guard_runtime_rank{rank}.json", self.runtime)

  def bind_runner(self, runner) -> None:
    self.runner = runner

  def _stream_context(self):
    if self._stream is None:
      return nullcontext()
    # Actions may have been computed on PyTorch's current stream, while the
    # simulator and buffer copies use Warp's stream. Preserve that dependency.
    self._stream.wait_stream(torch.cuda.current_stream(self.env.device))
    return torch.cuda.stream(self._stream)

  def _inputs(self) -> dict[str, torch.Tensor]:
    data = self.env.sim.wp_data
    result = {name: _warp_tensor(getattr(data, name)) for name in INTEGRATION_FIELDS
              if hasattr(data, name)}
    result["action_manager.action"] = self.env.action_manager.action
    if self.runner is not None:
      transition = self.runner.alg.transition
      if transition.actions is not None:
        result["policy.actions"] = transition.actions
    return result

  def _outputs(self) -> dict[str, torch.Tensor]:
    data = self.env.sim.wp_data
    return {name: _warp_tensor(getattr(data, name)) for name in OUTPUT_FIELDS
            if hasattr(data, name)}

  def _update_capacity(self) -> None:
    data = self.env.sim.wp_data
    torch.maximum(self._peak_contacts, _warp_tensor(data.nacon).max().to(torch.int64), out=self._peak_contacts)
    torch.maximum(self._peak_constraints, _warp_tensor(data.nefc).max().to(torch.int64), out=self._peak_constraints)
    if hasattr(data, "overflow"):
      self._overflow_seen.bitwise_or_(_warp_tensor(data.overflow))

  @contextmanager
  def watch(self, data):
    if self._dumped:
      raise NanDiagnosticError(f"Simulation cannot continue after captured failure: {self.failure_dir}")
    with self._stream_context(), torch.no_grad():
      self.capture(data)
      self._pre = {name: tensor.detach().clone() for name, tensor in self._inputs().items()}
      self._check_boundary(self._pre, phase="pre_step")
    yield
    with self._stream_context(), torch.no_grad():
      self._update_capacity()
      self._check_boundary(self._outputs(), phase="post_step")

  def _check_boundary(self, values: dict[str, torch.Tensor], *, phase: str) -> None:
    nonfinite_masks = _nonfinite_masks(values, self.num_envs)
    magnitude_masks = _mujoco_bad_state_masks(values, self.num_envs)
    masks = {name: mask | magnitude_masks.get(name, False) for name, mask in nonfinite_masks.items()}
    bad = torch.stack(list(masks.values())).any(dim=0)
    if not bad.any().item():
      return
    env_ids = bad.nonzero().flatten().cpu().tolist()
    selected = env_ids[:self.max_envs_to_dump]
    self._dumped = True
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    self.failure_dir = self.output_dir / f"failure_{stamp}_rank{self.rank}_pid{os.getpid()}"
    self.failure_dir.mkdir()
    description = _describe_nonfinite(values, selected)
    magnitude_description = _describe_mujoco_bad_state(values, selected)
    nonfinite_ids = {name: mask.nonzero().flatten().cpu().tolist()
                     for name, mask in nonfinite_masks.items() if mask.any().item()}
    magnitude_ids = {name: mask.nonzero().flatten().cpu().tolist()
                     for name, mask in magnitude_masks.items() if mask.any().item()}
    kinds = (["nonfinite"] if nonfinite_ids else []) + (["mujoco_bad_state"] if magnitude_ids else [])
    first_field = next(name for name, mask in masks.items() if mask.any().item())
    # This is the first observed boundary. Field order does not establish the
    # internal order of failures inside a single MuJoCo physics kernel/step.
    summary = {**self.runtime, "phase": phase, "attempted_physics_step": self.step_counter,
               "history_last_pre_step_index": self.step_counter-1,
               "failure_env_ids": env_ids, "failure_kinds": kinds,
               # Legacy nan_viz/replay key denotes highlighted failure worlds;
               # failure_kinds distinguishes actual NaN from finite bad state.
               "nan_env_ids": env_ids, "nan_env_ids_is_legacy_failure_alias": True,
               "dumped_env_ids": selected,
               "first_reported_field": first_field,
               "field_order_is_not_internal_causal_order": True,
               "nonfinite": description,
               "nonfinite_field_env_ids": nonfinite_ids,
               "mujoco_bad_state": magnitude_description,
               "mujoco_bad_state_field_env_ids": magnitude_ids,
               "capture_complete": False}
    _write_json(self.failure_dir / "summary.json", summary)
    self._dump_failure(summary, selected)
    summary["capture_complete"] = True
    _write_json(self.failure_dir / "summary.json", summary)
    pointer = {"failure_dir": str(self.failure_dir.resolve()), "summary": str((self.failure_dir / "summary.json").resolve())}
    _write_json(self.output_dir / f"nan_failure_latest_rank{self.rank}.json", pointer)
    print(f"[NaNDiagnostics] {phase} {'/'.join(kinds)} {first_field}; envs={env_ids[:10]}; "
          f"physics_step={self.step_counter}; saved={self.failure_dir}", flush=True)
    raise NanDiagnosticError(f"[NaNDiagnostics] Saved first invalid {phase} boundary to {self.failure_dir}")

  def _dump_history(self, directory: Path, env_ids: list[int], nan_env_ids: list[int]) -> None:
    arrays = {}
    for item in self.buffer:
      states = np.empty((len(env_ids), self.state_size))
      for index, env_id in enumerate(env_ids):
        for name in ("qpos", "qvel", "act", "mocap_pos", "mocap_quat"):
          if name in item:
            getattr(self.mj_data, name)[:] = item[name][env_id].cpu().numpy()
        mujoco.mj_getState(self.mj_model, self.mj_data, states[index], self.state_spec)
      arrays[f"states_step_{item['step']:06d}"] = states
    arrays["_metadata"] = np.array({"num_envs_total": self.num_envs,
      "num_envs_dumped": len(env_ids), "nan_env_ids": nan_env_ids, "dumped_env_ids": env_ids,
      "state_spec": self.state_spec, "state_size": self.state_size,
      "buffer_size": len(self.buffer), "detection_step": self.step_counter,
      "model_file": "model.mjb", "note": "Pre-step physics history; complete latest inputs in pre_step.npz"}, dtype=object)
    mujoco.mj_saveModel(self.mj_model, str(directory / "model.mjb"), None)
    np.savez_compressed(directory / "nan_dump.npz", **arrays)

  def _dump_failure(self, summary: dict, env_ids: list[int]) -> None:
    directory, sim = self.failure_dir, self.env.sim
    np.savez_compressed(directory / "pre_step.npz",
                        **{n: t[env_ids].cpu().numpy() for n, t in self._pre.items()})
    outputs, output_layout = _export_struct(sim.wp_data, env_ids, self.num_envs, model=False)
    np.savez_compressed(directory / "post_step.npz", **outputs)
    model_arrays, model_layout = _export_struct(sim.wp_model, env_ids, self.num_envs, model=True,
                                                expanded_fields=sim.expanded_fields)
    summary["expanded_model_fields"] = sorted(sim.expanded_fields)
    np.savez_compressed(directory / "runtime_model.npz", **model_arrays)
    _write_json(directory / "array_layout.json", {"post_step": output_layout, "runtime_model": model_layout,
                "model_constants": _model_constants(sim.wp_model)})
    self._dump_history(directory, env_ids, summary["nan_env_ids"])
    self._dump_contacts(summary, env_ids)
    self._dump_context(summary, env_ids)
    data = sim.wp_data
    capacities = {n: int(getattr(data, n)) for n in CAPACITY_FIELDS if hasattr(data, n)}
    count = int(_warp_tensor(data.nacon).item())
    nefc = _warp_tensor(data.nefc).cpu().numpy()
    overflow = self._overflow_seen.cpu().numpy()
    np.savez_compressed(directory / "capacity.npz", nefc_all_worlds=nefc, overflow_seen_all_worlds=overflow)
    summary["capacity"] = {**capacities, "nacon": count,
      "nacon_exceeds_allocation": count > data.naconmax,
      "nefc_max": int(nefc.max()), "nefc_exceeds_allocation_envs": np.flatnonzero(nefc > data.njmax).tolist(),
      "peak_nacon_observed": int(self._peak_contacts.item()),
      "peak_nefc_observed": int(self._peak_constraints.item()),
      "overflow_seen_envs": np.flatnonzero(overflow).tolist()}
    if hasattr(data, "overflow"):
      summary["capacity"]["overflow_current_dumped_worlds"] = _warp_tensor(data.overflow)[env_ids].cpu().tolist()

  def _dump_contacts(self, summary: dict, env_ids: list[int]) -> None:
    data = self.env.sim.wp_data
    count = int(_warp_tensor(data.nacon).item())
    stored = min(count, data.naconmax)  # Cannot read beyond the allocated buffer.
    world = _warp_tensor(data.contact.worldid)[:stored]
    selected = torch.isin(world, torch.tensor(env_ids, device=world.device)).nonzero().flatten()
    arrays, unallocated = {}, []
    for name, value, _ in _warp_fields(data.contact):
      tensor = _warp_tensor(value)
      if value.shape[0] == 0:
        # Optional contact fields may have no allocation in this backend mode.
        arrays[name] = tensor.cpu().numpy()
        unallocated.append(name)
      else:
        arrays[name] = tensor[selected].cpu().numpy()
    arrays["global_contact_index"] = selected.cpu().numpy()
    np.savez_compressed(self.failure_dir / "contacts.npz", **arrays)
    summary["contacts"] = {"global_requested_count": count, "global_readable_count": stored,
                           "dumped_contact_count": len(selected), "unallocated_fields": unallocated,
                           "source": "live solver contacts at captured boundary, not recomputed",
                           "interpretation": "previous solve for pre_step; failing solve for post_step"}
    names = {}
    for geom_id in np.unique(arrays["geom"]):
      if geom_id >= 0:
        names[str(int(geom_id))] = mujoco.mj_id2name(self.mj_model, mujoco.mjtObj.mjOBJ_GEOM, int(geom_id))
    summary["contact_geom_names"] = names

  def _dump_context(self, summary: dict, env_ids: list[int]) -> None:
    env = self.env
    context = {"episode_length_buf": env.episode_length_buf[env_ids].cpu().numpy(),
               "action": env.action_manager.action[env_ids].cpu().numpy(),
               "previous_action": env.action_manager.prev_action[env_ids].cpu().numpy()}
    for name, entity in env.scene.entities.items():
      for target in ("joint_pos_target", "joint_vel_target", "joint_effort_target"):
        context[f"entity.{name}.{target}"] = getattr(entity.data, target)[env_ids].cpu().numpy()
    for name in env.command_manager.active_terms:
      context[f"command.{name}"] = env.command_manager.get_command(name)[env_ids].cpu().numpy()
    terrain = env.scene.terrain
    if terrain is not None:
      for name in ("terrain_levels", "terrain_types", "env_origins"):
        if hasattr(terrain, name):
          context[name] = getattr(terrain, name)[env_ids].cpu().numpy()
    if hasattr(env.cfg, "lp_acrl"):
      from src.tasks.velocity.mdp.lp_acrl_terms import controller
      course = controller(env)
      initial_states = getattr(course, "initial_states", None)
      if initial_states is not None:
        context["lp_initial_pose_ids"] = initial_states.selected_pose[env_ids].cpu().numpy()
        summary["lp_initial_state_distribution"] = initial_states.signature
      context["lp_task_ids"] = course.task_ids[env_ids].cpu().numpy()
      summary["lp_tasks"] = [{"env_id": env_id, "task_id": int(course.task_ids[env_id]),
        **vars(course.sampler.tasks[int(course.task_ids[env_id])])} for env_id in env_ids
        if int(course.task_ids[env_id]) >= 0]
    bank = getattr(env, "_task_terrain_bank", None)
    if bank is not None:
      summary["terrain_bank"] = bank.provenance()
    summary["environment_counters"] = {"common_step_counter": env.common_step_counter,
      "episode_lengths_are_before_current_step_increment": True,
      "physics_substep_1based": (env._sim_step_counter-1) % env.cfg.decimation + 1,
      "environment_physics_counter": env._sim_step_counter}
    np.savez_compressed(self.failure_dir / "environment.npz", **context)
    if self.runner is not None:
      transition = self.runner.alg.transition
      if transition.observations is not None:
        np.savez_compressed(self.failure_dir / "policy_observations.npz",
          **{name: tensor[env_ids].cpu().numpy() for name, tensor in transition.observations.items()})
      torch.save({"diagnostic_only": True, "runner_iteration_attribute": self.runner.current_learning_iteration,
                  "algorithm": self.runner.alg.save()}, self.failure_dir / "algorithm_at_failure.pt")
      summary["runner_current_learning_iteration_attribute"] = self.runner.current_learning_iteration
      summary["runner_iteration_note"] = "Updated after a learning iteration; may still be its initial/resume value. Not an exact failing-rollout index"


def install_nan_diagnostics(env, *, task_id: str, log_dir: Path, rank: int = 0):
  """Use the simulator's existing guard injection point; no global patches."""
  if not env.cfg.sim.nan_guard.enabled:
    return None
  guard = TrainingNanGuard(env, task_id=task_id, log_dir=log_dir, rank=rank)
  env.sim.nan_guard = guard
  print(f"[NaNDiagnostics] Detailed pre/post capture enabled; output={guard.output_dir}", flush=True)
  return guard
