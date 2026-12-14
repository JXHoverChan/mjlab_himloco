"""Inference-only execution of terrain-family tracking cells, in bounded batches."""

from pathlib import Path
import shutil
import time

import numpy as np
import torch
from tensordict import TensorDict

from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.os import dump_yaml
from mjlab.utils.torch import configure_torch_backends

from src.benchmarks.blind_loco.environment import validate_observation
from src.benchmarks.blind_loco.metrics import tracking_errors
from src.benchmarks.blind_loco.policy import load_policy, sha_file, state_sha
from src.benchmarks.blind_loco.protocol import digest
from src.benchmarks.blind_loco.report import write_json
from src.benchmarks.blind_loco.runner import ROOT, array_sha, compiled_physics_sha, now, software_snapshot

from .protocol import (DURATION_SECONDS, PATCH_SIZE, SETTLE_SECONDS, STEP_DT,
                       command_sha, conditions, contract, execution_sha, terrain_bank, test_plan)
from src.tasks.velocity.mdp.epte import EpteAccumulator, EpteConfig
from . import epte_results
from .results import SCHEMA, create_report, open_results, store
from .terrains import make_environment_cfg, spawn_offsets


@torch.inference_mode()
def evaluate_batch(env, actor, condition, tests, repeat, seed, bank, begin, clip_actions, output):
  """Each logical trial ends at first failure; internal resets never add samples."""
  commands, xy_offsets, levels, types = test_plan(condition, tests, repeat, seed)
  n = env.num_envs
  count = min(n, tests-begin)
  selected = np.arange(begin, begin+n).clip(max=tests-1)
  command_array = commands[selected]
  offsets = spawn_offsets(bank, types[selected], xy_offsets[selected])
  command_term = env.command_manager.get_term("twist")
  settle_steps = round(SETTLE_SECONDS/STEP_DT)
  planned = round(DURATION_SECONDS/STEP_DT)
  schedule = torch.zeros(n, settle_steps+planned+1, 3, device=env.device)
  schedule[:, settle_steps:, :] = torch.as_tensor(command_array, device=env.device)[:, None, :]
  command_term.schedule = schedule
  command_term.active.fill_(True)
  terrain = env.scene.terrain
  terrain.terrain_types[:] = torch.as_tensor(types[selected], device=env.device)
  terrain.terrain_levels[:] = 0
  terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
  env.benchmark_initial_offsets = torch.as_tensor(offsets, device=env.device)
  env.benchmark_initial_pitch = torch.zeros(n, device=env.device)
  values, _ = env.reset(seed=seed+repeat)
  obs = TensorDict(values, batch_size=[n])
  validate_observation(obs, actor.history_length)
  qpos, qvel = env.sim.data.qpos.cpu().numpy(), env.sim.data.qvel.cpu().numpy()
  initial = [array_sha(qpos[i], qvel[i]) for i in range(count)]
  active = torch.arange(n, device=env.device) < count
  command_term.active.copy_(active)
  failed_ever = torch.zeros(n, dtype=torch.bool, device=env.device)
  flags = {name: torch.zeros_like(active) for name in ("tilt", "thigh_contact", "patch_exit", "numerical")}
  linear_sum = torch.zeros(n, device=env.device, dtype=torch.float64)
  angular_sum = torch.zeros_like(linear_sum)
  samples = torch.zeros(n, device=env.device, dtype=torch.long)
  end_time = torch.zeros(n, device=env.device)
  epte = EpteAccumulator(n, planned, env.device)
  epte.clear(slice(None))
  robot, thighs = env.scene["robot"], env.scene["thigh"]
  started = time.perf_counter()
  for step in range(settle_steps+planned):
    valid = active.clone()
    command = command_term.command.clone()
    if step in (0, settle_steps) and not torch.equal(obs["actor"][valid, -1, 6:9], command[valid]):
      raise RuntimeError("Command/history alignment mismatch")
    actions = actor(obs)
    if not torch.isfinite(actions[valid]).all():
      np.savez_compressed(output/f"policy_nonfinite_{condition.name}_{repeat}_{begin}_{step}.npz",
                          observation=obs["actor"][valid].cpu().numpy(), action=actions[valid].cpu().numpy())
      raise FloatingPointError("Policy emitted nonfinite actions; raw inputs/actions saved")
    if clip_actions is not None:
      actions = actions.clamp(-clip_actions, clip_actions)
    values, _, _, _, _ = env.step(torch.where(valid[:, None], actions, 0.))
    obs = TensorDict(values, batch_size=[n])
    velocity, yaw = robot.data.root_link_lin_vel_b[:, :2], robot.data.root_link_ang_vel_b[:, 2]
    finite = (torch.isfinite(env.sim.data.qpos).all(-1) & torch.isfinite(env.sim.data.qvel).all(-1)
              & torch.isfinite(obs["actor"]).flatten(1).all(-1)
              & torch.isfinite(velocity).all(-1) & torch.isfinite(yaw))
    event = {
      "tilt": robot.data.projected_gravity_b[:, 2] > -np.cos(np.deg2rad(70.)),
      "thigh_contact": torch.linalg.vector_norm(thighs.data.force, dim=-1).reshape(n, -1).max(-1).values > 1.,
      "patch_exit": ((robot.data.root_link_pos_w[:, :2]-env.scene.env_origins[:, :2]).abs() > PATCH_SIZE/2-.5).any(-1),
      "numerical": ~finite,
    }
    fail = valid & torch.stack(tuple(event.values())).any(0)
    for name, mask in event.items():
      flags[name] |= fail & mask
    if (valid & ~finite).any():
      bad = (valid & ~finite).nonzero().flatten()
      np.savez_compressed(output/f"physics_nonfinite_{condition.name}_{repeat}_{begin}_{step}.npz",
                          ids=(bad+begin).cpu().numpy(), qpos=env.sim.data.qpos[bad].cpu().numpy(),
                          qvel=env.sim.data.qvel[bad].cpu().numpy())
    epte.invalid |= valid & ~finite
    if step >= settle_steps:
      epte.update(velocity, yaw, command, fail, mask=valid)
    elapsed = max(0., (step-settle_steps+1)*STEP_DT)
    if step >= settle_steps:
      xy, angular = tracking_errors(velocity, yaw, command)
      usable = valid & finite
      linear_sum += torch.where(usable, xy.double(), 0.)
      angular_sum += torch.where(usable, angular.double(), 0.)
      samples += usable.long()
    deadline = valid & (step == settle_steps+planned-1)
    finished = fail | deadline
    failed_ever |= fail
    end_time[finished] = elapsed
    active &= ~finished
    command_term.active.copy_(active)
    reset_ids = (finished | (~finite & ~active)).nonzero().flatten()
    if reset_ids.numel():
      values, _ = env.reset(env_ids=reset_ids)
      obs = TensorDict(values, batch_size=[n])
    if not active.any():
      break
  if active.any():
    raise RuntimeError("Unfinished logical trials")
  counts = samples.cpu().tolist()
  linear, angular = linear_sum.cpu().tolist(), angular_sum.cpu().tolist()
  failure = {key: value.cpu().tolist() for key, value in flags.items()}
  survival, endings = (~failed_ever).cpu().tolist(), end_time.cpu().tolist()
  rows = []
  for i in range(count):
    rows.append({"condition": condition.name, "repeat": repeat, "test": begin+i,
                 "level": int(levels[begin+i]), "terrain": bank[types[begin+i]]["name"],
                 "initial_sha": initial[i], "command_sha": command_sha(command_array[i]),
                 **dict(zip(("cmd_vx", "cmd_vy", "cmd_yaw"), map(float, command_array[i]))),
                 "linear_error": linear[i]/counts[i] if counts[i] else None,
                 "angular_error": angular[i]/counts[i] if counts[i] else None,
                 "samples": counts[i], "survival": int(survival[i]),
                 "failure": ",".join(name for name in flags if failure[name][i]), "end_time_s": endings[i]})
  epte_results.attach_rows(rows, epte)
  return rows, time.perf_counter()-started


def run_benchmark(checkpoint, output, label="HIM baseline", tests=4096, repeats=5, batch_size=512,
                  seed=20261010, device="cuda:0", terrain_types=None):
  from .protocol import TERRAIN_TYPES
  terrain_types = TERRAIN_TYPES if terrain_types is None else tuple(terrain_types)
  protocol = contract(tests, repeats, seed, terrain_types)
  if batch_size < 1 or batch_size > tests:
    raise ValueError("batch_size must be in [1, tests]")
  output, checkpoint = Path(output).resolve(), Path(checkpoint).resolve()
  output.mkdir(parents=True, exist_ok=True)
  if any(path.name not in ("command.json", "benchmark.log") for path in output.iterdir()):
    raise FileExistsError("Refusing to overwrite an existing evaluation directory")
  configure_torch_backends()
  from src.tasks.velocity.mdp.observations import apply_saved_phase_observation

  actor, history, checkpoint_info = load_policy(checkpoint, device)
  saved_env_path = checkpoint.parent / "params" / "env.yaml"
  original = state_sha(actor)
  snapshot, _ = software_snapshot(device)
  sources = {str(path.relative_to(ROOT)): sha_file(path) for path in Path(__file__).parent.glob("*.py")}
  sources["scripts/benchmark_him_tracking.py"] = sha_file(ROOT/"scripts/benchmark_him_tracking.py")
  sources["src/tasks/velocity/mdp/epte.py"] = sha_file(ROOT/"src/tasks/velocity/mdp/epte.py")
  sources["src/tasks/velocity/mdp/observations.py"] = sha_file(ROOT/"src/tasks/velocity/mdp/observations.py")
  for name in ("src/tasks/__init__.py", "src/tasks/velocity/mdp/__init__.py"):
    sources[name] = sha_file(ROOT/name)
  snapshot["source_sha256"].update(sources)
  manifest = {"status": "running", "started": now(), "label": label, "checkpoint": checkpoint_info,
              "protocol": protocol, "protocol_sha256": digest(protocol), "batch_size": batch_size,
              "execution_sha256": execution_sha(snapshot, batch_size),
              "software": snapshot, "epte_contract": EpteConfig().contract(), "compiled_physics": {}, "policy_unchanged": None, "trials": 0}
  write_json(output/"protocol.json", protocol)
  write_json(output/"manifest.json", manifest)
  for relative in snapshot["source_sha256"] | snapshot["robot_asset_sha256"]:
    destination = output/"source_snapshot"/relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT/relative, destination)
  shutil.copyfile(checkpoint_info["agent_config"], output/"agent_config.yaml")
  database = output/"trials.sqlite"
  if database.exists():
    raise FileExistsError("Refusing to overwrite existing trial database")
  db = open_results(database)
  db.executescript(SCHEMA)
  try:
    for kind in terrain_types:
      bank = terrain_bank(kind)
      cfg = make_environment_cfg(bank, batch_size, history, seed)
      phase_mode = apply_saved_phase_observation(
        cfg, saved_env_path if saved_env_path.is_file() else None
      )
      manifest["phase_mode"] = phase_mode
      dump_yaml(output/f"env_{kind}.yaml", cfg)
      print(f"[HIM TRACKING] build {kind}: physical worlds={batch_size}, tests={tests}, trials/test={repeats}", flush=True)
      env = ManagerBasedRlEnv(cfg, device=device)
      try:
        if abs(env.step_dt-STEP_DT) > 1e-12:
          raise RuntimeError("Control dt mismatch")
        manifest["compiled_physics"][kind] = compiled_physics_sha(env.sim.mj_model)
        for condition in conditions((kind,)):
          for repeat in range(repeats):
            for begin in range(0, tests, batch_size):
              rows, seconds = evaluate_batch(env, actor, condition, tests, repeat, seed, bank, begin,
                                              checkpoint_info["clip_actions"], output)
              store(db, rows)
              manifest["trials"] += len(rows)
              write_json(output/"manifest.json", manifest)
              print(f"[HIM TRACKING] {condition.name} repeat={repeat+1}/{repeats} "
                    f"tests={begin+len(rows)}/{tests} survival={np.mean([r['survival'] for r in rows]):.3f} "
                    f"seconds={seconds:.1f} total_trials={manifest['trials']}", flush=True)
      finally:
        env.close()
    manifest["policy_unchanged"] = state_sha(actor) == original
    if not manifest["policy_unchanged"] or sha_file(checkpoint) != checkpoint_info["sha256"]:
      raise RuntimeError("Policy or checkpoint changed during evaluation")
    expected = len(protocol["conditions"])*tests*repeats
    if manifest["trials"] != expected:
      raise RuntimeError("Incomplete evaluation")
    manifest.update(status="complete", finished=now())
    create_report(output, db, manifest)
    write_json(output/"manifest.json", manifest)
    db.close()
    write_json(output/"artifact_manifest.json", {
      str(path.relative_to(output)): sha_file(path) for path in output.rglob("*")
      if path.is_file() and path.name not in ("benchmark.log", "artifact_manifest.json")})
    print(f"[HIM TRACKING] COMPLETE {expected} trials, report={output/'report.md'}", flush=True)
    return manifest
  except BaseException as exc:
    manifest.update(status="failed", finished=now(), error=f"{type(exc).__name__}: {exc}")
    write_json(output/"manifest.json", manifest)
    db.close()
    raise
