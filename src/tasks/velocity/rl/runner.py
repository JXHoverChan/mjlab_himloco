import csv
import json
import hashlib
import os
import signal
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import torch
import wandb
from rsl_rl.utils import check_nan

from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.exporter_utils import (
  attach_metadata_to_onnx,
  get_base_metadata,
)
from mjlab.rl.runner import MjlabOnPolicyRunner


class VelocityOnPolicyRunner(MjlabOnPolicyRunner):
  env: RslRlVecEnvWrapper

  def _lp_controller(self):
    env = self.env.unwrapped
    if not hasattr(env.cfg, "lp_acrl"):
      return None
    from src.tasks.velocity.mdp.lp_acrl_terms import controller
    return controller(env)

  def save(self, path: str, infos=None):
    course = self._lp_controller()
    if course is not None:
      # MjlabOnPolicyRunner overwrites infos["env_state"], so use a separate key.
      infos = {**(infos or {}), "lp_acrl": course.state_dict()}
    super().save(path, infos)
    if course is not None:
      sampler = course.sampler
      with (Path(path).parent / "lp_acrl_tasks.csv").open("w", newline="") as stream:
        columns = ["task_id", "terrain", "level", "command_index", "active", "samples",
                   "windows", "partial_count", "progress", "probability", "estimate_age"]
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for i, task in enumerate(sampler.tasks):
          writer.writerow({"task_id": i, **asdict(task), "active": int(sampler.active_mask[i]),
                           "samples": int(sampler.samples[i]),
                           "windows": int(sampler.windows[i]),
                           "partial_count": int(sampler.partial_count[i]),
                           "progress": float(sampler.progress[i]),
                           "probability": float(sampler.probabilities[i]),
                           "estimate_age": sampler.clock - int(sampler.last_update[i])})
      if self.logger.logger_type == "tensorboard" and self.logger.writer is not None:
        from .lp_visualization import write_lp_probability_heatmaps
        write_lp_probability_heatmaps(
          self.logger.writer, sampler, iteration=self.current_learning_iteration
        )
    policy_path = str(Path(path).parent) + os.sep
    filename = "policy.onnx"
    self.export_policy_to_onnx(policy_path, filename)
    run_name: str = (
      wandb.run.name if self.logger.logger_type == "wandb" and wandb.run else "local"
    )  # type: ignore[assignment]
    onnx_path = os.path.join(policy_path, filename)
    metadata = get_base_metadata(self.env.unwrapped, run_name)
    attach_metadata_to_onnx(onnx_path, metadata)
    if self.logger.logger_type in ["wandb"]:
      wandb.save(policy_path + filename, base_path=os.path.dirname(policy_path))

    if course is not None and self.env.unwrapped.cfg.lp_acrl.initial_state_profile == "terrain_poses_v1":
      # Durable event only AFTER checkpoint, curriculum CSV and ONNX finish.
      # Consumers must still verify its checksum/counters, not infer success
      # from an open .pt file or a filename that is still being written.
      event = {"checkpoint": str(Path(path).resolve()),
               "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
               "completed_updates": self.alg.completed_learning_iterations,
               "initial_state_key": None if course.initial_states is None else course.initial_states.signature["key"],
               "nan_guard_enabled": self.env.unwrapped.cfg.sim.nan_guard.enabled,
               "guard_class": type(self.env.unwrapped.sim.nan_guard).__name__}
      destination = Path(path).parent / "checkpoint_complete.json"
      temp = destination.with_suffix(".json.tmp")
      temp.write_text(json.dumps(event, indent=2)+"\n")
      temp.replace(destination)

  def load(self, path, load_cfg=None, strict=True, map_location=None):
    course = self._lp_controller()
    if course is not None:
      # Validate before touching actor/optimizer parameters.
      from src.tasks.velocity.mdp.lp_acrl import LearningProgressSampler
      package = torch.load(path, map_location="cpu", weights_only=False)
      state = (package.get("infos") or {}).get("lp_acrl")
      if state is None:
        raise ValueError("LP resume requires matching curriculum state; start a new run for old weights")
      candidate = LearningProgressSampler(course.settings, context=course.sampler.contract["context"])
      migrated_staged_state = candidate.load_state_dict(state)
      del package, candidate
    infos = super().load(path, load_cfg, strict, map_location)
    if course is not None:
      course.load_state_dict(infos["lp_acrl"])
      if migrated_staged_state:
        print("[LP-ACRL] Migrated staged v2 checkpoint: preserving per-task score history, "
              "enabling the full task catalogue, and recomputing sampling probabilities.")
      # Do not pretend to restore uncheckpointed simulator/history state.
      self.env.reset()
    return infos

  def load_warm_start(
    self,
    path: str,
    *,
    load_critic: bool = True,
    strict: bool = True,
    map_location: str | None = None,
  ) -> dict:
    """Load neural weights from a prior run with fresh optimizer, iteration=0, and fresh LP-ACRL."""
    prev_step_counter = getattr(self.env.unwrapped, "common_step_counter", 0)
    load_cfg = {
      "actor": True,
      "critic": bool(load_critic),
      "target_encoder": True,
      "prototypes": True,
      "optimizer": False,
      "encoder_optimizer": False,
      "iteration": False,
      "rnd": False,
    }
    device_attr = getattr(self, "device", None)
    resolved_map_location = (
      str(device_attr) if (map_location is None and device_attr is not None) else map_location
    )
    infos = super().load(
      path, load_cfg=load_cfg, strict=strict, map_location=resolved_map_location
    )
    self.env.unwrapped.common_step_counter = prev_step_counter
    self.current_learning_iteration = 0
    if hasattr(self.alg, "completed_learning_iterations"):
      self.alg.completed_learning_iterations = 0
    self.alg._kl_grace_remaining = int(getattr(self.alg, "resume_kl_grace_iters", 0))
    self.env.reset()
    print(
      f"[INFO] Warm-started weights from {path} "
      f"(load_critic={load_critic}, kl_grace={self.alg._kl_grace_remaining}, "
      f"lr={getattr(self.alg, 'learning_rate', None)}, "
      f"enc_lr={getattr(self.alg, 'encoder_learning_rate', None)}; "
      f"fresh optimizer & LP-ACRL)",
      flush=True,
    )
    return infos

  def configure_agile_pause(
    self,
    *,
    pause_file: str | Path | None = None,
    pause_state_file: str | Path | None = None,
    target_total_iterations: int | None = None,
    install_signals: bool = True,
  ) -> None:
    """Enable end-of-iteration checkpointed pause on sentinel file or signal."""
    self._agile_pause_cfg = {
      "pause_file": Path(pause_file).expanduser().resolve() if pause_file else None,
      "pause_state_file": (
        Path(pause_state_file).expanduser().resolve() if pause_state_file else None
      ),
      "target_total_iterations": target_total_iterations,
      "install_signals": bool(install_signals),
    }

  def _resolve_agile_pause_cfg(self) -> dict | None:
    cfg = getattr(self, "_agile_pause_cfg", None)
    if cfg is not None:
      return cfg
    env_pause = os.environ.get("HIMLOCO_PAUSE_FILE")
    env_state = os.environ.get("HIMLOCO_PAUSE_STATE_FILE")
    if not env_pause and not env_state:
      return None
    raw_total = os.environ.get("HIMLOCO_TARGET_TOTAL_ITERATIONS")
    target_total = int(raw_total) if raw_total else None
    return {
      "pause_file": Path(env_pause).expanduser().resolve() if env_pause else None,
      "pause_state_file": Path(env_state).expanduser().resolve() if env_state else None,
      "target_total_iterations": target_total,
      "install_signals": True,
    }

  @staticmethod
  def _write_json_atomic(destination: Path, payload: dict) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, destination)

  def _write_pause_state(
    self,
    *,
    status: str,
    reason: str,
    ckpt_path: Path | None,
    paused_iteration: int,
    total_it: int,
    target_total_iterations: int | None,
    pause_state_file: Path | None,
  ) -> dict:
    completed_attr = getattr(self.alg, "completed_learning_iterations", None)
    if isinstance(completed_attr, int) and not isinstance(completed_attr, bool):
      completed_updates = completed_attr
    else:
      completed_updates = paused_iteration + 1
    target = target_total_iterations if target_total_iterations is not None else total_it
    remaining = max(0, int(target) - int(completed_updates))
    effective_status = "completed" if status == "paused" and remaining == 0 else status
    ckpt_str = str(ckpt_path.resolve()) if ckpt_path is not None else None
    ckpt_sha256 = (
      hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
      if ckpt_path is not None and ckpt_path.is_file()
      else None
    )
    run_dir = str(Path(self.logger.log_dir).resolve()) if self.logger.log_dir else None
    payload = {
      "schema": "himloco-agile-pause-v1",
      "status": effective_status,
      "updated_at_utc": datetime.now(timezone.utc).isoformat(),
      "reason": reason,
      "pid": os.getpid(),
      "run_dir": run_dir,
      "checkpoint": ckpt_str,
      "checkpoint_sha256": ckpt_sha256,
      "paused_iteration": int(paused_iteration),
      "completed_updates": int(completed_updates),
      "target_total_iterations": int(target),
      "remaining_iterations": int(remaining),
    }
    if run_dir is not None:
      self._write_json_atomic(Path(run_dir) / "pause_checkpoint.json", payload)
    if pause_state_file is not None:
      self._write_json_atomic(pause_state_file, payload)
    print(
      f"[AGILE-PAUSE] status={effective_status} reason={reason} "
      f"iter={paused_iteration} completed={completed_updates}/{target} "
      f"remaining={remaining} checkpoint={ckpt_str}",
      flush=True,
    )
    return payload

  def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
    pause_cfg = self._resolve_agile_pause_cfg()
    rollout_chunks = int(self.cfg["algorithm"].get("rollout_chunks", 1))
    if pause_cfg is None and rollout_chunks == 1:
      return super().learn(num_learning_iterations, init_at_random_ep_len)
    if rollout_chunks < 1:
      raise ValueError(f"rollout_chunks must be >= 1, got {rollout_chunks}")

    pause_file: Path | None = pause_cfg["pause_file"] if pause_cfg else None
    pause_state_file: Path | None = pause_cfg["pause_state_file"] if pause_cfg else None
    target_total_iterations: int | None = (
      pause_cfg["target_total_iterations"] if pause_cfg else None
    )
    signal_reason: list[str] = []
    prior_handlers: dict[int, object] = {}

    if pause_cfg is not None and pause_cfg.get("install_signals", True):
      import threading

      if threading.current_thread() is threading.main_thread():
        for sig_name in ("SIGUSR1", "SIGTERM"):
          sig = getattr(signal, sig_name, None)
          if sig is None:
            continue
          prior_handlers[sig] = signal.getsignal(sig)

          def _on_signal(_signum, _frame, _name=sig_name):
            if not signal_reason:
              signal_reason.append(f"signal:{_name}")

          signal.signal(sig, _on_signal)

    orig_logger_cfg = getattr(self.logger, "cfg", None)
    try:
      if init_at_random_ep_len:
        self.env.episode_length_buf = torch.randint_like(
          self.env.episode_length_buf, high=int(self.env.max_episode_length)
        )

      if rollout_chunks > 1 and orig_logger_cfg is not None:
        # Preserve self.cfg["num_steps_per_env"] verbatim while reporting total
        # steps per virtual-batch iteration (e.g., 4 x 24 x 4096 = 393,216).
        self.logger.cfg = {
          **orig_logger_cfg,
          "num_steps_per_env": int(self.cfg["num_steps_per_env"]) * rollout_chunks,
        }

      obs = self.env.get_observations().to(self.device)
      self.alg.train_mode()
      if self.is_distributed:
        print(f"Synchronizing parameters for rank {self.gpu_global_rank}...")
        self.alg.broadcast_parameters()

      self.logger.init_logging_writer()

      start_it = self.current_learning_iteration
      total_it = start_it + num_learning_iterations
      paused_early = False

      for it in range(start_it, total_it):
        start = time.time()
        with torch.inference_mode():
          for _chunk in range(rollout_chunks):
            for _ in range(self.cfg["num_steps_per_env"]):
              actions = self.alg.act(obs)
              obs, rewards, dones, extras = self.env.step(actions.to(self.env.device))
              if self.cfg.get("check_for_nan", True):
                check_nan(obs, rewards, dones)
              obs, rewards, dones = (
                obs.to(self.device),
                rewards.to(self.device),
                dones.to(self.device),
              )
              self.alg.process_env_step(obs, rewards, dones, extras)
              intrinsic_rewards = (
                self.alg.intrinsic_rewards if self.cfg["algorithm"]["rnd_cfg"] else None
              )
              self.logger.process_env_step(rewards, dones, extras, intrinsic_rewards)

            if rollout_chunks > 1:
              self.alg.compute_returns(obs, normalize_advantages=False)
              self.alg.commit_rollout_chunk()
            else:
              self.alg.compute_returns(obs)

          if rollout_chunks > 1:
            self.alg.finalize_rollout_chunks()

          stop = time.time()
          collect_time = stop - start
          start = stop

        loss_dict = self.alg.update()
        stop = time.time()
        learn_time = stop - start
        self.current_learning_iteration = it

        self.logger.log(
          it=it,
          start_it=start_it,
          total_it=total_it,
          collect_time=collect_time,
          learn_time=learn_time,
          loss_dict=loss_dict,
          learning_rate=self.alg.learning_rate,
          action_std=self.alg.get_policy().output_std,
          rnd_weight=self.alg.rnd.weight if self.cfg["algorithm"]["rnd_cfg"] else None,
        )

        saved_this_iter = False
        if self.logger.writer is not None and it % self.cfg["save_interval"] == 0:
          self.save(os.path.join(self.logger.log_dir, f"model_{it}.pt"))
          saved_this_iter = True

        pause_reason: str | None = signal_reason[0] if signal_reason else None
        if pause_reason is None and pause_file is not None and pause_file.exists():
          pause_reason = f"pause_file:{pause_file}"

        if pause_reason is not None and pause_cfg is not None:
          ckpt_dir = Path(self.logger.log_dir or ".")
          ckpt_path = (ckpt_dir / f"model_{it}.pt").resolve()
          if not saved_this_iter:
            self.save(str(ckpt_path))
          if self.logger.writer is not None:
            self.logger.stop_logging_writer()
          self._write_pause_state(
            status="paused",
            reason=pause_reason,
            ckpt_path=ckpt_path,
            paused_iteration=it,
            total_it=total_it,
            target_total_iterations=target_total_iterations,
            pause_state_file=pause_state_file,
          )
          paused_early = True
          break

      if not paused_early:
        ckpt_dir = Path(self.logger.log_dir or ".")
        ckpt_path = (ckpt_dir / f"model_{self.current_learning_iteration}.pt").resolve()
        if self.logger.writer is not None:
          self.save(str(ckpt_path))
          self.logger.stop_logging_writer()
        elif total_it > start_it and not ckpt_path.is_file():
          self.save(str(ckpt_path))
        if pause_cfg is not None:
          self._write_pause_state(
            status="completed",
            reason="completed",
            ckpt_path=ckpt_path if ckpt_path.is_file() else None,
            paused_iteration=self.current_learning_iteration,
            total_it=total_it,
            target_total_iterations=target_total_iterations,
            pause_state_file=pause_state_file,
          )
    finally:
      if rollout_chunks > 1 and orig_logger_cfg is not None:
        self.logger.cfg = orig_logger_cfg
      for sig, prior in prior_handlers.items():
        signal.signal(sig, prior)
