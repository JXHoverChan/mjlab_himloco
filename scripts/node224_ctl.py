#!/usr/bin/env python3
"""Control and synchronize Go2 blind-locomotion training on 192.168.3.224 (RTX 5060 Ti 16 GB).

Supports running either directly on 192.168.3.224 (`him224ctl ...` or `--local`)
or remotely from the hcp workstation over passwordless `ssh node224` / `rsync`.
Never stores credentials in code or disk.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REMOTE_HOST_ALIAS = "node224"
REMOTE_HOST_NAME = "x-System-Product-Name"
REMOTE_REPO = Path("/home/x/JXC/himloco_blind")
REMOTE_STATE_DIR = Path("/home/x/JXC/himloco_blind_state")
REMOTE_CACHE_DIR = Path("/home/x/JXC/himloco_blind_cache")
REMOTE_PYTHON = Path("/home/x/JXC/mjlab_env/bin/python")
LOCAL_WORKSTATION_REPO = Path("/mnt/winD/mjlab/himloco")
LOCAL_PULL_ROOT = Path("/mnt/winD/mjlab/himloco/logs/rsl_rl/go2_him/remote_node224")

DEFAULT_NUM_ENVS = 4096
DEFAULT_MINI_BATCHES = 8
DEFAULT_NCONMAX = 64
DEFAULT_NJMAX = 256
DEFAULT_RAY_BVH_LEAF_SIZE = 32

MIN_FREE_RAM_WARN_MIB = 6144
MIN_FREE_RAM_HARD_MIB = 2048
MAX_EXTERNAL_GPU_MIB = 1024

DEFAULT_RESOURCE_ENV = {
    "MUJOCO_GL": "egl",
    "OMP_NUM_THREADS": "6",
    "MKL_NUM_THREADS": "6",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_json_optional(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            block = f.read(1024 * 1024)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def is_running_on_node224() -> bool:
    if socket.gethostname() == REMOTE_HOST_NAME and REMOTE_REPO.is_dir():
        return True
    try:
        resolved = Path(__file__).resolve()
        if resolved.is_relative_to(REMOTE_REPO) and os.environ.get("USER") == "x":
            return True
    except Exception:
        pass
    return False


def pid_matches_him(pid: int | None) -> bool:
    if pid is None or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    cmdline_file = Path(f"/proc/{pid}/cmdline")
    if not cmdline_file.is_file():
        return False
    try:
        cmdline = cmdline_file.read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="replace")
    except OSError:
        return False
    return "scripts.train" in cmdline and (
        "Unitree-Go2-HIM-LP-ACRL" in cmdline
        or "Unitree-Go2-Blind-" in cmdline
        or "himloco_blind" in cmdline
    )


def inspect_host_memory() -> dict[str, int]:
    info: dict[str, int] = {}
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return {"mem_total_mib": 0, "mem_available_mib": 0, "swap_total_mib": 0, "swap_used_mib": 0}
    raw: dict[str, int] = {}
    for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
        if ":" not in line:
            continue
        k, rest = line.split(":", 1)
        parts = rest.strip().split()
        if parts and parts[0].isdigit():
            raw[k] = int(parts[0]) // 1024  # kB -> MiB
    swap_total = raw.get("SwapTotal", 0)
    swap_free = raw.get("SwapFree", 0)
    info["mem_total_mib"] = raw.get("MemTotal", 0)
    info["mem_available_mib"] = raw.get("MemAvailable", 0)
    info["swap_total_mib"] = swap_total
    info["swap_used_mib"] = max(0, swap_total - swap_free)
    return info


def inspect_gpu() -> dict[str, Any]:
    gpu_proc = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
    )
    apps_proc = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
    )
    gpus = []
    if gpu_proc.returncode == 0:
        for line in gpu_proc.stdout.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 4:
                gpus.append(
                    {
                        "name": parts[0],
                        "memory_used_mib": int(float(parts[1])),
                        "memory_total_mib": int(float(parts[2])),
                        "utilization_pct": int(float(parts[3])),
                    }
                )
    apps = []
    if apps_proc.returncode == 0:
        for line in apps_proc.stdout.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 3 and parts[0].isdigit():
                used_raw = parts[2]
                used_mib = int(float(used_raw)) if used_raw.replace(".", "", 1).isdigit() else 0
                apps.append(
                    {
                        "pid": int(parts[0]),
                        "process_name": parts[1],
                        "used_memory_mib": used_mib,
                    }
                )
    return {"gpus": gpus, "compute_apps": apps}


def check_resources_available_for_him(
    *,
    gpu_info: dict[str, Any],
    mem_info: dict[str, int],
    him_pid: int | None,
    force: bool = False,
) -> list[str]:
    """Ensure external GPU users are respected before starting/resuming HIM."""
    warnings: list[str] = []
    external_apps = [
        app for app in gpu_info.get("compute_apps", []) if app.get("pid") != him_pid
    ]
    gpus = gpu_info.get("gpus", [])
    used_mib = max((g.get("memory_used_mib", 0) for g in gpus), default=0)

    if not force:
        if external_apps:
            desc = ", ".join(
                f"pid={a['pid']} ({a['process_name']}, {a['used_memory_mib']} MiB)"
                for a in external_apps
            )
            raise RuntimeError(
                f"GPU occupied by external process(es): {desc}. "
                "Stop external job or pass --force."
            )
        if used_mib > MAX_EXTERNAL_GPU_MIB and him_pid is None:
            raise RuntimeError(
                f"GPU memory already {used_mib} MiB (> {MAX_EXTERNAL_GPU_MIB} MiB limit). "
                "Pass --force to override."
            )

    avail_ram = mem_info.get("mem_available_mib", 0)
    if avail_ram > 0:
        if avail_ram < MIN_FREE_RAM_HARD_MIB and not force:
            raise RuntimeError(
                f"Host MemAvailable is only {avail_ram} MiB (< {MIN_FREE_RAM_HARD_MIB} MiB). "
                "Free host RAM or pass --force."
            )
        if avail_ram < MIN_FREE_RAM_WARN_MIB:
            warnings.append(
                f"Low Host MemAvailable: {avail_ram} MiB (< {MIN_FREE_RAM_WARN_MIB} MiB); "
                "monitor swap closely."
            )
    return warnings


def default_recipe_flags(
    *,
    repo_root: Path,
    version: str,
    reward_profile: str,
    num_envs: int,
    mini_batches: int,
    total_iterations: int,
    seed: int,
    run_name: str,
    nconmax: int | None = DEFAULT_NCONMAX,
    njmax: int | None = DEFAULT_NJMAX,
    ray_bvh_leaf_size: int = DEFAULT_RAY_BVH_LEAF_SIZE,
    heightfield_asset_cache: str | None = None,
) -> dict[str, str]:
    sys.path.insert(0, str(repo_root))
    try:
        from src.experiment_control import him_accuracy_recipe as recipe

        cmd_ref = "(" + ",".join(repr(x) for x in recipe.COMMAND_REFERENCE) + ")"
        lr = getattr(recipe, "LEARNING_RATE", None)
        enc_lr = str(recipe.ENCODER_LEARNING_RATE)
        min_lr = str(recipe.MIN_LEARNING_RATE)
        max_lr = str(recipe.MAX_LEARNING_RATE)
        desired_kl = str(recipe.DESIRED_KL)
        entropy_coef = str(recipe.ENTROPY_COEF)
        him_temp = str(recipe.HIM_TEMPERATURE)
        swap_coef = str(recipe.SWAP_LOSS_COEF)
        est_coef = str(recipe.ESTIMATION_LOSS_COEF)
        friction = f"({recipe.FOOT_FRICTION_RANGE[0]},{recipe.FOOT_FRICTION_RANGE[1]})"
        ep_len = str(recipe.EPISODE_LENGTH_S)
        push_int = f"({recipe.PUSH_INTERVAL_S[0]},{recipe.PUSH_INTERVAL_S[1]})"
        push_planar = str(recipe.PUSH_PLANAR_ONLY)
        prior_prof = recipe.TASK_PRIOR_PROFILE
        lp_win = str(recipe.LP_WINDOW_SIZE)
        lp_temp = str(recipe.LP_TEMPERATURE)
        lp_mix = str(recipe.LP_REFERENCE_MIX_RATIO)
        mirror_coef = str(recipe.ACTOR_MIRROR_LOSS_COEF)
        mirror_chunk = str(recipe.ACTOR_MIRROR_CHUNK_SIZE)
        mirror_neg = str(recipe.ACTOR_MIRROR_PHASE_NEGATE)
        mirror_warm = str(recipe.ACTOR_MIRROR_WARMUP_ITERS)
        kl_scope = recipe.KL_ADAPT_SCOPE
        rollout_chunks = str(getattr(recipe, "ROLLOUT_CHUNKS", 1))
        grad_accum = str(getattr(recipe, "GRADIENT_ACCUMULATION_STEPS", 1))
        src_hidden = "(" + ",".join(str(x) for x in recipe.SOURCE_ENCODER_HIDDEN_DIMS) + ")"
        decouple = str(recipe.SOURCE_ENCODER_DECOUPLE_VELOCITY)
        vel_ch = str(recipe.VELOCITY_CONV_CHANNELS)
        vel_dil = "(" + ",".join(str(x) for x in recipe.VELOCITY_CONV_DILATIONS) + ")"
        vel_hid = "(" + ",".join(str(x) for x in recipe.VELOCITY_HIDDEN_DIMS) + ")"
        act_ch = str(recipe.ACTOR_TEMPORAL_CHANNELS)
        act_dim = str(recipe.ACTOR_TEMPORAL_DIM)
        act_mode = recipe.ACTOR_TEMPORAL_MODE
        act_ln = str(getattr(recipe, "ACTOR_TEMPORAL_LAYERNORM", False))
        enable_aux = str(getattr(recipe, "ENABLE_AUX_TERRAIN_STATE", False))
        aux_group = getattr(recipe, "AUX_OBS_GROUP", None)
        aux_dim = str(getattr(recipe, "AUX_STATE_DIM", 0))
        aux_hid = "(" + ",".join(str(x) for x in getattr(recipe, "AUX_HIDDEN_DIMS", (256, 128))) + ")"
        aux_coef = str(getattr(recipe, "AUX_LOSS_COEF", 0.0))
        kl_grace = str(getattr(recipe, "RESUME_KL_GRACE_ITERS", 0))
        hist_len = str(recipe.ACTOR_HISTORY_LENGTH)
        epochs = str(recipe.EPOCHS)
        rollout_steps = str(recipe.ROLLOUT_STEPS)
    finally:
        if sys.path and sys.path[0] == str(repo_root):
            sys.path.pop(0)

    flags = {
        "--reward-profile": reward_profile,
        "--env.scene.num-envs": str(num_envs),
        "--env.terminate-body-ground-contact": "True",
        "--env.lp-acrl.terrain-representation": "bank",
        "--env.lp-acrl.patch-size": "128",
        "--env.lp-acrl.temperature": lp_temp,
        "--env.lp-acrl.use-epte-sp": "True",
        "--agent.clip-actions": "100.0",
        "--env.lp-acrl.sampling": "adaptive",
        "--env.lp-acrl.command-profile": "tracking_v1_3_intent",
        "--env.lp-acrl.initial-state-profile": "terrain_poses_v1",
        "--env.lp-acrl.episode-return-scale": "40",
        "--env.scene.terrain.terrain-generator.seed": str(seed),
        "--env.sim.broadphase": "nxn",
        "--total-iterations": str(total_iterations),
        "--agent.max-iterations": str(total_iterations),
        "--agent.seed": str(seed),
        "--agent.algorithm.num-mini-batches": str(mini_batches),
        "--agent.algorithm.num-learning-epochs": epochs,
        "--agent.num-steps-per-env": rollout_steps,
        "--agent.run-name": run_name,
        "--agent.experiment-name": "go2_him",
        "--agent.logger": "tensorboard",
        "--agent.resume": "False",
        "--enable-nan-guard": "True",
        "--env.sim.nan-guard.buffer-size": "200",
        "--env.sim.nan-guard.max-envs-to-dump": "5",
        "--env.sim.nan-guard.output-dir": str(repo_root / "artifacts/nan_debug" / run_name),
        "--log-root": str(repo_root / "logs/rsl_rl"),
        "--skip-git-snapshot": "True",
        "--agent.algorithm.actor-mirror-loss-coef": mirror_coef,
        "--agent.algorithm.actor-mirror-chunk-size": mirror_chunk,
        "--agent.algorithm.actor-mirror-phase-negate": mirror_neg,
        "--agent.algorithm.actor-mirror-warmup-iters": mirror_warm,
        "--env.lp-acrl.command-reference": cmd_ref,
        "--env.command-preparation-seconds": "(0.5,1.5)",
        "--env.lp-acrl.terrain-profile": "complete_v1",
        "--env.terrain-ray-bvh-leaf-size": str(ray_bvh_leaf_size),
        "--env.actor-history-length": hist_len,
        "--env.enable-aux-terrain-state": enable_aux,
        "--env.foot-friction-range": friction,
        "--env.episode-length-s": ep_len,
        "--env.push-interval-s": push_int,
        "--env.push-planar-only": push_planar,
        "--env.lp-acrl.task-prior-profile": prior_prof,
        "--env.lp-acrl.window-size": lp_win,
        "--env.lp-acrl.reference-mix-ratio": lp_mix,
        "--agent.algorithm.encoder-learning-rate": enc_lr,
        "--agent.algorithm.min-learning-rate": min_lr,
        "--agent.algorithm.max-learning-rate": max_lr,
        "--agent.algorithm.desired-kl": desired_kl,
        "--agent.algorithm.entropy-coef": entropy_coef,
        "--agent.algorithm.temperature": him_temp,
        "--agent.algorithm.swap-loss-coef": swap_coef,
        "--agent.algorithm.estimation-loss-coef": est_coef,
        "--agent.algorithm.aux-loss-coef": aux_coef,
        "--agent.algorithm.resume-kl-grace-iters": kl_grace,
        "--agent.algorithm.kl-adapt-scope": kl_scope,
        "--agent.algorithm.rollout-chunks": rollout_chunks,
        "--agent.algorithm.gradient-accumulation-steps": grad_accum,
        "--agent.algorithm.source-encoder.hidden-dims": src_hidden,
        "--agent.algorithm.source-encoder.decouple-velocity-estimator": decouple,
        "--agent.algorithm.source-encoder.velocity-conv-channels": vel_ch,
        "--agent.algorithm.source-encoder.velocity-conv-dilations": vel_dil,
        "--agent.algorithm.source-encoder.velocity-hidden-dims": vel_hid,
        "--agent.algorithm.source-encoder.aux-state-dim": aux_dim,
        "--agent.algorithm.source-encoder.aux-hidden-dims": aux_hid,
        "--agent.algorithm.source-encoder.actor-temporal-channels": act_ch,
        "--agent.algorithm.source-encoder.actor-temporal-dim": act_dim,
        "--agent.algorithm.source-encoder.actor-temporal-mode": act_mode,
        "--agent.algorithm.source-encoder.actor-temporal-layernorm": act_ln,
    }
    if aux_group is not None:
        flags["--agent.algorithm.aux-obs-group"] = str(aux_group)
    if lr is not None:
        flags["--agent.algorithm.learning-rate"] = str(lr)
    if nconmax is not None:
        flags["--env.sim.nconmax"] = str(nconmax)
    if njmax is not None:
        flags["--env.sim.njmax"] = str(njmax)
    if heightfield_asset_cache:
        flags["--heightfield-asset-cache"] = str(heightfield_asset_cache)
    return flags


def default_task_flags(
    *,
    repo_root: Path,
    num_envs: int,
    mini_batches: int,
    total_iterations: int,
    seed: int,
    run_name: str,
) -> dict[str, str]:
    """Minimal task-agnostic training flags for non-LP-ACRL Stage 3A tasks."""
    return {
        "--env.scene.num-envs": str(num_envs),
        "--env.scene.terrain.terrain-generator.seed": str(seed),
        "--env.sim.broadphase": "nxn",
        "--total-iterations": str(total_iterations),
        "--agent.max-iterations": str(total_iterations),
        "--agent.seed": str(seed),
        "--agent.algorithm.num-mini-batches": str(mini_batches),
        "--agent.run-name": run_name,
        "--agent.logger": "tensorboard",
        "--agent.resume": "False",
        "--enable-nan-guard": "True",
        "--env.sim.nan-guard.buffer-size": "200",
        "--env.sim.nan-guard.max-envs-to-dump": "5",
        "--env.sim.nan-guard.output-dir": str(repo_root / "artifacts/nan_debug" / run_name),
        "--log-root": str(repo_root / "logs/rsl_rl"),
        "--skip-git-snapshot": "True",
    }


def append_history(state_dir: Path, event: dict[str, Any]) -> None:
    hist = state_dir / "job_history.jsonl"
    hist.parent.mkdir(parents=True, exist_ok=True)
    with hist.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"timestamp_utc": utc_now(), **event}) + "\n")


class Node224StateManager:
    """State and lifecycle manager executed locally on node 224 (or in unit tests)."""

    def __init__(
        self,
        *,
        repo_root: Path = REMOTE_REPO,
        state_dir: Path = REMOTE_STATE_DIR,
        python_bin: Path = REMOTE_PYTHON,
    ) -> None:
        self.repo_root = repo_root
        self.state_dir = state_dir
        self.python_bin = python_bin
        self.pause_file = state_dir / "PAUSE_REQUESTED"
        self.pause_state_file = state_dir / "pause_state.json"
        self.active_job_file = state_dir / "active_job.json"
        self.logs_dir = state_dir / "logs"

    def reconcile(self) -> tuple[dict[str, Any] | None, dict[str, Any] | None, bool]:
        job = read_json_optional(self.active_job_file)
        pstate = read_json_optional(self.pause_state_file)
        if job is None:
            return None, pstate, False

        pid = job.get("pid")
        alive = pid_matches_him(pid if isinstance(pid, int) else None)
        if alive:
            ptr = job.get("run_directory_file")
            if ptr and Path(ptr).is_file():
                ptr_data = read_json_optional(Path(ptr))
                if ptr_data and ptr_data.get("run_dir"):
                    job["run_dir"] = ptr_data["run_dir"]
                    if job.get("segments"):
                        job["segments"][-1]["run_dir"] = ptr_data["run_dir"]
                    write_json_atomic(self.active_job_file, job)
            return job, pstate, True

        # Process exited: reconcile against pause_state.json
        if job.get("status") == "running":
            if pstate and pstate.get("status") in ("paused", "completed"):
                job["status"] = pstate["status"]
            else:
                job["status"] = "stopped"
            job["pid"] = None
            job["updated_at_utc"] = utc_now()
            if pstate and pstate.get("run_dir"):
                job["run_dir"] = pstate["run_dir"]
            write_json_atomic(self.active_job_file, job)
        return job, pstate, False

    def status_payload(self) -> dict[str, Any]:
        job, pstate, alive = self.reconcile()
        gpu = inspect_gpu()
        mem = inspect_host_memory()
        him_pid = job.get("pid") if (job and alive) else None
        external_apps = [a for a in gpu.get("compute_apps", []) if a.get("pid") != him_pid]
        tail_lines: list[str] = []
        if job and job.get("stdout_log"):
            lp = Path(job["stdout_log"])
            if lp.is_file():
                tail_lines = lp.read_text(encoding="utf-8", errors="replace").splitlines()[-12:]
        return {
            "node": socket.gethostname(),
            "timestamp_utc": utc_now(),
            "repo_root": str(self.repo_root),
            "state_dir": str(self.state_dir),
            "gpu": gpu,
            "mem": mem,
            "him_alive": alive,
            "external_gpu_apps": external_apps,
            "pause_requested": self.pause_file.exists(),
            "active_job": job,
            "pause_state": pstate,
            "stdout_tail": tail_lines,
        }

    def _spawn_detached(self, cmd: list[str], stdout_log: Path) -> int:
        stdout_log.parent.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env.update(DEFAULT_RESOURCE_ENV)
        env["HIMLOCO_PAUSE_FILE"] = str(self.pause_file)
        env["HIMLOCO_PAUSE_STATE_FILE"] = str(self.pause_state_file)
        env.pop("PYTHONPATH", None)
        with stdout_log.open("w", encoding="utf-8") as logf:
            proc = subprocess.Popen(
                cmd,
                cwd=str(self.repo_root),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=logf,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                close_fds=True,
            )
        time.sleep(3.0)
        rc = proc.poll()
        if rc is not None:
            tail = ""
            if stdout_log.is_file():
                tail = "\n".join(
                    stdout_log.read_text(encoding="utf-8", errors="replace").splitlines()[-30:]
                )
            raise RuntimeError(
                f"Detached training exited immediately (code={rc}). Log tail:\n{tail}"
            )
        return proc.pid

    def start(
        self,
        *,
        job_id: str,
        version: str,
        reward_profile: str | None = None,
        task_id: str = "Unitree-Go2-HIM-LP-ACRL",
        num_envs: int = DEFAULT_NUM_ENVS,
        mini_batches: int = DEFAULT_MINI_BATCHES,
        total_iterations: int,
        seed: int = 42,
        nconmax: int | None = DEFAULT_NCONMAX,
        njmax: int | None = DEFAULT_NJMAX,
        ray_bvh_leaf_size: int = DEFAULT_RAY_BVH_LEAF_SIZE,
        heightfield_asset_cache: str | None = None,
        checkpoint: str | None = None,
        warm_start_checkpoint: str | None = None,
        warm_start_load_critic: bool = True,
        extra_args: list[str] | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        if task_id == "Unitree-Go2-HIM-LP-ACRL" and not reward_profile:
            raise ValueError("reward_profile is required for Unitree-Go2-HIM-LP-ACRL")
        effective_reward_profile = reward_profile or "task_default"
        if checkpoint and warm_start_checkpoint:
            raise ValueError("checkpoint and warm_start_checkpoint are mutually exclusive")
        job, _, alive = self.reconcile()
        if alive and job is not None:
            raise RuntimeError(
                f"HIM job '{job.get('job_id')}' is already running (pid={job.get('pid')}). "
                "Pause or stop it first."
            )

        gpu = inspect_gpu()
        mem = inspect_host_memory()
        warnings = check_resources_available_for_him(
            gpu_info=gpu, mem_info=mem, him_pid=None, force=force
        )

        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        if self.pause_file.exists():
            self.pause_file.unlink()
        if self.pause_state_file.exists():
            self.pause_state_file.unlink()

        if heightfield_asset_cache is None:
            resolved_cache = (
                str(REMOTE_CACHE_DIR / f"hfield_assets_ls{ray_bvh_leaf_size}")
                if self.repo_root == REMOTE_REPO
                else None
            )
        elif heightfield_asset_cache.strip().lower() in ("", "none"):
            resolved_cache = None
        else:
            resolved_cache = heightfield_asset_cache

        run_name = f"him_blind_{version.replace('.', '_')}_{job_id}_env{num_envs}_seed{seed}"
        if task_id == "Unitree-Go2-HIM-LP-ACRL":
            base_flags = default_recipe_flags(
                repo_root=self.repo_root,
                version=version,
                reward_profile=effective_reward_profile,
                num_envs=num_envs,
                mini_batches=mini_batches,
                total_iterations=total_iterations,
                seed=seed,
                run_name=run_name,
                nconmax=nconmax,
                njmax=njmax,
                ray_bvh_leaf_size=ray_bvh_leaf_size,
                heightfield_asset_cache=resolved_cache,
            )
        else:
            base_flags = default_task_flags(
                repo_root=self.repo_root,
                num_envs=num_envs,
                mini_batches=mini_batches,
                total_iterations=total_iterations,
                seed=seed,
                run_name=run_name,
            )
        if extra_args:
            if len(extra_args) % 2 != 0:
                raise ValueError("--extra-arg values must come in key value pairs")
            for k, v in zip(extra_args[::2], extra_args[1::2], strict=True):
                base_flags[k] = v

        seg_idx = 1
        ptr_file = self.state_dir / f"run_dir_{job_id}_seg{seg_idx}.json"
        if ptr_file.exists():
            ptr_file.unlink()
        stdout_log = self.logs_dir / f"{job_id}_seg{seg_idx}.log"

        run_flags = dict(base_flags)
        base_flags.pop("--warm-start-checkpoint", None)
        base_flags.pop("--warm-start-load-critic", None)
        ws_p: Path | None = None
        ws_sha: str | None = None
        if checkpoint:
            ckpt_p = Path(checkpoint).expanduser().resolve()
            if not ckpt_p.is_file():
                raise FileNotFoundError(f"Checkpoint not found: {ckpt_p}")
            run_flags["--agent.resume"] = "True"
            run_flags["--checkpoint-file"] = str(ckpt_p)
            run_flags.pop("--warm-start-checkpoint", None)
            run_flags.pop("--warm-start-load-critic", None)
        elif warm_start_checkpoint:
            ws_p = Path(warm_start_checkpoint).expanduser().resolve()
            if not ws_p.is_file():
                raise FileNotFoundError(f"Warm-start checkpoint not found: {ws_p}")
            ws_sha = sha256_file(ws_p)
            run_flags["--agent.resume"] = "False"
            run_flags.pop("--checkpoint-file", None)
            run_flags["--warm-start-checkpoint"] = str(ws_p)
            run_flags["--warm-start-load-critic"] = str(bool(warm_start_load_critic))
        else:
            run_flags["--agent.resume"] = "False"
            run_flags.pop("--checkpoint-file", None)
            run_flags.pop("--warm-start-checkpoint", None)
            run_flags.pop("--warm-start-load-critic", None)

        run_flags["--run-directory-file"] = str(ptr_file)
        run_flags["--pause-file"] = str(self.pause_file)
        run_flags["--pause-state-file"] = str(self.pause_state_file)

        cmd = [str(self.python_bin), "-u", "-m", "scripts.train", task_id]
        for k, v in run_flags.items():
            cmd.extend([k, v])

        pid = self._spawn_detached(cmd, stdout_log)
        if self.pause_state_file.exists():
            self.pause_state_file.unlink()
        ptr_data = read_json_optional(ptr_file) or {}
        run_dir = ptr_data.get("run_dir")

        job_doc = {
            "schema": "node224-job-v1",
            "job_id": job_id,
            "task_id": task_id,
            "version": version,
            "reward_profile": effective_reward_profile,
            "num_envs": num_envs,
            "mini_batches": mini_batches,
            "seed": seed,
            "nconmax": nconmax,
            "njmax": njmax,
            "ray_bvh_leaf_size": ray_bvh_leaf_size,
            "heightfield_asset_cache": resolved_cache,
            "target_total_iterations": total_iterations,
            "status": "running",
            "pid": pid,
            "run_directory_file": str(ptr_file),
            "run_dir": run_dir,
            "stdout_log": str(stdout_log),
            "pause_file": str(self.pause_file),
            "pause_state_file": str(self.pause_state_file),
            "base_flags": base_flags,
            "started_at_utc": utc_now(),
            "updated_at_utc": utc_now(),
            "segments": [
                {
                    "segment_index": seg_idx,
                    "mode": "resume" if checkpoint else ("warm_start" if warm_start_checkpoint else "fresh"),
                    "pid": pid,
                    "started_at_utc": utc_now(),
                    "stdout_log": str(stdout_log),
                    "run_directory_file": str(ptr_file),
                    "run_dir": run_dir,
                    "resumed_from_checkpoint": str(Path(checkpoint).resolve()) if checkpoint else None,
                    "warm_start_checkpoint": str(ws_p) if ws_p is not None else None,
                    "warm_start_sha256": ws_sha,
                }
            ],
        }
        write_json_atomic(self.active_job_file, job_doc)
        append_history(
            self.state_dir,
            {
                "action": "start",
                "job_id": job_id,
                "pid": pid,
                "num_envs": num_envs,
                "total_iterations": total_iterations,
                "warm_start_checkpoint": str(ws_p) if ws_p is not None else None,
            },
        )
        return {"job": job_doc, "warnings": warnings}

    def pause(self, *, timeout: float = 60.0) -> dict[str, Any]:
        t0 = time.monotonic()
        job, pstate, alive = self.reconcile()
        if not alive or job is None or not isinstance(job.get("pid"), int):
            if self.pause_file.exists():
                self.pause_file.unlink()
            if pstate and pstate.get("status") in ("paused", "completed"):
                return {
                    "status": pstate["status"],
                    "already_inactive": True,
                    "pause_elapsed_seconds": 0.0,
                    "pause_state": pstate,
                    "gpu": inspect_gpu(),
                }
            raise RuntimeError("No active HIM training job is currently running on node 224.")

        pid = int(job["pid"])
        write_json_atomic(
            self.pause_file,
            {"requested_at_utc": utc_now(), "reason": "him224ctl_pause", "pid": pid},
        )
        sig_usr1 = getattr(signal, "SIGUSR1", None)
        sent_term = False
        try:
            os.kill(pid, sig_usr1 if sig_usr1 is not None else signal.SIGTERM)
        except ProcessLookupError:
            pass

        deadline = t0 + timeout
        term_deadline = t0 + timeout * 0.75
        while time.monotonic() < deadline:
            him_still_alive = pid_matches_him(pid)
            gpu = inspect_gpu()
            him_on_gpu = any(app.get("pid") == pid for app in gpu.get("compute_apps", []))
            if not him_still_alive and not him_on_gpu:
                break
            if him_still_alive and (not sent_term) and time.monotonic() >= term_deadline:
                try:
                    os.kill(pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                sent_term = True
            time.sleep(0.25)

        if pid_matches_him(pid):
            raise RuntimeError(
                f"Timed out after {timeout:.1f}s waiting for HIM pid={pid} to pause and exit."
            )

        if self.pause_file.exists():
            self.pause_file.unlink()

        gpu_after = inspect_gpu()
        if any(app.get("pid") == pid for app in gpu_after.get("compute_apps", [])):
            raise RuntimeError(f"HIM pid={pid} still holds GPU allocation after exit.")

        pstate = read_json_optional(self.pause_state_file)
        if pstate is None or pstate.get("status") not in ("paused", "completed"):
            raise RuntimeError(
                f"Process pid={pid} exited without writing valid pause_state.json at {self.pause_state_file}."
            )

        ckpt_str = pstate.get("checkpoint")
        if not ckpt_str or not Path(ckpt_str).is_file():
            raise FileNotFoundError(f"Saved pause checkpoint missing: {ckpt_str}")
        actual_sha = sha256_file(Path(ckpt_str))
        if pstate.get("checkpoint_sha256") != actual_sha:
            raise RuntimeError(
                f"Pause checkpoint SHA-256 mismatch: expected {pstate.get('checkpoint_sha256')}, got {actual_sha}"
            )

        elapsed = round(time.monotonic() - t0, 3)
        job["status"] = pstate["status"]
        job["pid"] = None
        job["updated_at_utc"] = utc_now()
        if pstate.get("run_dir"):
            job["run_dir"] = pstate["run_dir"]
        write_json_atomic(self.active_job_file, job)
        append_history(
            self.state_dir,
            {
                "action": "pause",
                "job_id": job.get("job_id"),
                "status": pstate["status"],
                "paused_iteration": pstate.get("paused_iteration"),
                "completed_updates": pstate.get("completed_updates"),
                "remaining_iterations": pstate.get("remaining_iterations"),
                "checkpoint": ckpt_str,
                "checkpoint_sha256": actual_sha,
                "pause_elapsed_seconds": elapsed,
            },
        )
        return {
            "status": pstate["status"],
            "already_inactive": False,
            "pause_elapsed_seconds": elapsed,
            "pause_state": pstate,
            "gpu": gpu_after,
            "gpu_vram_free_confirmed": True,
        }

    def resume(
        self,
        *,
        total_iterations: int | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        job, pstate, alive = self.reconcile()
        if alive and job is not None:
            raise RuntimeError(
                f"HIM job '{job.get('job_id')}' is already running (pid={job.get('pid')})."
            )
        if job is None or pstate is None:
            raise RuntimeError("No paused/completed HIM job metadata found to resume.")

        pstatus = pstate.get("status")
        if pstatus not in ("paused", "completed"):
            raise RuntimeError(f"Cannot resume job with pause_state status={pstatus!r}.")

        target = (
            int(total_iterations)
            if total_iterations is not None
            else int(job.get("target_total_iterations") or pstate.get("target_total_iterations"))
        )
        completed = int(pstate["completed_updates"])
        remaining = target - completed
        if remaining <= 0:
            raise RuntimeError(
                f"Target total_iterations={target} already reached by completed_updates={completed}. "
                "Pass a larger --total-iterations to extend."
            )

        ckpt_str = pstate.get("checkpoint")
        if not ckpt_str or not Path(ckpt_str).is_file():
            raise FileNotFoundError(f"Resume checkpoint missing: {ckpt_str}")
        actual_sha = sha256_file(Path(ckpt_str))
        if pstate.get("checkpoint_sha256") and actual_sha != pstate["checkpoint_sha256"]:
            raise RuntimeError(
                f"Checkpoint SHA-256 mismatch before resume: expected {pstate['checkpoint_sha256']}, got {actual_sha}"
            )

        gpu = inspect_gpu()
        mem = inspect_host_memory()
        warnings = check_resources_available_for_him(
            gpu_info=gpu, mem_info=mem, him_pid=None, force=force
        )

        if self.pause_file.exists():
            self.pause_file.unlink()

        base_flags = dict(job["base_flags"])
        base_flags["--total-iterations"] = str(target)
        base_flags["--agent.max-iterations"] = str(target)
        base_flags["--agent.resume"] = "True"
        base_flags["--checkpoint-file"] = str(Path(ckpt_str).resolve())

        seg_idx = len(job.get("segments", [])) + 1
        job_id = str(job["job_id"])
        ptr_file = self.state_dir / f"run_dir_{job_id}_seg{seg_idx}.json"
        if ptr_file.exists():
            ptr_file.unlink()
        stdout_log = self.logs_dir / f"{job_id}_seg{seg_idx}.log"

        base_flags["--run-directory-file"] = str(ptr_file)
        base_flags["--pause-file"] = str(self.pause_file)
        base_flags["--pause-state-file"] = str(self.pause_state_file)

        task_id = str(job.get("task_id") or "Unitree-Go2-HIM-LP-ACRL")
        cmd = [str(self.python_bin), "-u", "-m", "scripts.train", task_id]
        for k, v in base_flags.items():
            cmd.extend([k, v])

        pid = self._spawn_detached(cmd, stdout_log)
        if self.pause_state_file.exists():
            self.pause_state_file.unlink()
        ptr_data = read_json_optional(ptr_file) or {}
        run_dir = ptr_data.get("run_dir")

        job["status"] = "running"
        job["pid"] = pid
        job["target_total_iterations"] = target
        job["run_directory_file"] = str(ptr_file)
        job["run_dir"] = run_dir
        job["stdout_log"] = str(stdout_log)
        job["updated_at_utc"] = utc_now()
        job.setdefault("segments", []).append(
            {
                "segment_index": seg_idx,
                "mode": "resume",
                "pid": pid,
                "started_at_utc": utc_now(),
                "stdout_log": str(stdout_log),
                "run_directory_file": str(ptr_file),
                "run_dir": run_dir,
                "start_iteration": completed,
                "resumed_from_checkpoint": str(Path(ckpt_str).resolve()),
            }
        )
        write_json_atomic(self.active_job_file, job)
        append_history(
            self.state_dir,
            {
                "action": "resume",
                "job_id": job_id,
                "pid": pid,
                "segment_index": seg_idx,
                "start_iteration": completed,
                "target_total_iterations": target,
                "checkpoint": str(Path(ckpt_str).resolve()),
            },
        )
        return {"job": job, "warnings": warnings, "resumed_from_updates": completed}

    def stop(self, *, timeout: float = 15.0) -> dict[str, Any]:
        job, _, alive = self.reconcile()
        if not alive or job is None or not isinstance(job.get("pid"), int):
            if self.pause_file.exists():
                self.pause_file.unlink()
            if job is not None and job.get("status") != "stopped":
                job["status"] = "stopped"
                job["pid"] = None
                job["updated_at_utc"] = utc_now()
                write_json_atomic(self.active_job_file, job)
            return {"status": "stopped", "was_alive": False}

        pid = int(job["pid"])
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and pid_matches_him(pid):
            time.sleep(0.25)
        if pid_matches_him(pid):
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            time.sleep(1.0)
        if self.pause_file.exists():
            self.pause_file.unlink()
        job["status"] = "stopped"
        job["pid"] = None
        job["updated_at_utc"] = utc_now()
        write_json_atomic(self.active_job_file, job)
        append_history(self.state_dir, {"action": "stop", "job_id": job.get("job_id"), "pid": pid})
        return {"status": "stopped", "was_alive": True, "pid": pid, "gpu": inspect_gpu()}


def _ssh_forward(forwarded_args: list[str]) -> int:
    remote_cmd = " ".join(
        shlex.quote(x)
        for x in [
            str(REMOTE_PYTHON),
            str(REMOTE_REPO / "scripts/node224_ctl.py"),
            "--local",
            *forwarded_args,
        ]
    )
    proc = subprocess.run(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            REMOTE_HOST_ALIAS,
            remote_cmd,
        ]
    )
    return proc.returncode


def sync_to_node224(*, with_cache: bool = False) -> None:
    ssh_cmd = "ssh -o BatchMode=yes -o ConnectTimeout=10"
    subprocess.run(
        [
            ssh_cmd.split()[0],
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            REMOTE_HOST_ALIAS,
            f"mkdir -p {shlex.quote(str(REMOTE_REPO))} {shlex.quote(str(REMOTE_STATE_DIR / 'logs'))}",
        ],
        check=True,
    )
    items = ["src", "scripts", "tests", "patches", "docs", "setup.py", "MANIFEST.in", "README.md"]
    src_paths = [str(LOCAL_WORKSTATION_REPO / it) for it in items if (LOCAL_WORKSTATION_REPO / it).exists()]
    subprocess.run(
        [
            "rsync",
            "-az",
            "--delete",
            "--exclude=__pycache__/",
            "--exclude=*.pyc",
            "--exclude=.pytest_cache/",
            "-e",
            ssh_cmd,
            *src_paths,
            f"{REMOTE_HOST_ALIAS}:{REMOTE_REPO}/",
        ],
        check=True,
    )
    if with_cache:
        cache_dir = LOCAL_WORKSTATION_REPO / "artifacts/cache/initial_states"
        if cache_dir.is_dir():
            subprocess.run(
                [
                    "ssh",
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    "ConnectTimeout=10",
                    REMOTE_HOST_ALIAS,
                    f"mkdir -p {shlex.quote(str(REMOTE_REPO / 'artifacts/cache/initial_states'))}",
                ],
                check=True,
            )
            subprocess.run(
                [
                    "rsync",
                    "-az",
                    "-e",
                    ssh_cmd,
                    f"{cache_dir}/",
                    f"{REMOTE_HOST_ALIAS}:{REMOTE_REPO}/artifacts/cache/initial_states/",
                ],
                check=True,
            )
    print("NODE224_SYNC_OK")


def pull_from_node224(*, what: str = "logs") -> None:
    LOCAL_PULL_ROOT.mkdir(parents=True, exist_ok=True)
    ssh_cmd = "ssh -o BatchMode=yes -o ConnectTimeout=10"
    if what in ("logs", "all"):
        dest_logs = LOCAL_PULL_ROOT / "rsl_rl"
        dest_logs.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "rsync",
                "-az",
                "--bwlimit=30000",
                "-e",
                ssh_cmd,
                f"{REMOTE_HOST_ALIAS}:{REMOTE_REPO}/logs/rsl_rl/go2_him/",
                f"{dest_logs}/",
            ],
            check=False,
        )
    if what in ("state", "all"):
        dest_state = LOCAL_PULL_ROOT / "node224_state"
        dest_state.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "rsync",
                "-az",
                "-e",
                ssh_cmd,
                f"{REMOTE_HOST_ALIAS}:{REMOTE_STATE_DIR}/",
                f"{dest_state}/",
            ],
            check=False,
        )
    print(f"NODE224_PULL_OK what={what} dest={LOCAL_PULL_ROOT}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--local", action="store_true", help="Force local execution (no SSH forwarding)")
    sub = p.add_subparsers(dest="cmd", required=True)

    st = sub.add_parser("status", help="Show GPU, RAM, active HIM job, and pause state")
    st.add_argument("--json", action="store_true")

    s = sub.add_parser("start", help="Launch a detached HIM blind training job on 224")
    s.add_argument("--job-id", required=True)
    s.add_argument("--task", default="Unitree-Go2-HIM-LP-ACRL")
    s.add_argument("--version", required=True)
    s.add_argument("--reward-profile", default=None)
    s.add_argument("--num-envs", type=int, default=DEFAULT_NUM_ENVS)
    s.add_argument("--mini-batches", type=int, default=DEFAULT_MINI_BATCHES)
    s.add_argument("--total-iterations", type=int, required=True)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--nconmax", type=int, default=DEFAULT_NCONMAX)
    s.add_argument("--njmax", type=int, default=DEFAULT_NJMAX)
    s.add_argument("--ray-bvh-leaf-size", type=int, default=DEFAULT_RAY_BVH_LEAF_SIZE)
    s.add_argument("--heightfield-asset-cache", default=None)
    s.add_argument("--checkpoint", default=None)
    s.add_argument("--warm-start-checkpoint", default=None)
    s.add_argument(
        "--warm-start-load-critic",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="Copy critic weights on warm-start (pass --no-warm-start-load-critic when critic shape changes).",
    )
    s.add_argument("--extra-arg", action="append", default=[])
    s.add_argument("--force", action="store_true")
    s.add_argument("--json", action="store_true")

    ps = sub.add_parser("pause", help="Gracefully pause after the current iteration and free GPU")
    ps.add_argument("--timeout", type=float, default=60.0)
    ps.add_argument("--json", action="store_true")

    rs = sub.add_parser("resume", help="Resume paused job seamlessly from saved checkpoint")
    rs.add_argument("--total-iterations", type=int, default=None)
    rs.add_argument("--force", action="store_true")
    rs.add_argument("--json", action="store_true")

    sp = sub.add_parser("stop", help="Stop active HIM job without requiring pause state")
    sp.add_argument("--timeout", type=float, default=15.0)
    sp.add_argument("--json", action="store_true")

    lg = sub.add_parser("logs", help="Show recent stdout lines of active/last segment")
    lg.add_argument("-n", "--lines", type=int, default=40)

    sy = sub.add_parser("sync", help="Sync local repo source to node224:/home/x/JXC/himloco_blind")
    sy.add_argument("--with-cache", action="store_true")

    pl = sub.add_parser("pull", help="Pull node224 training logs/state to hcp archive")
    pl.add_argument("--what", choices=["logs", "state", "all"], default="all")
    return p


def _print_status_human(payload: dict[str, Any]) -> None:
    print(f"Node: {payload['node']} ({payload['timestamp_utc']})")
    for idx, g in enumerate(payload["gpu"].get("gpus", [])):
        print(
            f"GPU[{idx}]: {g['name']} | VRAM {g['memory_used_mib']}/{g['memory_total_mib']} MiB "
            f"| util {g['utilization_pct']}%"
        )
    apps = payload["gpu"].get("compute_apps", [])
    if apps:
        for a in apps:
            tag = "HIM" if (payload["active_job"] and a["pid"] == payload["active_job"].get("pid") and payload["him_alive"]) else "EXTERNAL"
            print(f"  GPU app [{tag}]: pid={a['pid']} {a['process_name']} ({a['used_memory_mib']} MiB)")
    else:
        print("  GPU apps: none (GPU idle)")
    mem = payload["mem"]
    print(
        f"Host RAM: avail={mem.get('mem_available_mib', 0)}/{mem.get('mem_total_mib', 0)} MiB "
        f"| Swap used={mem.get('swap_used_mib', 0)}/{mem.get('swap_total_mib', 0)} MiB"
    )
    job = payload["active_job"]
    pstate = payload["pause_state"]
    if job:
        print(
            f"HIM Job: id={job.get('job_id')} ver={job.get('version')} status={job.get('status')} "
            f"alive={payload['him_alive']} pid={job.get('pid')} envs={job.get('num_envs')} mb={job.get('mini_batches')}"
        )
        print(f"  run_dir={job.get('run_dir')}")
        print(f"  stdout_log={job.get('stdout_log')}")
    else:
        print("HIM Job: IDLE (no job recorded)")
    if pstate:
        print(
            f"Pause State: status={pstate.get('status')} iter={pstate.get('paused_iteration')} "
            f"completed={pstate.get('completed_updates')}/{pstate.get('target_total_iterations')} "
            f"remaining={pstate.get('remaining_iterations')}"
        )
        print(f"  checkpoint={pstate.get('checkpoint')}")
        print(f"  sha256={pstate.get('checkpoint_sha256')}")
    if payload["stdout_tail"]:
        print("--- Recent stdout ---")
        for ln in payload["stdout_tail"]:
            print(" ", ln)


def main(argv: list[str] | None = None) -> int:
    raw_argv = sys.argv[1:] if argv is None else list(argv)
    parser = build_parser()
    args = parser.parse_args(raw_argv)

    if args.cmd == "sync":
        sync_to_node224(with_cache=args.with_cache)
        return 0
    if args.cmd == "pull":
        pull_from_node224(what=args.what)
        return 0

    local_exec = args.local or is_running_on_node224()
    if not local_exec:
        clean_args = [x for x in raw_argv if x != "--local"]
        return _ssh_forward(clean_args)

    mgr = Node224StateManager()
    if args.cmd == "status":
        payload = mgr.status_payload()
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            _print_status_human(payload)
        return 0
    if args.cmd == "start":
        res = mgr.start(
            job_id=args.job_id,
            version=args.version,
            reward_profile=args.reward_profile,
            task_id=args.task,
            num_envs=args.num_envs,
            mini_batches=args.mini_batches,
            total_iterations=args.total_iterations,
            seed=args.seed,
            nconmax=args.nconmax,
            njmax=args.njmax,
            ray_bvh_leaf_size=args.ray_bvh_leaf_size,
            heightfield_asset_cache=args.heightfield_asset_cache,
            checkpoint=args.checkpoint,
            warm_start_checkpoint=args.warm_start_checkpoint,
            warm_start_load_critic=args.warm_start_load_critic,
            extra_args=args.extra_arg,
            force=args.force,
        )
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            for w in res["warnings"]:
                print(f"[WARN] {w}")
            j = res["job"]
            print(f"STARTED job_id={j['job_id']} pid={j['pid']} run_dir={j['run_dir']}")
        return 0
    if args.cmd == "pause":
        res = mgr.pause(timeout=args.timeout)
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            ps = res["pause_state"]
            print(
                f"PAUSED status={res['status']} elapsed={res['pause_elapsed_seconds']}s "
                f"completed={ps['completed_updates']}/{ps['target_total_iterations']} "
                f"remaining={ps['remaining_iterations']} ckpt={ps['checkpoint']} "
                f"sha256={ps['checkpoint_sha256']}"
            )
        return 0
    if args.cmd == "resume":
        res = mgr.resume(total_iterations=args.total_iterations, force=args.force)
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            for w in res["warnings"]:
                print(f"[WARN] {w}")
            j = res["job"]
            print(
                f"RESUMED job_id={j['job_id']} pid={j['pid']} "
                f"from_updates={res['resumed_from_updates']} target={j['target_total_iterations']} "
                f"run_dir={j['run_dir']}"
            )
        return 0
    if args.cmd == "stop":
        res = mgr.stop(timeout=args.timeout)
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "logs":
        job, _, _ = mgr.reconcile()
        if not job or not job.get("stdout_log"):
            print("No stdout log recorded.")
            return 1
        lp = Path(job["stdout_log"])
        if not lp.is_file():
            print(f"Log file missing: {lp}")
            return 1
        lines = lp.read_text(encoding="utf-8", errors="replace").splitlines()[-args.lines :]
        for ln in lines:
            print(ln)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
