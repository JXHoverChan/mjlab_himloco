"""Script to train RL agent with RSL-RL."""

from src.mujoco_warp_runtime import configure_runtime, write_runtime_provenance

# Select the checkout's pinned dependency before mjlab imports MuJoCo-Warp.
configure_runtime()

import json
import hashlib
import logging
import os
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal, cast

import tyro

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.rl import MjlabOnPolicyRunner, RslRlBaseRunnerCfg, RslRlVecEnvWrapper
from mjlab.scripts._cli import maybe_print_top_level_help
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.utils.gpu import select_gpus
from mjlab.utils.os import dump_yaml, get_checkpoint_path, get_wandb_checkpoint_path
from mjlab.utils.torch import configure_torch_backends
from mjlab.utils.wandb import add_wandb_tags
from mjlab.utils.wrappers import VideoRecorder
from src.tasks.velocity.mdp.reward_profiles import RewardProfile, apply_him_reward_profile
from src.training_budget import configure_iteration_budget


@dataclass(frozen=True)
class TrainConfig:
  env: ManagerBasedRlEnvCfg
  agent: RslRlBaseRunnerCfg
  action_rate_weight: float | None = None
  """Optional override for the velocity task's action-rate reward weight."""
  reward_profile: RewardProfile | None = None
  """HIM reward variant; task default is baseline_v2. Legacy restores local old rewards."""
  checkpoint_file: str | None = None
  """Explicit local checkpoint to continue training, independent of the new log root."""
  warm_start_checkpoint: str | None = None
  """Optional prior checkpoint to warm-start neural weights with fresh optimizer/LP state."""
  warm_start_load_critic: bool = True
  """Whether warm-start loading should copy critic weights (disable when critic obs shape changes)."""
  total_iterations: int | None = None
  """Optional cumulative rollout-update goal; replaces the additional iteration budget."""
  legacy_completed_iterations: int | None = None
  """Audited successful-update count for a legacy checkpoint lacking that metadata."""
  freeze_curriculum: bool = False
  """Disable curriculum updates for controlled short training comparisons."""
  registry_name: str | None = None
  video: bool = False
  video_length: int = 200
  video_interval: int = 2000
  enable_nan_guard: bool = False
  """Capture detailed pre/post physics evidence and stop on the first NaN/Inf."""
  log_root: str = "logs/rsl_rl"
  """Root directory under which experiment logs are written."""
  run_directory_file: str | None = None
  """Optional machine-readable run-directory pointer for post-training automation.

  This records the selected directory; it never changes the normal logs layout.
  """
  torchrunx_log_dir: str | None = None
  wandb_run_path: str | None = None
  wandb_checkpoint_name: str | None = None
  """Optional checkpoint name within the W&B run to load (e.g. 'model_4000.pt')."""
  skip_git_snapshot: bool = False
  """Skip the per-run repository status/diff snapshot to reduce startup time."""
  heightfield_asset_cache: str | None = None
  """Optional exact SHA-256 heightfield mesh cache directory for faster bank startup."""
  pause_file: str | None = None
  """Optional sentinel file path; creating it triggers a clean end-of-iteration pause."""
  pause_state_file: str | None = None
  """Optional JSON path recording durable pause/completion checkpoint metadata."""
  gpu_ids: list[int] | Literal["all"] | None = field(default_factory=lambda: [0])

  @staticmethod
  def from_task(task_id: str) -> "TrainConfig":
    env_cfg = load_env_cfg(task_id)
    agent_cfg = load_rl_cfg(task_id)
    return TrainConfig(env=env_cfg, agent=agent_cfg)


def _randomize_initial_episode_lengths(env_cfg: ManagerBasedRlEnvCfg) -> bool:
  """Preserve complete physical episodes for LP-ACRL's episode-level scores."""
  return not hasattr(env_cfg, "lp_acrl")


def run_train(task_id: str, cfg: TrainConfig, log_dir: Path) -> None:
  if hasattr(cfg.env, "lp_acrl"):
    cfg.env.validate_task_geometry()
  warm_start_path: Path | None = None
  if cfg.warm_start_checkpoint is not None:
    if cfg.checkpoint_file is not None or cfg.agent.resume or cfg.wandb_run_path is not None:
      raise ValueError(
        "warm_start_checkpoint is mutually exclusive with checkpoint_file, agent.resume, and wandb_run_path."
      )
    warm_start_path = Path(cfg.warm_start_checkpoint).expanduser().resolve()
    if not warm_start_path.is_file():
      raise FileNotFoundError(f"Warm-start checkpoint not found: {warm_start_path}")
  cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
  if cuda_visible == "":
    device = "cpu"
    seed = cfg.agent.seed
    rank = 0
  else:
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    # Set EGL device to match the CUDA device.
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(local_rank)
    device = f"cuda:{local_rank}"
    # Set seed to have diversity in different processes.
    seed = cfg.agent.seed + rank

  configure_torch_backends()

  cfg.agent.seed = seed
  cfg.env.seed = seed

  if cfg.reward_profile is not None:
    apply_him_reward_profile(cfg.env, cfg.reward_profile)
    print(f"[INFO] HIM reward profile: {cfg.reward_profile}")
  if cfg.freeze_curriculum:
    if hasattr(cfg.env, "lp_acrl"):
      raise ValueError("Use lp_acrl.sampling=uniform for the LP task; do not remove task assignment")
    cfg.env.curriculum = {}
    print("[INFO] Curriculum updates disabled for this run")

  if cfg.action_rate_weight is not None:
    action_rate_term = cfg.env.rewards.get("action_rate_l2")
    if action_rate_term is None:
      raise KeyError("Cannot override action_rate_weight: reward term is missing")
    action_rate_term.weight = cfg.action_rate_weight
    print(
      "[INFO] Overriding rewards/action_rate_l2 weight: "
      f"{cfg.action_rate_weight}"
    )

  print(f"[INFO] Training with: device={device}, seed={seed}, rank={rank}")
  write_runtime_provenance(
    log_dir / "params" / f"runtime_rank{rank}.json",
    task_id=task_id, rank=rank, device=device,
  )

  registry_name: str | None = None

  # Check if this is a tracking task by checking for motion command.
  is_tracking_task = "motion" in cfg.env.commands and isinstance(
    cfg.env.commands["motion"], MotionCommandCfg
  )

  if is_tracking_task:
    motion_cmd = cfg.env.commands["motion"]
    assert isinstance(motion_cmd, MotionCommandCfg)

    # Check if motion_file is already set (e.g., via CLI --env.commands.motion.motion-file).
    if motion_cmd.motion_file and Path(motion_cmd.motion_file).exists():
      print(f"[INFO] Using local motion file: {motion_cmd.motion_file}")
    elif cfg.registry_name:
      # Download from WandB registry.
      registry_name = cast(str, cfg.registry_name)
      if ":" not in registry_name:
        registry_name = registry_name + ":latest"
      import wandb

      api = wandb.Api()
      artifact = api.artifact(registry_name)
      motion_cmd.motion_file = str(Path(artifact.download()) / "motion.npz")
    else:
      raise ValueError(
        "For tracking tasks, provide either:\n"
        "  --registry-name your-org/motions/motion-name (download from WandB)\n"
        "  --env.commands.motion.motion-file /path/to/motion.npz (local file)"
      )

  # Enable NaN guard if requested.
  if cfg.enable_nan_guard:
    cfg.env.sim.nan_guard.enabled = True
    print(f"[INFO] NaN guard enabled, output dir: {cfg.env.sim.nan_guard.output_dir}")

  if rank == 0:
    print(f"[INFO] Logging experiment in directory: {log_dir}")

  if cfg.heightfield_asset_cache is not None:
    if getattr(getattr(cfg.env, "lp_acrl", None), "terrain_representation", None) != "bank":
      raise ValueError("heightfield_asset_cache requires lp_acrl.terrain_representation == 'bank'")
    from src.terrain_asset_cache import HeightfieldAssetCache

    cache_dir = Path(cfg.heightfield_asset_cache).expanduser().resolve()
    assets = HeightfieldAssetCache(
      cache_dir,
      constructor="cubql",
      leaf_size=cfg.env.terrain_ray_bvh_leaf_size,
      writable=True,
      allow_existing=True,
    )

    class _CachedTerrainRlEnv(ManagerBasedRlEnv):
      def __init__(self, env_cfg, *, device, render_mode=None):
        self.shared_terrain_assets = assets
        super().__init__(cfg=env_cfg, device=device, render_mode=render_mode)

    try:
      env = _CachedTerrainRlEnv(
        cfg.env, device=device, render_mode="rgb_array" if cfg.video else None
      )
    finally:
      assets.release_memory()
    print(
      f"[INFO] Heightfield asset cache active: {cache_dir} (leaf_size={cfg.env.terrain_ray_bvh_leaf_size})"
    )
  else:
    env = ManagerBasedRlEnv(
      cfg=cfg.env, device=device, render_mode="rgb_array" if cfg.video else None
    )

  from src.nan_diagnostics import install_nan_diagnostics
  nan_diagnostics = install_nan_diagnostics(env, task_id=task_id, log_dir=log_dir, rank=rank)

  log_root_path = log_dir.parent  # Go up from specific run dir to experiment dir.

  resume_path: Path | None = None
  if cfg.checkpoint_file is not None:
    if cfg.wandb_run_path is not None:
      raise ValueError("Choose checkpoint_file or wandb_run_path, not both.")
    resume_path = Path(cfg.checkpoint_file).expanduser().resolve()
    if not resume_path.is_file():
      raise FileNotFoundError(f"Checkpoint file not found: {resume_path}")
  elif cfg.agent.resume:
    if cfg.wandb_run_path is not None:
      # Load checkpoint from W&B.
      resume_path, was_cached = get_wandb_checkpoint_path(
        log_root_path, Path(cfg.wandb_run_path), cfg.wandb_checkpoint_name
      )
      if rank == 0:
        run_id = resume_path.parent.name
        checkpoint_name = resume_path.name
        cached_str = "cached" if was_cached else "downloaded"
        print(
          f"[INFO]: Loading checkpoint from W&B: {checkpoint_name} "
          f"(run: {run_id}, {cached_str})"
        )
    else:
      # Load checkpoint from local filesystem.
      resume_path = get_checkpoint_path(
        log_root_path, cfg.agent.load_run, cfg.agent.load_checkpoint
      )

  # Only record videos on rank 0 to avoid multiple workers writing to the same files.
  if cfg.video and rank == 0:
    env = VideoRecorder(
      env,
      video_folder=Path(log_dir) / "videos" / "train",
      step_trigger=lambda step: step % cfg.video_interval == 0,
      video_length=cfg.video_length,
      disable_logger=True,
    )
    print("[INFO] Recording videos during training.")

  env = RslRlVecEnvWrapper(env, clip_actions=cfg.agent.clip_actions)

  agent_cfg = asdict(cfg.agent)
  env_cfg = asdict(cfg.env)

  runner_cls = load_runner_cls(task_id)
  if runner_cls is None:
    runner_cls = MjlabOnPolicyRunner

  runner_kwargs = {}
  if is_tracking_task:
    runner_kwargs["registry_name"] = registry_name

  # Write config files before runner creation, since the runner mutates agent_cfg
  # in-place (e.g., injecting non-serializable objects).
  if rank == 0:
    dump_yaml(log_dir / "params" / "env.yaml", env_cfg)
    dump_yaml(log_dir / "params" / "agent.yaml", agent_cfg)

  runner = runner_cls(env, agent_cfg, str(log_dir), device, **runner_kwargs)
  if nan_diagnostics is not None:
    nan_diagnostics.bind_runner(runner)

  add_wandb_tags(cfg.agent.wandb_tags)
  if cfg.skip_git_snapshot:
    print("[INFO] Git repository snapshot disabled for this run")
  else:
    runner.add_git_repo_to_log(__file__)
  if resume_path is not None:
    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    runner.load(str(resume_path))
  elif warm_start_path is not None:
    print(
      f"[INFO]: Warm-starting model weights from: {warm_start_path} "
      f"(load_critic={cfg.warm_start_load_critic})"
    )
    runner.load_warm_start(str(warm_start_path), load_critic=cfg.warm_start_load_critic)
  restored_iteration = runner.current_learning_iteration
  iteration_plan = configure_iteration_budget(
    runner, total=cfg.total_iterations, legacy_completed=cfg.legacy_completed_iterations,
    additional=cfg.agent.max_iterations,
  )
  if rank == 0:
    (log_dir / "params" / "iteration_budget.json").write_text(
      json.dumps(asdict(iteration_plan), indent=2) + "\n")
  if resume_path is not None:
    if rank == 0:
      hasher = hashlib.sha256()
      with resume_path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
          hasher.update(block)
      resume_info = {
        "checkpoint": str(resume_path.resolve()),
        "checkpoint_sha256": hasher.hexdigest(),
        "restored_iteration": restored_iteration,
        "additional_iterations": iteration_plan.additional,
        "completed_iterations": iteration_plan.completed,
        "start_iteration": iteration_plan.start_iteration,
        "total_iterations": iteration_plan.total,
        "final_iteration": iteration_plan.final_iteration,
        "physical_state_restored": False,
      }
      (log_dir / "params" / "resume.json").write_text(json.dumps(resume_info, indent=2) + "\n")
    print(f"[INFO] Resumed at iteration {runner.current_learning_iteration}; "
          f"running {iteration_plan.additional} additional iterations")
  elif warm_start_path is not None:
    if rank == 0:
      hasher = hashlib.sha256()
      with warm_start_path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
          hasher.update(block)
      warm_info = {
        "checkpoint": str(warm_start_path.resolve()),
        "checkpoint_sha256": hasher.hexdigest(),
        "load_critic": bool(cfg.warm_start_load_critic),
        "kl_grace_iters": int(getattr(runner.alg, "_kl_grace_remaining", 0)),
        "learning_rate": float(getattr(runner.alg, "learning_rate", 0.0)),
        "encoder_learning_rate": float(getattr(runner.alg, "encoder_learning_rate", 0.0)),
      }
      (log_dir / "params" / "warm_start.json").write_text(json.dumps(warm_info, indent=2) + "\n")

  pause_file = cfg.pause_file or os.environ.get("HIMLOCO_PAUSE_FILE")
  pause_state_file = cfg.pause_state_file or os.environ.get("HIMLOCO_PAUSE_STATE_FILE")
  if (pause_file or pause_state_file) and hasattr(runner, "configure_agile_pause"):
    runner.configure_agile_pause(
      pause_file=pause_file,
      pause_state_file=pause_state_file,
      target_total_iterations=iteration_plan.total,
    )

  try:
    runner.learn(
      num_learning_iterations=iteration_plan.additional,
      init_at_random_ep_len=_randomize_initial_episode_lengths(cfg.env),
    )
  finally:
    env.close()
    try:
      import torch

      if torch.cuda.is_available():
        torch.cuda.empty_cache()
    except Exception:
      pass


def launch_training(task_id: str, args: TrainConfig | None = None):
  args = args or TrainConfig.from_task(task_id)
  if hasattr(args.env, "lp_acrl"):
    args.env.validate_task_geometry()

  # Create log directory once before launching workers.
  log_root_path = (Path(args.log_root) / args.agent.experiment_name).resolve()
  log_dir_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
  if args.agent.run_name:
    log_dir_name += f"_{args.agent.run_name}"
  log_dir = log_root_path / log_dir_name
  if args.run_directory_file is not None:
    pointer = Path(args.run_directory_file).expanduser().resolve()
    pointer.parent.mkdir(parents=True, exist_ok=True)
    with pointer.open("x") as stream:
      json.dump({"task": task_id, "run_dir": str(log_dir)}, stream, indent=2)
      stream.write("\n")

  # Select GPUs based on CUDA_VISIBLE_DEVICES and user specification.
  selected_gpus, num_gpus = select_gpus(args.gpu_ids)

  # Set environment variables for all modes.
  if selected_gpus is None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
  else:
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, selected_gpus))

  if num_gpus <= 1:
    # CPU or single GPU: run directly without torchrunx.
    run_train(task_id, args, log_dir)
  else:
    # Multi-GPU: use torchrunx.
    import torchrunx

    # torchrunx redirects stdout to logging.
    logging.basicConfig(level=logging.INFO)

    # Configure torchrunx logging directory.
    # Priority: 1) existing env var, 2) user flag, 3) default to {log_dir}/torchrunx.
    if "TORCHRUNX_LOG_DIR" not in os.environ:
      if args.torchrunx_log_dir is not None:
        # User specified a value via flag (could be "" to disable).
        os.environ["TORCHRUNX_LOG_DIR"] = args.torchrunx_log_dir
      else:
        # Default: put logs in training directory.
        os.environ["TORCHRUNX_LOG_DIR"] = str(log_dir / "torchrunx")

    print(f"[INFO] Launching training with {num_gpus} GPUs", flush=True)
    torchrunx.Launcher(
      hostnames=["localhost"],
      workers_per_host=num_gpus,
      backend=None,  # Let rsl_rl handle process group initialization.
      copy_env_vars=torchrunx.DEFAULT_ENV_VARS_FOR_COPY + (
        "MUJOCO*", "WARP_CACHE_PATH", "HIMLOCO_RUNTIME_CONFIG",
      ),
    ).run(run_train, task_id, args, log_dir)


def main():
  maybe_print_top_level_help("train")

  # Parse first argument to choose the task.
  # Import tasks to populate the registry.
  import mjlab.tasks  # noqa: F401
  from src.tasks import register_tasks
  register_tasks()

  all_tasks = list_tasks()
  chosen_task, remaining_args = tyro.cli(
    tyro.extras.literal_type_from_choices(all_tasks),
    add_help=False,
    return_unknown_args=True,
    config=mjlab.TYRO_FLAGS,
  )

  args = tyro.cli(
    TrainConfig,
    args=remaining_args,
    default=TrainConfig.from_task(chosen_task),
    prog=sys.argv[0] + f" {chosen_task}",
    config=mjlab.TYRO_FLAGS,
  )
  del remaining_args

  launch_training(task_id=chosen_task, args=args)


if __name__ == "__main__":
  main()
