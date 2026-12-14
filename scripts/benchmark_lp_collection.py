"""LP-ACRL 采样性能对照；只采样，不更新网络参数，不保存训练权重。

从项目根目录运行：
  python -m scripts.benchmark_lp_collection --num-envs 6144 --patch-sizes 128
  # 比较小地图必须显式定义能容纳参考轨迹的短诊断任务：
  python -m scripts.benchmark_lp_collection --num-envs 6144 \
    --patch-sizes 128 32 8 --episode-length-s 0.8
  python -m scripts.benchmark_lp_collection --num-envs 6144 \
    --sensor-modes all no-terrain-scan no-foot-scan no-scans

每个配置用独立进程，初始化/预热与稳定计时分开；结果保存在 output-dir。
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, replace
from datetime import datetime
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
SENSOR_MODES = ("all", "no-terrain-scan", "no-foot-scan", "no-scans")


def write_json(path, value):
  Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def configure_case(args):
  """Load a fresh training config; ablations remove sensors AND their consumers."""
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
  from src.tasks import register_tasks
  from src.tasks.velocity.mdp.reward_profiles import apply_him_reward_profile

  register_tasks()
  cfg = load_env_cfg(args.task)
  changes = {"patch_size": args.patch_sizes[0], "terrain_representation": args.terrain_representation}
  # Reconstruct the dataclass, as the training CLI does for nested overrides.
  cfg = replace(cfg, lp_acrl=replace(cfg.lp_acrl, **changes),
                episode_length_s=args.episode_length_s)
  cfg.validate_task_geometry()
  cfg.scene.num_envs = args.num_envs
  cfg.seed = args.seed
  cfg.scene.terrain.terrain_generator.seed = args.seed
  cfg.sim.nan_guard.enabled = True
  cfg.sim.nan_guard.buffer_size = 200
  cfg.sim.nan_guard.output_dir = str(args.output_dir / "nan")
  apply_him_reward_profile(cfg, args.reward_profile)
  disabled = set()
  mode = args.sensor_modes[0]
  if mode in ("no-terrain-scan", "no-scans"):
    disabled.add("terrain_scan")
  if mode in ("no-foot-scan", "no-scans"):
    disabled.add("foot_height_scan")
  names = {sensor.name for sensor in cfg.scene.sensors}
  if not disabled <= names:
    raise ValueError(f"Requested sensor ablation not available: {disabled - names}")
  removed = []
  for group_name, group in cfg.observations.items():
    for term_name, term in list(group.terms.items()):
      if term is not None and term.params.get("sensor_name") in disabled:
        removed.append(f"{group_name}.{term_name}")
        del group.terms[term_name]
  # Never leave a reward/termination reading a removed sensor.
  for manager in ("rewards", "terminations", "events", "metrics", "curriculum"):
    for name, term in getattr(cfg, manager).items():
      if term is not None and any(isinstance(value, str) and value in disabled
                                  for value in term.params.values()):
        raise ValueError(f"{manager}.{name} depends on a disabled sensor")
  cfg.scene.sensors = tuple(s for s in cfg.scene.sensors if s.name not in disabled)
  agent = load_rl_cfg(args.task)
  agent.seed = args.seed
  if args.steps_per_rollout is not None:
    agent.num_steps_per_env = args.steps_per_rollout
  return cfg, agent, removed


def worker(args, output):
  from src.mujoco_warp_runtime import configure_runtime, write_runtime_provenance
  configure_runtime()
  runtime = write_runtime_provenance(output / "runtime.json", role="lp_collection_benchmark")
  import torch
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_runner_cls
  from mjlab.utils.os import dump_yaml
  from mjlab.utils.torch import configure_torch_backends
  from rsl_rl.utils import check_nan
  from rsl_rl.utils.log_writer import LogWriter

  class MemoryWriter(LogWriter):
    """Keep the real per-step logger bookkeeping, without files or network."""
    def add_scalar(self, tag, scalar_value, global_step):
      raise RuntimeError("The collection benchmark must not call logger.log()")

  cfg, agent_cfg, removed = configure_case(args)
  configure_torch_backends()
  device = torch.device(args.device)
  if device.type != "cuda" or not torch.cuda.is_available():
    raise ValueError("This benchmark requires a CUDA device")
  sync = lambda: torch.cuda.synchronize(device)
  dump_yaml(output / "env.yaml", cfg)
  dump_yaml(output / "agent.yaml", agent_cfg)
  package_names = ("torch", "mujoco", "mujoco-warp", "warp-lang", "mjlab", "rsl-rl-lib")
  installed = {dist.metadata["Name"].lower(): dist.version for dist in importlib.metadata.distributions()}
  record = {
    "status": "initializing", "terrain_representation": args.terrain_representation, "runtime": runtime, "task": args.task, "patch_size_m": args.patch_sizes[0],
    "sensor_mode": args.sensor_modes[0], "removed_observations": removed,
    "num_envs": args.num_envs, "seed": args.seed,
    "episode_length_s": cfg.episode_length_s,
    "task_geometry": cfg.validate_task_geometry(),
    "steps_per_rollout": agent_cfg.num_steps_per_env,
    "lp_acrl": asdict(cfg.lp_acrl), "actor_checkpoint": str(args.actor_checkpoint) if args.actor_checkpoint else None,
    "python": sys.version, "platform": platform.platform(), "device": str(device),
    "gpu": torch.cuda.get_device_name(device), "torch_cuda": torch.version.cuda,
    "packages": {name: installed.get(name) for name in package_names},
    "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                      for folder in (ROOT / "src", ROOT / "scripts")
                      for p in folder.rglob("*.py")},
    "semantics": "真实训练采样路径；不算回报、不做优化器更新、不写checkpoint。保留归一化更新、课程更新、重置、NaN检查和日志逐步记账。扫描消融移除相应观测，改变critic维度，仅用于诊断。",
  }
  write_json(output / "result.json", record)
  started = time.perf_counter()
  print("[COLLECTION] initializing environment (terrain generation / compilation / CUDA graphs)", flush=True)
  assets=None
  if args.heightfield_asset_cache is not None:
    if args.terrain_representation!='bank':
      raise ValueError('Exact resource cache is supported by bank authoring, not the native atlas constructor')
    from src.terrain_asset_cache import HeightfieldAssetCache
    assets=HeightfieldAssetCache(args.heightfield_asset_cache)
  record['heightfield_asset_cache']=str(args.heightfield_asset_cache) if args.heightfield_asset_cache else None
  class CollectionEnv(ManagerBasedRlEnv):
    def __init__(self,cfg,*,device):
      self.shared_terrain_assets=assets
      super().__init__(cfg,device=device)
  import faulthandler
  if args.init_stack_after_s:
    faulthandler.dump_traceback_later(args.init_stack_after_s, repeat=True)
  try:
    env = CollectionEnv(cfg, device=str(device))
  finally:
    if args.init_stack_after_s:
      faulthandler.cancel_dump_traceback_later()
  try:
    from src.nan_diagnostics import install_nan_diagnostics
    diagnostics = install_nan_diagnostics(env, task_id=args.task, log_dir=output)
    if diagnostics is None:
      raise RuntimeError("Performance measurement requires enabled numerical diagnostics")
    sync()
    record["environment_init_seconds"] = time.perf_counter() - started
    print(f"[COLLECTION] environment initialized: {record['environment_init_seconds']:.2f} s", flush=True)
    started = time.perf_counter()
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = load_runner_cls(args.task)(wrapped, asdict(agent_cfg), log_dir=None, device=str(device))
    diagnostics.bind_runner(runner)
    if args.actor_checkpoint:
      checkpoint = torch.load(args.actor_checkpoint, map_location=device, weights_only=False)
      runner.alg.get_policy().load_state_dict(checkpoint["actor_state_dict"], strict=True)
      record["actor_checkpoint_iteration"] = checkpoint.get("iter")
      record["actor_checkpoint_sha256"] = hashlib.sha256(args.actor_checkpoint.read_bytes()).hexdigest()
    runner.alg.train_mode()
    runner.logger.writer = MemoryWriter()
    sync()
    record["runner_init_seconds"] = time.perf_counter() - started
    # Network construction consumes a shape-dependent number of random draws.
    # Reset afterwards, so all cases start with the same environment RNG seed.
    env.reset(seed=args.seed)
    obs = wrapped.get_observations().to(device)
    record["observation_shapes"] = {key: list(value.shape) for key, value in obs.items()}
    m = env.sim.mj_model
    record["model"] = {name: int(getattr(m, name)) for name in ("ngeom", "nbody", "nv", "nhfield", "nhfielddata")}
    record["solver_capacities"] = {name: int(getattr(env.sim.wp_data,name))
        for name in ("nconmax","naconmax","njmax","njmax_nnz","naccdmax","nvmax")
        if hasattr(env.sim.wp_data,name)}
    record["model"]["broadphase"] = str(env.sim.wp_model.opt.broadphase)
    record["model"]["candidate_pairs"] = int(env.sim.wp_model.nxn_geom_pair_filtered.shape[0])
    if hasattr(env, "_task_terrain_bank"):
      record["terrain_bank"] = env._task_terrain_bank.provenance()
    record["expanded_model_fields"] = {
      name: {"shape": list(getattr(env.sim.wp_model, name).shape),
             "bytes": int(getattr(env.sim.wp_model, name).capacity)}
      for name in sorted(env.sim.expanded_fields)
    }
    record["control_dt_s"] = env.step_dt
    record["decimation"] = cfg.decimation
    course = runner._lp_controller()

    def course_state():
      sampler = course.sampler
      return {"catalogue_tasks": len(sampler.tasks),
              "eligible_tasks": int(sampler.active_mask.sum()),
              "uniform_cold_start": not sampler.ready,
              "tasks_with_progress_estimate": int((sampler.windows >= 2).sum())}

    record["initial_course"] = course_state()
    actor_hash = hashlib.sha256()
    for name, parameter in runner.alg.get_policy().named_parameters():
      actor_hash.update(name.encode())
      actor_hash.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    record["initial_actor_parameters_sha256"] = actor_hash.hexdigest()
    parameters = [(p, p.detach().clone()) for module in (runner.alg.actor, runner.alg.critic, runner.alg.target_encoder)
                  for p in module.parameters()]
    ended = torch.zeros((), dtype=torch.int64, device=device)
    timings = defaultdict(list)

    def timed(name, function, *values):
      sync()
      start = time.perf_counter()
      result = function(*values)
      sync()
      timings[name].append(time.perf_counter() - start)
      return result

    def collect(count, detailed=False):
      nonlocal obs
      for _ in range(count):
        invoke = timed if detailed else lambda name, fn, *v: fn(*v)
        actions = invoke("policy_and_value", runner.alg.act, obs)
        obs, rewards, dones, extras = invoke("env_step_inclusive", wrapped.step, actions.to(wrapped.device))
        if runner.cfg.get("check_for_nan", True):
          invoke("check_nan", check_nan, obs, rewards, dones)
        obs, rewards, dones = obs.to(device), rewards.to(device), dones.to(device)
        invoke("process_env_step", runner.alg.process_env_step, obs, rewards, dones, extras)
        intrinsic = runner.alg.intrinsic_rewards if runner.cfg["algorithm"]["rnd_cfg"] else None
        invoke("logger_bookkeeping", runner.logger.process_env_step, rewards, dones, extras, intrinsic)
        ended.add_(dones.sum())

    with torch.inference_mode():
      record["status"] = "warming_up"
      write_json(output / "result.json", record)
      started = time.perf_counter()
      for index in range(args.warmup_rollouts):
        collect(agent_cfg.num_steps_per_env)
        runner.alg.storage.clear()
        runner.logger.ep_extras.clear()
        sync()
        print(f"[COLLECTION] warmup {index + 1}/{args.warmup_rollouts}", flush=True)
      record["warmup_seconds"] = time.perf_counter() - started
      ended.zero_()
      samples = []
      torch.cuda.reset_peak_memory_stats(device)
      measurement_started_unix = time.time()
      for index in range(args.measure_rollouts):
        sync()
        start = time.perf_counter()
        collect(agent_cfg.num_steps_per_env)
        sync()
        seconds = time.perf_counter() - start
        samples.append(seconds)
        runner.alg.storage.clear()
        runner.logger.ep_extras.clear()
        print(f"[COLLECTION] measured {index + 1}/{args.measure_rollouts}: {seconds:.6f} s/rollout", flush=True)
      record.update(status="measured", measurement_window_unix_s=[measurement_started_unix,time.time()], rollout_seconds=samples,
                    median_rollout_seconds=statistics.median(samples),
                    median_step_ms=statistics.median(samples) * 1000 / agent_cfg.num_steps_per_env,
                    env_steps_per_second=args.num_envs * agent_cfg.num_steps_per_env / statistics.median(samples),
                    measured_episode_ends=int(ended.item()), final_course=course_state(),
                    torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                    torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                    cuda_free_total_bytes=list(torch.cuda.mem_get_info(device)))
      write_json(output / "result.json", record)
      # Extra synchronization changes execution overlap: these are diagnostic
      # times, never mixed into the stable rollout timings above.
      if args.breakdown_steps:
        originals = {}
        for name in ("step", "forward", "sense"):
          original = getattr(env.sim, name)
          originals[name] = original
          setattr(env.sim, name, lambda fn=original, key=name: timed("sim_" + key, fn))
        try:
          for _ in range(args.breakdown_steps):
            collect(1, detailed=True)
            runner.alg.storage.clear()
            runner.logger.ep_extras.clear()
        finally:
          for name, original in originals.items():
            setattr(env.sim, name, original)
        record["synchronized_breakdown"] = {
          name: {"calls": len(values), "total_seconds": sum(values),
                 "ms_per_control_step": sum(values) * 1000 / args.breakdown_steps}
          for name, values in timings.items()}
      record["network_parameters_unchanged"] = all(torch.equal(p, initial) for p, initial in parameters)
      if not record["network_parameters_unchanged"]:
        raise RuntimeError("Network parameters changed without an optimizer step")
      record["status"] = "complete"
      write_json(output / "result.json", record)
  finally:
    env.close()


def summarize(output, results):
  lines = ["# LP-ACRL 采样性能", "", "稳定采样含策略/价值推理、环境步进、NaN检查、存储和日志记账；不含学习、初始化、预热。",
           f"本次显式诊断回合时长：{results[0].get('episode_length_s')} s。短回合会改变重置频率，不能冒充20秒正式训练的采样耗时。",
           "扫描关闭的配置会移除对应观测，改变critic维度，仅用于定位瓶颈。每组独立进程，网络参数无优化器更新；归一化和课程按采样流程更新。", "",
           "| patch (m) | 扫描模式 | 环境初始化 (s) | runner初始化 (s) | 24步或指定rollout中位数 (s) | 单步 (ms) | 环境步/s | broadphase |",
           "|---:|---|---:|---:|---:|---:|---:|---|"]
  for result in results:
    if result["status"] != "complete":
      lines.append(f"| {result['patch_size_m']} | {result['sensor_mode']} | 失败，查看该组日志 | | | | | |")
      continue
    lines.append(f"| {result['patch_size_m']:g} | {result['sensor_mode']} | {result['environment_init_seconds']:.2f} | "
                 f"{result['runner_init_seconds']:.2f} | {result['median_rollout_seconds']:.4f} | "
                 f"{result['median_step_ms']:.3f} | {result['env_steps_per_second']:.0f} | {result['model']['broadphase']} |")
  if any(result.get("synchronized_breakdown") for result in results):
    lines += ["", "## 分段诊断计时（毫秒/控制步，额外同步）", "",
              "| patch (m) | 扫描模式 | 物理步进 | 状态刷新 | 扫描/BVH | 策略与价值 | 存储/归一化 |",
              "|---:|---|---:|---:|---:|---:|---:|"]
    for result in results:
      parts = result.get("synchronized_breakdown")
      if parts:
        values = [parts[key]["ms_per_control_step"] for key in
                  ("sim_step", "sim_forward", "sim_sense", "policy_and_value", "process_env_step")]
        lines.append(f"| {result['patch_size_m']:g} | {result['sensor_mode']} | "
                     + " | ".join(f"{value:.3f}" for value in values) + " |")
  lines += ["", "每组 result.json 保存逐次计时、模型规模、采样状态、版本、源码哈希和显存信息。",
            "synchronized_breakdown 是额外同步后的诊断计时；env_step_inclusive 包含 sim_step/forward/sense，不能相加，也不能替代稳定计时。",
            "若 all 与 no-scans 差异明显，再测 no-terrain-scan、no-foot-scan 区分两种扫描。",
            "缩小地块也会改变地形、出界终止和课程分数；性能结果不代表小地块训练等价。"]
  (output / "report.md").write_text("\n".join(lines) + "\n")
  write_json(output / "summary.json", results)


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--task", default="Unitree-Go2-HIM-LP-ACRL")
  parser.add_argument("--num-envs", type=int, default=6144)
  parser.add_argument("--terrain-representation", choices=("atlas", "bank"), default="bank")
  parser.add_argument("--patch-sizes", type=float, nargs="+", default=[128.])
  parser.add_argument("--episode-length-s", type=float, default=20.,
                      help="显式任务时长；比较128/32/8地图可用0.8秒。不会自动缩短，也不绕过任务几何校验")
  parser.add_argument("--sensor-modes", choices=SENSOR_MODES, nargs="+", default=["all", "no-scans"])
  parser.add_argument("--warmup-rollouts", type=int, default=1)
  parser.add_argument("--measure-rollouts", type=int, default=3)
  parser.add_argument("--steps-per-rollout", type=int, help="省略时使用训练配置的24步")
  parser.add_argument("--breakdown-steps", type=int, default=4, help="额外做逐段同步计时的控制步数；0为关闭")
  parser.add_argument("--actor-checkpoint", type=Path, help="仅加载actor参数/归一化；不恢复课程，critic为新建")
  parser.add_argument("--reward-profile", choices=("baseline_v2", "legacy"), default="baseline_v2")
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--output-dir", type=Path)
  parser.add_argument("--heightfield-asset-cache",type=Path,help="仅bank；使用配对验证生成的准确网格缓存，严格检查构建器和内容指纹")
  parser.add_argument("--init-stack-after-s",type=int,default=0,help="初始化超过指定秒数时仅打印CPU栈；0关闭，不中断进程")
  parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
  args = parser.parse_args()
  if (args.num_envs < 1 or args.warmup_rollouts < 1 or args.measure_rollouts < 1 or args.breakdown_steps < 0
      or (args.steps_per_rollout is not None and args.steps_per_rollout < 1)
      or not math.isfinite(args.episode_length_s) or args.episode_length_s <= 0):
    parser.error("环境数、预热/测量次数和rollout步数必须大于0；分段计时步数不可为负")
  if len(set(args.patch_sizes)) != len(args.patch_sizes) or len(set(args.sensor_modes)) != len(args.sensor_modes):
    parser.error("patch-sizes和sensor-modes不能有重复项")
  if args.actor_checkpoint is not None:
    args.actor_checkpoint = args.actor_checkpoint.expanduser().resolve(strict=True)
  if args.worker:
    if args.output_dir is None or len(args.patch_sizes) != 1 or len(args.sensor_modes) != 1:
      parser.error("worker requires one case and an output directory")
    worker(args, args.output_dir)
    return
  stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d_%H-%M-%S")
  output = (args.output_dir or ROOT / "artifacts/experiment/lp_collection" / stamp).resolve()
  output.mkdir(parents=True, exist_ok=False)
  write_json(output / "command.json", {"argv": sys.argv, "python": sys.executable, "cwd": str(Path.cwd())})
  results = []
  for patch in args.patch_sizes:
    for mode in args.sensor_modes:
      case = output / f"patch_{patch:g}_{mode}"
      case.mkdir()
      command = [sys.executable, "-u", "-m", "scripts.benchmark_lp_collection", "--worker",
                 "--task", args.task, "--num-envs", str(args.num_envs),
                 "--terrain-representation", args.terrain_representation, "--patch-sizes", str(patch),
                 "--sensor-modes", mode, "--warmup-rollouts", str(args.warmup_rollouts),
                 "--measure-rollouts", str(args.measure_rollouts), "--breakdown-steps", str(args.breakdown_steps),
                 "--episode-length-s", str(args.episode_length_s),
                 "--init-stack-after-s", str(args.init_stack_after_s),
                 "--seed", str(args.seed), "--device", args.device, "--reward-profile", args.reward_profile,
                 "--output-dir", str(case)]
      for name in ("steps_per_rollout", "actor_checkpoint", "heightfield_asset_cache"):
        if getattr(args, name) is not None:
          command += ["--" + name.replace("_", "-"), str(getattr(args, name))]
      write_json(case / "command.json", {"argv": command})
      print(f"[COLLECTION] START patch={patch:g} mode={mode}; log={case / 'benchmark.log'}", flush=True)
      with (case / "benchmark.log").open("w") as stream:
        process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, bufsize=1)
        try:
          for line in process.stdout:
            stream.write(line)
            stream.flush()
            if line.startswith("[COLLECTION]"):
              print(line, end="", flush=True)
          code = process.wait()
        except BaseException:
          process.terminate()
          process.wait()
          raise
      result = json.loads((case / "result.json").read_text()) if (case / "result.json").exists() else {}
      if code or result.get("status") != "complete":
        result.update(status="failed", patch_size_m=patch, sensor_mode=mode, exit_code=code,
                      episode_length_s=args.episode_length_s)
        results.append(result)
        summarize(output, results)
        raise SystemExit(f"Case failed; see {case / 'benchmark.log'}")
      results.append(result)
      summarize(output, results)
      print(f"[COLLECTION] DONE {patch:g}/{mode}: {result['median_rollout_seconds']:.6f} s/rollout", flush=True)
  print(f"[COLLECTION] COMPLETE: {output / 'report.md'}", flush=True)


if __name__ == "__main__":
  main()
