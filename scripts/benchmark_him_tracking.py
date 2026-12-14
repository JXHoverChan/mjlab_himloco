"""Run the HIM Table-3-style tracking protocol and compare our own policies."""

from src.mujoco_warp_runtime import configure_runtime, verify_runtime

configure_runtime()

import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

from src.benchmarks.him_tracking.protocol import TERRAIN_TYPES


def main():
  parser = argparse.ArgumentParser(description="HIM 风格：地形类型 × 速度类型 × 指令范围的平均跟踪误差")
  actions = parser.add_subparsers(dest="action", required=True)
  run = actions.add_parser("run", help="默认每工况4096个测试×5次试验；仅推理")
  run.add_argument("--checkpoint", type=Path)
  run.add_argument("--checkpoint-root", type=Path, default=Path("logs/rsl_rl/go2_him"))
  run.add_argument("--label", default="HIM baseline")
  run.add_argument("--tests", type=int, default=4096)
  run.add_argument("--repeats", type=int, default=5)
  run.add_argument("--batch-size", type=int, default=512,
                   help="同时仿真的环境数；不改变测试数量。对比时保持一致")
  run.add_argument("--terrain-types", choices=TERRAIN_TYPES, nargs="+", default=list(TERRAIN_TYPES))
  run.add_argument("--seed", type=int, default=20261010)
  run.add_argument("--device", default="cuda:0")
  run.add_argument("--output-dir", type=Path)
  run.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
  verify = actions.add_parser("verify", help="核验数量、等级分配、误差口径、原始数据与哈希")
  verify.add_argument("run_dir", type=Path)
  compare = actions.add_parser("compare", help="同协议自比较表：参考、候选、误差差值")
  compare.add_argument("reference", type=Path)
  compare.add_argument("candidate", type=Path)
  compare.add_argument("--output-dir", type=Path)
  args = parser.parse_args()
  stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d_%H-%M-%S_%f")
  root = Path("artifacts/experiment/him_tracking_benchmark")
  if args.action == "verify":
    from src.benchmarks.him_tracking.results import verify_run
    print(json.dumps(verify_run(args.run_dir), ensure_ascii=False, indent=2))
    return
  if args.action == "compare":
    from src.benchmarks.him_tracking.results import compare_runs
    output = args.output_dir or root/f"compare_{stamp}"
    compare_runs(args.reference, args.candidate, output)
    print(f"Comparison: {output.resolve()/'report.md'}")
    return
  from src.benchmarks.blind_loco.policy import select_latest_checkpoint
  from src.benchmarks.him_tracking.protocol import contract
  contract(args.tests, args.repeats, args.seed, tuple(args.terrain_types))
  if not 1 <= args.batch_size <= args.tests:
    parser.error("batch-size must be in [1,tests]")
  checkpoint = (args.checkpoint or select_latest_checkpoint(args.checkpoint_root)).resolve()
  if not checkpoint.is_file():
    parser.error(f"Missing checkpoint: {checkpoint}")
  output = (args.output_dir or root/stamp).resolve()
  if args.worker:
    runtime = {**verify_runtime(), "role": "him_tracking_benchmark"}
    from src.benchmarks.him_tracking.runner import run_benchmark
    run_benchmark(checkpoint, output, label=args.label, tests=args.tests, repeats=args.repeats,
                  batch_size=args.batch_size, seed=args.seed, device=args.device, terrain_types=args.terrain_types)
    (output / "runtime.json").write_text(json.dumps(runtime, indent=2) + "\n")
    return
  output.mkdir(parents=True, exist_ok=False)
  command = [sys.executable, "-u", "-m", "scripts.benchmark_him_tracking", "run", "--worker",
             "--checkpoint", str(checkpoint), "--output-dir", str(output), "--label", args.label,
             "--tests", str(args.tests), "--repeats", str(args.repeats), "--batch-size", str(args.batch_size),
             "--seed", str(args.seed), "--device", args.device, "--terrain-types", *args.terrain_types]
  (output/"command.json").write_text(json.dumps({"argv": command, "cwd": str(Path.cwd()),
                                               "user_argv": sys.argv}, indent=2)+"\n")
  print(f"[HIM TRACKING] checkpoint={checkpoint}; output={output}", flush=True)
  with (output/"benchmark.log").open("w") as log:
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    try:
      for line in process.stdout:
        print(line, end="", flush=True)
        log.write(line)
        log.flush()
      code = process.wait()
    except BaseException:
      process.terminate()
      process.wait()
      raise
  if code:
    raise SystemExit(code)


if __name__ == "__main__":
  main()
