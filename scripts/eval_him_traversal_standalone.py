#!/usr/bin/env python3
"""Host-agnostic 42-condition 8 m directional terrain traversal evaluator.

Reuses the exact route geometries (`21` routes × `2` speeds = `42` conditions ×
`256` trials = `10,752` trials), initial layouts, contact gates, and CPU trace
scorer from `src/benchmarks/him_traversal.py` and `him_traversal_runtime.py`,
without requiring the retired HPC host, ledger, or fixed 3-policy enum.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from scripts.diagnose_flat_posture import _action_clip, sha, write
from scripts.run_him_traversal import interval as wilson_interval
try:
  from sim2sim.snapshot import read_snapshot
except ModuleNotFoundError:
  from src.snapshot import read_snapshot
from src.benchmarks import him_traversal as p

CORE_FAMILIES = ("stairs", "rough", "blocks")
EXTENSION_FAMILIES = ("gap", "platform")


def _mean_or_none(values: list[float | None]) -> float | None:
  clean = [float(v) for v in values if v is not None]
  return (sum(clean) / len(clean)) if clean else None


def summarize_traversal(
  rows: list[dict[str, Any]],
  *,
  route_list: tuple[p.Route, ...] | list[p.Route],
  protocol: str,
  seed: int,
  label: str,
  checkpoint: str,
  checkpoint_sha256: str,
  compiled_physics_sha256: str,
  policy_unchanged: bool,
) -> dict[str, Any]:
  """Aggregate all 42 condition records and family summaries from trial rows."""
  route_by_case = {p.case_id(r, s): (r, float(s)) for r in route_list for s in p.SPEEDS}
  by_case: dict[str, list[dict[str, Any]]] = {cid: [] for cid in route_by_case}
  for row in rows:
    cid = row["case"]
    if cid not in by_case:
      raise ValueError(f"Unexpected case id in traversal rows: {cid}")
    by_case[cid].append(row)

  case_summaries: list[dict[str, Any]] = []
  family_acc: dict[str, dict[str, Any]] = {}
  for cid, (route, speed) in route_by_case.items():
    group = by_case[cid]
    n = len(group)
    if n == 0:
      raise ValueError(f"Missing trials for case {cid}")
    passed = sum(1 for r in group if r["success"])
    fail_counts = dict(sorted(Counter(",".join(r["failures"]) for r in group if not r["success"]).items()))
    rec = {
      "case": cid,
      "route": route.name,
      "kind": route.kind,
      "severity": route.severity,
      "direction": route.direction,
      "speed": speed,
      "passed": passed,
      "total": n,
      "success_rate": passed / n,
      "wilson_95": wilson_interval(n, passed),
      "failure_counts": fail_counts,
      "mean_max_forward_m": _mean_or_none([r.get("max_forward_m") for r in group]),
      "mean_time_s": _mean_or_none([r.get("time_s") for r in group]),
      "mean_abs_lateral_m": _mean_or_none([r.get("max_abs_lateral_m") for r in group]),
    }
    case_summaries.append(rec)

    fam = family_acc.setdefault(
      route.kind,
      {"cases": 0, "trials": 0, "passed": 0, "failure_counts": Counter()},
    )
    fam["cases"] += 1
    fam["trials"] += n
    fam["passed"] += passed
    fam["failure_counts"].update(fail_counts)

  family_summary = {
    kind: {
      "cases": info["cases"],
      "trials": info["trials"],
      "passed": info["passed"],
      "success_rate": info["passed"] / info["trials"],
      "wilson_95": wilson_interval(info["trials"], info["passed"]),
      "failure_counts": dict(sorted(info["failure_counts"].items())),
    }
    for kind, info in family_acc.items()
  }

  total_trials = sum(c["total"] for c in case_summaries)
  passed_trials = sum(c["passed"] for c in case_summaries)
  core_cases = [c for c in case_summaries if c["kind"] in CORE_FAMILIES]
  ext_cases = [c for c in case_summaries if c["kind"] in EXTENSION_FAMILIES]
  core_trials = sum(c["total"] for c in core_cases)
  core_passed = sum(c["passed"] for c in core_cases)
  ext_trials = sum(c["total"] for c in ext_cases)
  ext_passed = sum(c["passed"] for c in ext_cases)

  case_rate = {c["case"]: c["success_rate"] for c in case_summaries}
  return {
    "protocol": protocol,
    "seed": seed,
    "label": label,
    "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
    "checkpoint": checkpoint,
    "checkpoint_sha256": checkpoint_sha256,
    "compiled_physics_sha256": compiled_physics_sha256,
    "policy_unchanged": policy_unchanged,
    "total_cases": len(case_summaries),
    "total_trials": total_trials,
    "passed_trials": passed_trials,
    "overall_success_rate": passed_trials / total_trials,
    "overall_wilson_95": wilson_interval(total_trials, passed_trials),
    "core_30_cases": len(core_cases),
    "core_30_trials": core_trials,
    "core_30_passed": core_passed,
    "core_30_success_rate": (core_passed / core_trials) if core_trials else 0.0,
    "extension_12_cases": len(ext_cases),
    "extension_12_trials": ext_trials,
    "extension_12_passed": ext_passed,
    "extension_12_success_rate": (ext_passed / ext_trials) if ext_trials else 0.0,
    "cases_ge_95pct": sum(1 for c in case_summaries if c["success_rate"] >= 0.95),
    "cases_ge_90pct": sum(1 for c in case_summaries if c["success_rate"] >= 0.90),
    "hard_tier_cases": {cid: case_rate[cid] for cid in p.HARD_TIER_CASES if cid in case_rate},
    "family_summary": family_summary,
    "cases": case_summaries,
  }


def write_cases_csv(path: Path, cases: list[dict[str, Any]]) -> None:
  """Write compact per-case table CSV for offline spreadsheet/notebook inspection."""
  fields = [
    "case",
    "route",
    "kind",
    "severity",
    "direction",
    "speed",
    "passed",
    "total",
    "success_rate",
    "mean_max_forward_m",
    "mean_time_s",
    "mean_abs_lateral_m",
    "failure_counts",
  ]
  with path.open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    for row in cases:
      out = {k: row[k] for k in fields}
      out["failure_counts"] = json.dumps(row["failure_counts"], ensure_ascii=False, sort_keys=True)
      writer.writerow(out)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint", type=Path, help="Path to model_*.pt checkpoint (required unless --verify-geometry-only).")
  parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for traversal traces and summary.")
  parser.add_argument("--seed", type=int, choices=p.SEEDS, default=p.SEEDS[0], help="Evaluation layout seed.")
  parser.add_argument("--device", default="cuda:0", help="Compute device (default: cuda:0).")
  parser.add_argument("--label", default="him_traversal", help="Human-readable run label.")
  parser.add_argument("--verify-geometry-only", action="store_true", help="CPU-only geometry verification; exits without GPU.")
  return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
  args = parse_args(argv)
  output = args.output_dir.resolve()
  output.mkdir(parents=True, exist_ok=True)

  if args.verify_geometry_only:
    from src.benchmarks.him_traversal_runtime import verify_geometry

    geo = verify_geometry()
    summary = {"status": "verified", "checked_routes": len(geo)}
    write(output / "geometry_check.json", summary)
    print(json.dumps(summary), flush=True)
    return 0

  if args.checkpoint is None:
    raise ValueError("--checkpoint is required unless --verify-geometry-only is set")
  checkpoint = args.checkpoint.resolve()
  if not checkpoint.is_file():
    raise FileNotFoundError(f"Missing checkpoint: {checkpoint}")

  params_dir = checkpoint.parent / "params"
  saved = read_snapshot(params_dir / "env.yaml")
  agent = read_snapshot(params_dir / "agent.yaml")
  saved_history = int(saved["observations"]["actor"]["history_length"])
  saved_clip = _action_clip(agent.get("clip_actions"))

  from src.mujoco_warp_runtime import configure_runtime

  configure_runtime()

  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.utils.torch import configure_torch_backends
  from src.benchmarks.blind_loco.policy import load_policy, state_sha
  from src.benchmarks.blind_loco.runner import compiled_physics_sha
  from src.benchmarks.him_traversal_runtime import evaluate_route, make_cfg
  from src.nan_diagnostics import install_nan_diagnostics

  configure_torch_backends()
  actor, history_length, info = load_policy(checkpoint, args.device)
  if history_length != saved_history:
    raise ValueError(f"Policy history ({history_length}) differs from saved env ({saved_history})")
  if _action_clip(info.get("clip_actions")) != saved_clip:
    raise ValueError("Policy clip_actions differs from saved agent.yaml")
  before_sha = state_sha(actor)

  route_list = p.routes()
  cfg = make_cfg(route_list, args.seed, history_length)
  cfg.sim.nan_guard.enabled = True
  cfg.sim.nan_guard.output_dir = str(output / "nan_guard")

  env = ManagerBasedRlEnv(cfg, device=args.device)
  all_rows: list[dict[str, Any]] = []
  try:
    if abs(env.step_dt - p.STEP_DT) > 1e-9:
      raise RuntimeError(f"Unexpected control step dt: {env.step_dt}")
    if install_nan_diagnostics(env, task_id="HIM-traversal-standalone", log_dir=output) is None:
      raise RuntimeError("Detailed numerical diagnostics could not be enabled")
    physics_sha = compiled_physics_sha(env.sim.mj_model)

    for col, route in enumerate(route_list):
      route_dir = output / route.name
      route_dir.mkdir(parents=True, exist_ok=True)
      rows = evaluate_route(env, actor, route, col, args.seed, info["clip_actions"], route_dir, physics_sha)
      write(route_dir / "trials.json", rows)
      if state_sha(actor) != before_sha:
        raise RuntimeError(f"Policy weights changed during route {route.name}")
      all_rows.extend(rows)
      passed = sum(1 for r in rows if r["success"])
      print(
        f"[TRAVERSAL] {args.label} seed={args.seed} ({col + 1}/{len(route_list)}) "
        f"route={route.name} passed={passed}/{len(rows)} ({passed / len(rows):.1%})",
        flush=True,
      )
  finally:
    env.close()

  expected_trials = len(route_list) * len(p.SPEEDS) * p.TRIALS_PER_CASE
  if len(all_rows) != expected_trials:
    raise RuntimeError(f"Incomplete traversal population: {len(all_rows)} != {expected_trials}")

  summary = summarize_traversal(
    all_rows,
    route_list=route_list,
    protocol=p.PROTOCOL,
    seed=args.seed,
    label=args.label,
    checkpoint=str(checkpoint),
    checkpoint_sha256=sha(checkpoint),
    compiled_physics_sha256=physics_sha,
    policy_unchanged=(state_sha(actor) == before_sha),
  )
  write(output / "summary.json", summary)
  write_cases_csv(output / "cases.csv", summary["cases"])
  print(
    json.dumps(
      {
        "protocol": summary["protocol"],
        "seed": summary["seed"],
        "overall_success_rate": summary["overall_success_rate"],
        "core_30_success_rate": summary["core_30_success_rate"],
        "extension_12_success_rate": summary["extension_12_success_rate"],
        "cases_ge_95pct": summary["cases_ge_95pct"],
        "summary": str(output / "summary.json"),
      }
    ),
    flush=True,
  )
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
