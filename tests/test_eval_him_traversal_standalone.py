"""CPU unit tests for scripts/eval_him_traversal_standalone.py."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys

from scripts.eval_him_traversal_standalone import summarize_traversal, write_cases_csv
from src.benchmarks import him_traversal as p

ROOT = Path(__file__).resolve().parents[1]


def test_cli_help_runs_on_cpu() -> None:
  proc = subprocess.run(
    [sys.executable, "scripts/eval_him_traversal_standalone.py", "--help"],
    cwd=ROOT,
    capture_output=True,
    text=True,
    check=False,
  )
  assert proc.returncode == 0
  assert "--checkpoint" in proc.stdout
  assert "--output-dir" in proc.stdout
  assert "--verify-geometry-only" in proc.stdout


def test_summarize_traversal_computes_42_cases_and_family_breakdowns(tmp_path: Path) -> None:
  routes = p.routes()
  assert len(routes) == 21
  rows = []
  for route in routes:
    for speed in p.SPEEDS:
      cid = p.case_id(route, speed)
      for test_idx in range(10):
        # fail 2/10 on gap_60cm only so core_30=100%, extension_12<100%
        ok = not (route.name == "gap_60cm" and test_idx < 2)
        rows.append(
          {
            "case": cid,
            "test": test_idx,
            "evaluation_seed": 20261010,
            "success": ok,
            "failures": [] if ok else ["pit_entry"],
            "time_s": 10.0,
            "steps": 525,
            "max_forward_m": 8.2 if ok else 2.1,
            "max_abs_lateral_m": 0.12,
          }
        )

  summary = summarize_traversal(
    rows,
    route_list=routes,
    protocol=p.PROTOCOL,
    seed=20261010,
    label="unit_test",
    checkpoint="/tmp/model_3000.pt",
    checkpoint_sha256="a" * 64,
    compiled_physics_sha256="b" * 64,
    policy_unchanged=True,
  )
  assert summary["total_cases"] == 42
  assert summary["total_trials"] == 420
  assert summary["passed_trials"] == 416
  assert summary["core_30_cases"] == 30
  assert summary["core_30_success_rate"] == 1.0
  assert summary["extension_12_cases"] == 12
  assert summary["extension_12_passed"] == 116
  assert summary["cases_ge_95pct"] == 40
  assert summary["family_summary"]["stairs"]["cases"] == 12
  assert summary["family_summary"]["gap"]["failure_counts"] == {"pit_entry": 4}
  assert len(summary["cases"]) == 42

  csv_path = tmp_path / "cases.csv"
  write_cases_csv(csv_path, summary["cases"])
  lines = csv_path.read_text().strip().splitlines()
  assert len(lines) == 43
