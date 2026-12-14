"""CPU unit tests for scripts/eval_flat_posture_standalone.py."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.eval_flat_posture_standalone import (
  build_policy_action_contract,
  summarize_posture_results,
)
try:
  from sim2sim.snapshot import read_snapshot
except ModuleNotFoundError:
  from src.snapshot import read_snapshot

ROOT = Path(__file__).resolve().parents[1]


def _pick_staging_checkpoint() -> Path | None:
  candidates = sorted(ROOT.glob("sim2sim/staging/*/model_*.pt"))
  for ckpt in candidates:
    if (ckpt.parent / "params/env.yaml").is_file() and (ckpt.parent / "params/agent.yaml").is_file():
      return ckpt
  return None


def test_cli_help_runs_on_cpu() -> None:
  proc = subprocess.run(
    [sys.executable, "scripts/eval_flat_posture_standalone.py", "--help"],
    cwd=ROOT,
    capture_output=True,
    text=True,
    check=False,
  )
  assert proc.returncode == 0
  assert "--checkpoint" in proc.stdout
  assert "--output-dir" in proc.stdout
  assert "--preflight" in proc.stdout


def test_build_policy_action_contract_checks_history_and_clip() -> None:
  contract = build_policy_action_contract({"history_length": 24, "clip_actions": 100.0}, 24, {"clip_actions": 100.0})
  assert contract["history_length"] == 24
  assert contract["clip_actions"] == 100.0

  with pytest.raises(ValueError, match="history"):
    build_policy_action_contract({"history_length": 20, "clip_actions": 100.0}, 24, {"clip_actions": 100.0})
  with pytest.raises(ValueError, match="clipping"):
    build_policy_action_contract({"history_length": 24, "clip_actions": 50.0}, 24, {"clip_actions": 100.0})


def test_summarize_posture_results_schema(tmp_path: Path) -> None:
  ckpt = tmp_path / "model_100.pt"
  ckpt.write_bytes(b"fake-ckpt")
  runs = [{"case": f"c{i // 4}", "orientation_seed": i % 4, "accepted": (i != 0)} for i in range(28)]
  payload = summarize_posture_results(
    checkpoint=ckpt,
    device="cuda:0",
    num_envs=28,
    results=runs,
    policy_unchanged=True,
    policy_contract={"history_length": 24, "clip_actions": 100.0},
    sensor_primary_order=["FL_foot_collision", "FR_foot_collision", "RL_foot_collision", "RR_foot_collision"],
    joint_state_names=["j1"],
    found_without_positive_force_samples=0,
  )
  assert payload["groups"] == 28
  assert payload["accepted"] is False
  assert payload["accepted_runs"] == 27
  assert len(payload["checkpoint_sha256"]) == 64


def test_preflight_on_cpu_without_cuda(tmp_path: Path) -> None:
  ckpt = _pick_staging_checkpoint()
  if ckpt is None:
    pytest.skip("No staged checkpoint with params/*.yaml available locally")
  saved = read_snapshot(ckpt.parent / "params/env.yaml")
  if not any(s.get("name") == "feet_ground_contact" for s in saved["scene"]["sensors"]):
    pytest.skip("Staged env.yaml uses a different foot sensor layout")
  out = tmp_path / "posture_preflight"
  proc = subprocess.run(
    [
      sys.executable,
      "scripts/eval_flat_posture_standalone.py",
      "--checkpoint",
      str(ckpt),
      "--output-dir",
      str(out),
      "--num-envs",
      "28",
      "--preflight",
    ],
    cwd=ROOT,
    capture_output=True,
    text=True,
    check=False,
  )
  assert proc.returncode == 0, proc.stderr
  info = json.loads(proc.stdout)
  assert info["status"] == "passed"
  assert info["groups"] == 28
  assert info["num_envs"] == 28
  assert info["cuda_initialized"] is False
