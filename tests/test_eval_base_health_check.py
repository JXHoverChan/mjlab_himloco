"""CPU unit tests for scripts/eval_base_health_check.py."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from scripts.eval_base_health_check import (
  FLAT_SWEEP_CASES,
  build_flat_health_cfg,
  summarize_flat_case,
)

ROOT = Path(__file__).resolve().parents[1]


def _pick_staging_checkpoint() -> Path | None:
  candidates = sorted(ROOT.glob("sim2sim/staging/*/model_*.pt"))
  for ckpt in candidates:
    if (ckpt.parent / "params/env.yaml").is_file():
      return ckpt
  return None


def test_cli_help_runs_on_cpu() -> None:
  proc = subprocess.run(
    [sys.executable, "scripts/eval_base_health_check.py", "--help"],
    cwd=ROOT,
    capture_output=True,
    text=True,
    check=False,
  )
  assert proc.returncode == 0
  assert "--checkpoint" in proc.stdout
  assert "--collision-envs" in proc.stdout
  assert "--preflight" in proc.stdout


def test_build_flat_health_cfg_detects_phase_and_attaches_sensors(tmp_path: Path) -> None:
  env_yaml = tmp_path / "env.yaml"
  env_yaml.write_text(
    "observations:\n"
    "  actor:\n"
    "    terms:\n"
    "      phase:\n"
    "        func: src.tasks.velocity.mdp.observations:adaptive_gait_phase\n"
    "        params:\n"
    "          freq_base: 1.8\n"
  )
  cfg, phase_mode = build_flat_health_cfg(24, 20261010, env_yaml)
  assert phase_mode == "adaptive_gait_phase"
  names = {s.name for s in cfg.scene.sensors}
  assert {"feet", "leg_self_contact", "body_ground_touch", "hip_ground_touch", "thigh_ground_touch", "calf_ground_touch"} <= names


def test_summarize_flat_case_computes_gait_and_non_redline_calf() -> None:
  t = 300
  vx = np.full(t, 0.80)
  vy = np.zeros(t)
  wz = np.zeros(t)
  vz = np.zeros(t)
  bz = np.full(t, 0.30)
  roll = np.zeros(t)
  pitch = np.zeros(t)
  contact = np.zeros((t, 4), dtype=bool)
  force = np.zeros((t, 4))
  clr = np.zeros((t, 4))
  for step in range(t):
    diag_a = (step % 20) < 10
    contact[step] = [diag_a, not diag_a, not diag_a, diag_a]
    force[step] = np.where(contact[step], 35.0, 0.0)
    clr[step] = np.where(contact[step], 0.0, 0.06)
  tau = np.full((t, 12), 2.0)
  jvel = np.full((t, 12), 1.0)
  zeros = np.zeros(t)
  calf = np.zeros(t)
  calf[150:155] = 12.0  # >1N reference only, <30N

  res = summarize_flat_case(
    name="fwd_0.80",
    cmd=(0.80, 0.0, 0.0),
    valid_end=t,
    fail_reason=None,
    first_fail_step=None,
    vx=vx,
    vy=vy,
    wz=wz,
    vz=vz,
    base_z_rel=bz,
    roll_deg=roll,
    pitch_deg=pitch,
    foot_contact=contact,
    foot_force_n=force,
    foot_clearance_m=clr,
    qfrc_actuator=tau,
    joint_vel=jvel,
    self_f=zeros,
    body_f=zeros,
    hip_f=zeros,
    thigh_f=zeros,
    calf_f=calf,
  )
  assert res["survived"] is True
  assert res["gait"]["diag2_frac"] == pytest.approx(1.0)
  assert res["gait"]["step_freq_hz"] == pytest.approx(2.5, abs=0.2)
  assert res["gait"]["swing_peak_mean_cm"] == pytest.approx(6.0, abs=0.1)
  assert res["smoothness_and_impact"]["peak_foot_impact_n"] == pytest.approx(35.0, abs=0.1)
  assert res["collisions"]["calf_contact_gt1n_steps"] == 5
  assert res["collisions"]["calf_contact_gt30n_steps"] == 0


def test_preflight_on_cpu_without_cuda(tmp_path: Path) -> None:
  ckpt = _pick_staging_checkpoint()
  if ckpt is None:
    pytest.skip("No staged checkpoint available locally")
  proc = subprocess.run(
    [
      sys.executable,
      "scripts/eval_base_health_check.py",
      "--checkpoint",
      str(ckpt),
      "--output-dir",
      str(tmp_path / "health_pre"),
      "--collision-envs",
      "8",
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
  assert info["flat_cases"] == len(FLAT_SWEEP_CASES)
  assert info["cuda_initialized"] is False
