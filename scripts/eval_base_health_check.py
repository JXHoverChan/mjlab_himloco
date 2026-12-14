#!/usr/bin/env python3
"""Read-only 5-dimension base-policy health check without weight mutation or training."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from src.mujoco_warp_runtime import configure_runtime, verify_runtime

configure_runtime()

import numpy as np
import torch
from tensordict import TensorDict

from mjlab.envs import ManagerBasedRlEnv
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.utils.torch import configure_torch_backends

from src.assets.robots.unitree_go2.go2_constants import LEG_SELF_COLLISION
from src.benchmarks.blind_loco.environment import make_environment_cfg, validate_observation
from src.benchmarks.blind_loco.metrics import tracking_errors
from src.benchmarks.blind_loco.policy import load_policy, sha_file, state_sha
from src.benchmarks.blind_loco.protocol import TerrainSpec
from src.benchmarks.him_tracking.protocol import (
  DURATION_SECONDS,
  PATCH_SIZE,
  SETTLE_SECONDS,
  STEP_DT,
  TERRAIN_TYPES,
  Condition,
  terrain_bank,
  test_plan,
)
from src.benchmarks.him_tracking.terrains import make_environment_cfg as make_tracking_env_cfg, spawn_offsets
from src.tasks.velocity.mdp.observations import apply_saved_phase_observation

FOOT_NAMES = ("FR", "FL", "RR", "RL")
FOOT_RADIUS_M = 0.022
SETTLE_STEPS = round(SETTLE_SECONDS / STEP_DT)  # 50 steps = 1.0 s

FLAT_SWEEP_CASES: tuple[tuple[str, tuple[float, float, float]], ...] = (
  ("stand", (0.0, 0.0, 0.0)),
  ("fwd_0.20", (0.20, 0.0, 0.0)),
  ("fwd_0.45", (0.45, 0.0, 0.0)),
  ("fwd_0.80", (0.80, 0.0, 0.0)),
  ("fwd_1.20", (1.20, 0.0, 0.0)),
  ("fwd_1.50", (1.50, 0.0, 0.0)),
  ("fwd_2.00", (2.00, 0.0, 0.0)),
  ("bwd_0.45", (-0.45, 0.0, 0.0)),
  ("bwd_0.80", (-0.80, 0.0, 0.0)),
  ("lat_pos_0.45", (0.0, 0.45, 0.0)),
  ("lat_neg_0.45", (0.0, -0.45, 0.0)),
  ("yaw_pos_0.50", (0.0, 0.0, 0.50)),
  ("yaw_pos_1.00", (0.0, 0.0, 1.00)),
  ("combined_0.80", (0.80, 0.30, 0.60)),
)

DYNAMIC_STEP_STAGES: tuple[tuple[str, float, float, tuple[float, float, float]], ...] = (
  ("settle", 0.0, 1.0, (0.0, 0.0, 0.0)),
  ("slow_0.25", 1.0, 3.5, (0.25, 0.0, 0.0)),
  ("cruise_0.80", 3.5, 6.0, (0.80, 0.0, 0.0)),
  ("sprint_1.50", 6.0, 8.5, (1.50, 0.0, 0.0)),
  ("decel_0.45", 8.5, 11.0, (0.45, 0.0, 0.0)),
  ("reverse_-0.45", 11.0, 13.5, (-0.45, 0.0, 0.0)),
  ("stop_0.00", 13.5, 16.0, (0.0, 0.0, 0.0)),
)

REDLINE_FAILURE_KEYS = (
  "tilt",
  "leg_self_collision",
  "body_ground",
  "hip_ground",
  "thigh_ground",
  "patch_exit",
  "numerical",
)


def _health_sensor_cfgs(decimation: int) -> tuple[ContactSensorCfg, ...]:
  """Build contact sensors for self-collision, torso/hip/thigh red lines, and calf ref."""
  return (
    ContactSensorCfg(
      name="leg_self_contact",
      primary=ContactMatch(mode="geom", pattern=r"^[FR][LR]_.*_collision$", entity="robot"),
      secondary=ContactMatch(mode="subtree", pattern="base_link", entity="robot"),
      secondary_policy="error",
      fields=("found", "force"),
      reduce="maxforce",
      num_slots=1,
      history_length=decimation,
    ),
    ContactSensorCfg(
      name="body_ground_touch",
      primary=ContactMatch(
        mode="geom",
        entity="robot",
        pattern=("base1_collision", "base2_collision", "base3_collision"),
      ),
      secondary=ContactMatch(mode="body", pattern="terrain"),
      secondary_policy="error",
      fields=("found", "force"),
      reduce="maxforce",
      num_slots=1,
      history_length=decimation,
    ),
    ContactSensorCfg(
      name="hip_ground_touch",
      primary=ContactMatch(
        mode="geom",
        entity="robot",
        pattern=tuple(f"{leg}_hip_collision" for leg in FOOT_NAMES),
      ),
      secondary=ContactMatch(mode="body", pattern="terrain"),
      secondary_policy="error",
      fields=("found", "force"),
      reduce="maxforce",
      num_slots=1,
      history_length=decimation,
    ),
    ContactSensorCfg(
      name="thigh_ground_touch",
      primary=ContactMatch(
        mode="geom",
        entity="robot",
        pattern=tuple(f"{leg}_thigh_collision" for leg in FOOT_NAMES),
      ),
      secondary=ContactMatch(mode="body", pattern="terrain"),
      secondary_policy="error",
      fields=("found", "force"),
      reduce="maxforce",
      num_slots=1,
      history_length=decimation,
    ),
    ContactSensorCfg(
      name="calf_ground_touch",
      primary=ContactMatch(
        mode="geom",
        entity="robot",
        pattern=tuple(f"{leg}_calf{part}_collision" for leg in FOOT_NAMES for part in (1, 2)),
      ),
      secondary=ContactMatch(mode="body", pattern="terrain"),
      secondary_policy="error",
      fields=("found", "force"),
      reduce="maxforce",
      num_slots=1,
      history_length=decimation,
    ),
  )


def attach_health_sensors(cfg: Any) -> Any:
  """Enable inter-leg self-collision and attach 5 non-foot contact sensors cleanly."""
  cfg.scene.entities["robot"].collisions = (LEG_SELF_COLLISION,)
  existing = tuple(cfg.scene.sensors or ())
  extra = _health_sensor_cfgs(int(cfg.decimation))
  extra_names = {s.name for s in extra}
  kept = tuple(s for s in existing if s.name not in extra_names)
  cfg.scene.sensors = kept + extra
  return cfg


def build_flat_health_cfg(history_length: int, seed: int, saved_env_path: Path | None) -> tuple[Any, str]:
  """Construct flat-ground evaluation cfg with saved phase mode and health sensors."""
  cfg = make_environment_cfg((TerrainSpec("flat", "flat"),), len(FLAT_SWEEP_CASES), history_length, seed)
  phase_mode = apply_saved_phase_observation(
    cfg, saved_env_path if saved_env_path is not None and saved_env_path.is_file() else None
  )
  attach_health_sensors(cfg)
  return cfg, phase_mode


def build_terrain_health_cfg(
  terrain_kind: str,
  num_envs: int,
  history_length: int,
  seed: int,
  saved_env_path: Path | None,
) -> tuple[Any, str]:
  """Construct L1-L4 complex-terrain evaluation cfg with saved phase mode and health sensors."""
  bank = terrain_bank(terrain_kind)
  cfg = make_tracking_env_cfg(bank, num_envs, history_length, seed)
  phase_mode = apply_saved_phase_observation(
    cfg, saved_env_path if saved_env_path is not None and saved_env_path.is_file() else None
  )
  attach_health_sensors(cfg)
  return cfg, phase_mode


def _sensor_max_force(sensor: Any, num_envs: int) -> torch.Tensor:
  return torch.linalg.vector_norm(sensor.data.force, dim=-1).reshape(num_envs, -1).max(dim=-1).values


def _quat_to_roll_pitch_deg_batch(quat_wxyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  w, x, y, z = quat_wxyz[..., 0], quat_wxyz[..., 1], quat_wxyz[..., 2], quat_wxyz[..., 3]
  sinr = 2.0 * (w * x + y * z)
  cosr = 1.0 - 2.0 * (x * x + y * y)
  roll = np.degrees(np.arctan2(sinr, cosr))
  sinp = np.clip(2.0 * (w * y - z * x), -1.0, 1.0)
  pitch = np.degrees(np.arcsin(sinp))
  return roll, pitch


def _compute_rise_time(
  vx: np.ndarray,
  vy: np.ndarray,
  wz: np.ndarray,
  cmd: tuple[float, float, float],
  onset_step: int,
) -> float | None:
  cvx, cvy, cwz = cmd
  speed_mag = math.hypot(cvx, cvy)
  if speed_mag > 0.05:
    ux, uy = cvx / speed_mag, cvy / speed_mag
    proj = vx[onset_step:] * ux + vy[onset_step:] * uy
    hits = np.flatnonzero(proj >= 0.80 * speed_mag)
    return round(float(hits[0] * STEP_DT), 3) if hits.size else None
  if abs(cwz) > 0.05:
    signed_w = wz[onset_step:] * (1.0 if cwz > 0.0 else -1.0)
    hits = np.flatnonzero(signed_w >= 0.80 * abs(cwz))
    return round(float(hits[0] * STEP_DT), 3) if hits.size else None
  return None


def _summarize_swing_peaks(contact: np.ndarray, clearance_m: np.ndarray) -> tuple[float | None, float | None]:
  """Compute mean peak swing sole clearance (cm) and 95th-percentile swing clearance (cm)."""
  swing = ~contact
  if not swing.any():
    return None, None
  peaks: list[float] = []
  for leg_idx in range(4):
    s = swing[:, leg_idx]
    c = clearance_m[:, leg_idx]
    in_seg = False
    seg_peak = 0.0
    seg_len = 0
    for step_idx in range(len(s)):
      if s[step_idx]:
        if not in_seg:
          in_seg = True
          seg_peak = float(c[step_idx])
          seg_len = 1
        else:
          seg_len += 1
          if c[step_idx] > seg_peak:
            seg_peak = float(c[step_idx])
      elif in_seg:
        if seg_len >= 2:
          peaks.append(seg_peak)
        in_seg = False
    if in_seg and seg_len >= 2:
      peaks.append(seg_peak)
  peak_mean = round(float(np.mean(peaks) * 100.0), 3) if peaks else None
  p95 = round(float(np.percentile(clearance_m[swing], 95) * 100.0), 3)
  return peak_mean, p95


def summarize_flat_case(
  *,
  name: str,
  cmd: tuple[float, float, float],
  valid_end: int,
  fail_reason: str | None,
  first_fail_step: int | None,
  vx: np.ndarray,
  vy: np.ndarray,
  wz: np.ndarray,
  vz: np.ndarray,
  base_z_rel: np.ndarray,
  roll_deg: np.ndarray,
  pitch_deg: np.ndarray,
  foot_contact: np.ndarray,
  foot_force_n: np.ndarray,
  foot_clearance_m: np.ndarray,
  qfrc_actuator: np.ndarray,
  joint_vel: np.ndarray,
  self_f: np.ndarray,
  body_f: np.ndarray,
  hip_f: np.ndarray,
  thigh_f: np.ndarray,
  calf_f: np.ndarray,
  steady_start_step: int = 125,
  onset_step: int = SETTLE_STEPS,
) -> dict[str, Any]:
  """Aggregate responsiveness, gait, impact smoothness, and collisions for one flat case."""
  survived = fail_reason is None
  active_slice = slice(0, valid_end)
  collisions = {
    "leg_self_collision_steps": int((self_f[active_slice] > 0.0).sum()),
    "body_contact_steps": int((body_f[active_slice] > 0.0).sum()),
    "hip_contact_steps": int((hip_f[active_slice] > 1.0).sum()),
    "thigh_contact_steps": int((thigh_f[active_slice] > 1.0).sum()),
    "calf_contact_gt1n_steps": int((calf_f[active_slice] > 1.0).sum()),
    "calf_contact_gt30n_steps": int((calf_f[active_slice] > 30.0).sum()),
  }
  base_info: dict[str, Any] = {
    "case": name,
    "cmd": [round(float(x), 4) for x in cmd],
    "survived": survived,
    "failure_reason": fail_reason or "",
    "first_fail_time_s": round(float((first_fail_step + 1) * STEP_DT), 3) if first_fail_step is not None else None,
    "rise_time_80pct_s": (
      _compute_rise_time(vx[:valid_end], vy[:valid_end], wz[:valid_end], cmd, onset_step)
      if valid_end > onset_step
      else None
    ),
    "collisions": collisions,
  }
  if valid_end <= steady_start_step + 5:
    base_info["steady_valid_steps"] = max(0, valid_end - steady_start_step)
    return base_info

  sl = slice(steady_start_step, valid_end)
  n_steady = valid_end - steady_start_step
  dur_s = n_steady * STEP_DT
  svx, svy, swz = vx[sl], vy[sl], wz[sl]
  cvx, cvy, cwz = cmd

  exy = np.hypot(svx - cvx, svy - cvy)
  eyaw = np.abs(swz - cwz)
  mean_speed = float(np.hypot(svx, svy).mean())

  sc = foot_contact[sl]  # [T, 4] bool
  sf = foot_force_n[sl]  # [T, 4] N
  sclr = foot_clearance_m[sl]

  touch_counts = (sc[1:] & (~sc[:-1])).sum(axis=0)
  freq_per_leg = [round(float(c / dur_s), 3) for c in touch_counts]
  step_freq_hz = float(np.mean(touch_counts) / dur_s)
  speed_mag = math.hypot(cvx, cvy)
  stride_cm = round(float(100.0 * mean_speed / step_freq_hz), 2) if (step_freq_hz > 0.05 and speed_mag > 0.05) else None

  impact_peaks: list[float] = []
  win_steps = max(1, round(0.10 / STEP_DT))
  for leg_idx in range(4):
    rising = np.flatnonzero(sc[1:, leg_idx] & (~sc[:-1, leg_idx])) + 1
    for t_idx in rising:
      impact_peaks.append(float(sf[t_idx : min(n_steady, t_idx + win_steps), leg_idx].max()))

  diag_a = sc[:, 0] & sc[:, 3] & (~sc[:, 1]) & (~sc[:, 2])
  diag_b = sc[:, 1] & sc[:, 2] & (~sc[:, 0]) & (~sc[:, 3])
  bound_f = sc[:, 0] & sc[:, 1] & (~sc[:, 2]) & (~sc[:, 3])
  bound_r = sc[:, 2] & sc[:, 3] & (~sc[:, 0]) & (~sc[:, 1])
  sup = sc.sum(axis=1)

  sq = qfrc_actuator[sl]
  sjv = joint_vel[sl]
  jacc = np.diff(sjv, axis=0) / STEP_DT
  peak_mean_cm, clr_p95_cm = _summarize_swing_peaks(sc, sclr)

  base_info.update({
    "steady_valid_steps": int(n_steady),
    "tracking": {
      "actual_mean": [round(float(svx.mean()), 4), round(float(svy.mean()), 4), round(float(swz.mean()), 4)],
      "err_xy": round(float(exy.mean()), 4),
      "err_yaw": round(float(eyaw.mean()), 4),
    },
    "gait": {
      "step_freq_hz": round(step_freq_hz, 3),
      "step_freq_per_leg_hz": freq_per_leg,
      "stride_cm": stride_cm,
      "swing_peak_mean_cm": peak_mean_cm,
      "clearance_p95_cm": clr_p95_cm,
      "duty_cycle_mean": round(float(sc.mean()), 4),
      "duty_cycle_per_leg": [round(float(sc[:, i].mean()), 4) for i in range(4)],
      "diag2_frac": round(float((diag_a | diag_b).mean()), 4),
      "bound2_frac": round(float((bound_f | bound_r).mean()), 4),
      "flight_frac": round(float((sup == 0).mean()), 4),
      "all4_frac": round(float((sup == 4).mean()), 4),
    },
    "smoothness_and_impact": {
      "peak_foot_impact_n": round(float(np.mean(impact_peaks)), 2) if impact_peaks else None,
      "peak_foot_impact_p95_n": round(float(np.percentile(impact_peaks, 95)), 2) if impact_peaks else None,
      "joint_torque_rms_nm": round(float(np.sqrt(np.mean(sq * sq))), 3),
      "joint_torque_max_nm": round(float(np.abs(sq).max()), 2),
      "joint_acc_rms": round(float(np.sqrt(np.mean(jacc * jacc))), 2) if jacc.size else None,
      "mech_power_w": round(float(np.abs(sq * sjv).sum(axis=-1).mean()), 2),
      "roll_p95_deg": round(float(np.percentile(np.abs(roll_deg[sl]), 95)), 2),
      "pitch_p95_deg": round(float(np.percentile(np.abs(pitch_deg[sl]), 95)), 2),
      "base_z_std_cm": round(float(base_z_rel[sl].std() * 100.0), 3),
      "vz_rms_m_s": round(float(np.sqrt(np.mean(vz[sl] ** 2))), 4),
    },
  })
  return base_info


@torch.inference_mode()
def run_flat_health_suite(
  *,
  actor: Any,
  history_length: int,
  clip_actions: float | None,
  saved_env_path: Path | None,
  device: str,
  seed: int,
) -> tuple[str, dict[str, Any], list[dict[str, Any]]]:
  """Run Part A1 (14-case flat sweep) and Part A2 (16s dynamic step-response rollout)."""
  cfg, phase_mode = build_flat_health_cfg(history_length, seed, saved_env_path)
  env = ManagerBasedRlEnv(cfg=cfg, device=device)
  try:
    robot = env.scene["robot"]
    feet = env.scene["feet"]
    leg_self = env.scene["leg_self_contact"]
    body_touch = env.scene["body_ground_touch"]
    hip_touch = env.scene["hip_ground_touch"]
    thigh_touch = env.scene["thigh_ground_touch"]
    calf_touch = env.scene["calf_ground_touch"]

    foot_site_ids, _ = robot.find_sites(FOOT_NAMES, preserve_order=True)
    contact_names = [name.split("/")[-1] for name in feet.primary_names]
    foot_order = [contact_names.index(f"{leg}_foot_collision") for leg in FOOT_NAMES]

    # ---------- Part A1: 14-case parallel flat speed/direction sweep (1.0s settle + 5.0s cmd) ----------
    n = env.num_envs
    total_steps = 300
    cmd_term = env.command_manager.get_term("twist")
    cmds = torch.tensor([c for _, c in FLAT_SWEEP_CASES], dtype=torch.float32, device=device)
    schedule = torch.zeros(n, total_steps + 1, 3, device=device)
    schedule[:, SETTLE_STEPS:, :] = cmds[:, None, :]
    cmd_term.schedule = schedule
    cmd_term.active.fill_(True)

    terrain = env.scene.terrain
    terrain.terrain_types[:] = 0
    terrain.terrain_levels[:] = 0
    terrain.env_origins[:] = terrain.terrain_origins[0, 0]
    env.benchmark_initial_offsets = torch.zeros(n, 3, device=device)
    env.benchmark_initial_pitch = torch.zeros(n, device=device)

    values, _ = env.reset(seed=seed)
    obs = TensorDict(values, batch_size=[n])
    validate_observation(obs, history_length)
    z0 = (robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]).detach().cpu().numpy()
    if not np.all((z0 > 0.25) & (z0 < 0.45)):
      raise RuntimeError(f"Unexpected flat spawn base height z_rel={z0.tolist()}")
    if tuple(robot.data.qfrc_actuator.shape) != (n, 12) or tuple(robot.data.joint_vel.shape) != (n, 12):
      raise RuntimeError(f"Unexpected joint shape qfrc={robot.data.qfrc_actuator.shape}, vel={robot.data.joint_vel.shape}")

    buf_vx = np.zeros((total_steps, n), dtype=np.float64)
    buf_vy = np.zeros((total_steps, n), dtype=np.float64)
    buf_wz = np.zeros((total_steps, n), dtype=np.float64)
    buf_vz = np.zeros((total_steps, n), dtype=np.float64)
    buf_z = np.zeros((total_steps, n), dtype=np.float64)
    buf_quat = np.zeros((total_steps, n, 4), dtype=np.float64)
    buf_contact = np.zeros((total_steps, n, 4), dtype=bool)
    buf_force = np.zeros((total_steps, n, 4), dtype=np.float64)
    buf_clr = np.zeros((total_steps, n, 4), dtype=np.float64)
    buf_tau = np.zeros((total_steps, n, 12), dtype=np.float64)
    buf_jvel = np.zeros((total_steps, n, 12), dtype=np.float64)
    buf_self = np.zeros((total_steps, n), dtype=np.float64)
    buf_body = np.zeros((total_steps, n), dtype=np.float64)
    buf_hip = np.zeros((total_steps, n), dtype=np.float64)
    buf_thigh = np.zeros((total_steps, n), dtype=np.float64)
    buf_calf = np.zeros((total_steps, n), dtype=np.float64)
    failed = np.zeros(n, dtype=bool)
    fail_reasons: list[str | None] = [None] * n
    fail_steps: list[int | None] = [None] * n

    for step in range(total_steps):
      cmd_t = cmd_term.command.clone()
      if step in (0, SETTLE_STEPS) and not torch.equal(obs["actor"][:, -1, 6:9], cmd_t):
        raise RuntimeError("Command/history alignment mismatch during flat health sweep")
      actions = actor(obs)
      if clip_actions is not None:
        actions = actions.clamp(-clip_actions, clip_actions)
      values, _, _, _, _ = env.step(actions)
      obs = TensorDict(values, batch_size=[n])

      finite = (
        torch.isfinite(env.sim.data.qpos).all(-1)
        & torch.isfinite(env.sim.data.qvel).all(-1)
        & torch.isfinite(obs["actor"]).flatten(1).all(-1)
        & torch.isfinite(robot.data.root_link_lin_vel_b).all(-1)
      )
      tilt = robot.data.projected_gravity_b[:, 2] > -math.cos(math.radians(70.0))
      sf = _sensor_max_force(leg_self, n)
      bf = _sensor_max_force(body_touch, n)
      hf = _sensor_max_force(hip_touch, n)
      tf = _sensor_max_force(thigh_touch, n)
      cf = _sensor_max_force(calf_touch, n)

      fforce = torch.linalg.vector_norm(feet.data.force.reshape(n, 4, 3), dim=-1)[:, foot_order]
      fcontact = ((feet.data.found > 0).reshape(n, 4)[:, foot_order]) & (fforce > 1.0)
      fclr = (robot.data.site_pos_w[:, foot_site_ids, 2] - env.scene.env_origins[:, 2:3] - FOOT_RADIUS_M).clamp_min(0.0)

      buf_vx[step] = robot.data.root_link_lin_vel_b[:, 0].cpu().numpy()
      buf_vy[step] = robot.data.root_link_lin_vel_b[:, 1].cpu().numpy()
      buf_wz[step] = robot.data.root_link_ang_vel_b[:, 2].cpu().numpy()
      buf_vz[step] = robot.data.root_link_lin_vel_w[:, 2].cpu().numpy()
      buf_z[step] = (robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]).cpu().numpy()
      buf_quat[step] = robot.data.root_link_quat_w.cpu().numpy()
      buf_contact[step] = fcontact.cpu().numpy()
      buf_force[step] = fforce.cpu().numpy()
      buf_clr[step] = fclr.cpu().numpy()
      buf_tau[step] = robot.data.qfrc_actuator.cpu().numpy()
      buf_jvel[step] = robot.data.joint_vel.cpu().numpy()
      buf_self[step] = sf.cpu().numpy()
      buf_body[step] = bf.cpu().numpy()
      buf_hip[step] = hf.cpu().numpy()
      buf_thigh[step] = tf.cpu().numpy()
      buf_calf[step] = cf.cpu().numpy()

      checks = {
        "tilt": tilt.cpu().numpy(),
        "leg_self_collision": (sf > 0.0).cpu().numpy(),
        "body_ground": (bf > 0.0).cpu().numpy(),
        "hip_ground": (hf > 1.0).cpu().numpy(),
        "thigh_ground": (tf > 1.0).cpu().numpy(),
        "numerical": (~finite).cpu().numpy(),
      }
      for idx in range(n):
        if failed[idx]:
          continue
        reasons = [k for k, arr in checks.items() if bool(arr[idx])]
        if reasons:
          failed[idx] = True
          fail_reasons[idx] = ",".join(reasons)
          fail_steps[idx] = step

    roll_all, pitch_all = _quat_to_roll_pitch_deg_batch(buf_quat)
    sweep_cases: list[dict[str, Any]] = []
    for idx, (case_name, cmd) in enumerate(FLAT_SWEEP_CASES):
      valid_end = fail_steps[idx] if fail_steps[idx] is not None else total_steps
      sweep_cases.append(
        summarize_flat_case(
          name=case_name,
          cmd=cmd,
          valid_end=valid_end,
          fail_reason=fail_reasons[idx],
          first_fail_step=fail_steps[idx],
          vx=buf_vx[:, idx],
          vy=buf_vy[:, idx],
          wz=buf_wz[:, idx],
          vz=buf_vz[:, idx],
          base_z_rel=buf_z[:, idx],
          roll_deg=roll_all[:, idx],
          pitch_deg=pitch_all[:, idx],
          foot_contact=buf_contact[:, idx],
          foot_force_n=buf_force[:, idx],
          foot_clearance_m=buf_clr[:, idx],
          qfrc_actuator=buf_tau[:, idx],
          joint_vel=buf_jvel[:, idx],
          self_f=buf_self[:, idx],
          body_f=buf_body[:, idx],
          hip_f=buf_hip[:, idx],
          thigh_f=buf_thigh[:, idx],
          calf_f=buf_calf[:, idx],
        )
      )

    # ---------- Part A2: 16s dynamic acceleration/deceleration/stop trajectory ----------
    dyn_steps = round(16.0 / STEP_DT)
    dyn_sched = torch.zeros(n, dyn_steps + 1, 3, device=device)
    for _, t0, t1, cmd in DYNAMIC_STEP_STAGES:
      s0 = round(t0 / STEP_DT)
      s1 = round(t1 / STEP_DT)
      dyn_sched[:, s0:s1, :] = torch.tensor(cmd, dtype=torch.float32, device=device)
    cmd_term.schedule = dyn_sched
    cmd_term.active.fill_(True)
    values, _ = env.reset(seed=seed + 99)
    obs = TensorDict(values, batch_size=[n])

    dyn_vx = np.zeros(dyn_steps, dtype=np.float64)
    dyn_vy = np.zeros(dyn_steps, dtype=np.float64)
    dyn_pitch = np.zeros(dyn_steps, dtype=np.float64)
    dyn_contact = np.zeros((dyn_steps, 4), dtype=bool)
    dyn_fail_step: int | None = None
    dyn_fail_reason: str | None = None

    for step in range(dyn_steps):
      actions = actor(obs)
      if clip_actions is not None:
        actions = actions.clamp(-clip_actions, clip_actions)
      values, _, _, _, _ = env.step(actions)
      obs = TensorDict(values, batch_size=[n])

      finite = bool(
        (
          torch.isfinite(env.sim.data.qpos[0]).all()
          & torch.isfinite(env.sim.data.qvel[0]).all()
          & torch.isfinite(obs["actor"][0]).all()
        ).item()
      )
      sf = float(_sensor_max_force(leg_self, n)[0].item())
      bf = float(_sensor_max_force(body_touch, n)[0].item())
      hf = float(_sensor_max_force(hip_touch, n)[0].item())
      tf = float(_sensor_max_force(thigh_touch, n)[0].item())
      tilt0 = bool((robot.data.projected_gravity_b[0, 2] > -math.cos(math.radians(70.0))).item())

      dyn_vx[step] = float(robot.data.root_link_lin_vel_b[0, 0].item())
      dyn_vy[step] = float(robot.data.root_link_lin_vel_b[0, 1].item())
      _, p0 = _quat_to_roll_pitch_deg_batch(robot.data.root_link_quat_w[0:1].cpu().numpy())
      dyn_pitch[step] = float(abs(p0[0]))
      ff0 = torch.linalg.vector_norm(feet.data.force.reshape(n, 4, 3), dim=-1)[0, foot_order]
      fc0 = ((feet.data.found > 0).reshape(n, 4)[0, foot_order]) & (ff0 > 1.0)
      dyn_contact[step] = fc0.cpu().numpy()

      if dyn_fail_step is None:
        reasons = [
          rname
          for rname, hit in (
            ("tilt", tilt0),
            ("leg_self_collision", sf > 0.0),
            ("body_ground", bf > 0.0),
            ("hip_ground", hf > 1.0),
            ("thigh_ground", tf > 1.0),
            ("numerical", not finite),
          )
          if hit
        ]
        if reasons:
          dyn_fail_step = step
          dyn_fail_reason = ",".join(reasons)
          break

    dyn_valid_end = dyn_fail_step if dyn_fail_step is not None else dyn_steps
    stage_summaries: list[dict[str, Any]] = []
    for sname, t0, t1, cmd in DYNAMIC_STEP_STAGES:
      s0 = round(t0 / STEP_DT)
      s1 = round(t1 / STEP_DT)
      cvx = cmd[0]
      if dyn_valid_end <= s0:
        stage_summaries.append({"stage": sname, "t_s": [t0, t1], "cmd_vx": cvx, "survived": False, "first_0_5s_err_xy": None})
        continue
      end_i = min(s1, dyn_valid_end)
      stage_ok = (dyn_fail_step is None) or (dyn_fail_step >= s1)
      head_end = min(end_i, s0 + round(0.5 / STEP_DT))
      first_err = float(np.hypot(dyn_vx[s0:head_end] - cvx, dyn_vy[s0:head_end]).mean())
      tail_start = max(s0, s1 - round(1.0 / STEP_DT))
      if end_i > tail_start:
        st_vx = round(float(dyn_vx[tail_start:end_i].mean()), 4)
        st_err = round(float(np.hypot(dyn_vx[tail_start:end_i] - cvx, dyn_vy[tail_start:end_i]).mean()), 4)
      else:
        st_vx, st_err = None, None
      if cvx > 0.0:
        overshoot = max(0.0, float(dyn_vx[s0:end_i].max()) - cvx)
      elif cvx < 0.0:
        overshoot = max(0.0, float((-dyn_vx[s0:end_i]).max()) - abs(cvx))
      else:
        overshoot = float(np.hypot(dyn_vx[s0:end_i], dyn_vy[s0:end_i]).max())
      item: dict[str, Any] = {
        "stage": sname,
        "t_s": [t0, t1],
        "cmd_vx": cvx,
        "survived": stage_ok,
        "first_0_5s_err_xy": round(first_err, 4),
        "steady_last_1_0s_vx": st_vx,
        "steady_last_1_0s_err_xy": st_err,
        "max_overshoot_m_s": round(overshoot, 4),
        "max_pitch_deg": round(float(dyn_pitch[s0:end_i].max()), 2),
      }
      if sname == "stop_0.00":
        stop_sl = slice(min(end_i, round(14.5 / STEP_DT)), end_i)
        if stop_sl.stop > stop_sl.start:
          item["stop_all4_contact_frac"] = round(float(dyn_contact[stop_sl].all(axis=1).mean()), 4)
          item["stop_residual_speed_m_s"] = round(
            float(np.hypot(dyn_vx[stop_sl], dyn_vy[stop_sl]).mean()), 4
          )
      stage_summaries.append(item)

    dyn_report = {
      "survived": dyn_fail_step is None,
      "failure_reason": dyn_fail_reason or "",
      "first_fail_time_s": round(float((dyn_fail_step + 1) * STEP_DT), 3) if dyn_fail_step is not None else None,
      "stages": stage_summaries,
    }
    return phase_mode, dyn_report, sweep_cases
  finally:
    env.close()


@torch.inference_mode()
def run_terrain_collision_audit(
  *,
  actor: Any,
  history_length: int,
  clip_actions: float | None,
  saved_env_path: Path | None,
  collision_envs: int,
  device: str,
  seed: int,
) -> dict[str, Any]:
  """Run 4 terrain families x L1-L4 combined-cmd trials checking red-line collisions + calf ref."""
  planned = round(DURATION_SECONDS / STEP_DT)
  total_steps = SETTLE_STEPS + planned
  half_extent = PATCH_SIZE / 2.0 - 0.5

  per_terrain: dict[str, Any] = {}
  overall_trials = 0
  overall_survived = 0
  overall_redline = {k: 0 for k in REDLINE_FAILURE_KEYS}
  overall_calf_gt1_steps = 0
  overall_calf_gt30_steps = 0
  overall_calf_active_steps = 0
  overall_calf_trials_gt1 = 0
  overall_calf_trials_gt30 = 0

  for kind in TERRAIN_TYPES:
    scale = 2 if kind in ("slopes", "rough_slopes") else 1
    condition = Condition(kind, "combined", scale)
    commands, xy_offsets, levels, types = test_plan(condition, collision_envs, repeat=0, seed=seed)
    bank = terrain_bank(kind)
    offsets = spawn_offsets(bank, types, xy_offsets)
    cfg, _ = build_terrain_health_cfg(kind, collision_envs, history_length, seed, saved_env_path)
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    try:
      robot = env.scene["robot"]
      leg_self = env.scene["leg_self_contact"]
      body_touch = env.scene["body_ground_touch"]
      hip_touch = env.scene["hip_ground_touch"]
      thigh_touch = env.scene["thigh_ground_touch"]
      calf_touch = env.scene["calf_ground_touch"]

      cmd_term = env.command_manager.get_term("twist")
      schedule = torch.zeros(collision_envs, total_steps + 1, 3, device=device)
      schedule[:, SETTLE_STEPS:, :] = torch.as_tensor(commands, device=device)[:, None, :]
      cmd_term.schedule = schedule
      cmd_term.active.fill_(True)

      terrain = env.scene.terrain
      terrain.terrain_types[:] = torch.as_tensor(types, device=device)
      terrain.terrain_levels[:] = 0
      terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
      env.benchmark_initial_offsets = torch.as_tensor(offsets, device=device)
      env.benchmark_initial_pitch = torch.zeros(collision_envs, device=device)

      values, _ = env.reset(seed=seed)
      obs = TensorDict(values, batch_size=[collision_envs])
      validate_observation(obs, history_length)

      active = torch.ones(collision_envs, dtype=torch.bool, device=device)
      cmd_term.active.copy_(active)
      failed_ever = torch.zeros(collision_envs, dtype=torch.bool, device=device)
      flags = {k: torch.zeros(collision_envs, dtype=torch.bool, device=device) for k in REDLINE_FAILURE_KEYS}
      calf_steps_gt1 = torch.zeros(collision_envs, dtype=torch.long, device=device)
      calf_steps_gt30 = torch.zeros(collision_envs, dtype=torch.long, device=device)
      calf_active_steps = torch.zeros(collision_envs, dtype=torch.long, device=device)
      calf_peak_n = torch.zeros(collision_envs, dtype=torch.float32, device=device)

      for step in range(total_steps):
        valid = active.clone()
        cmd_t = cmd_term.command.clone()
        if step in (0, SETTLE_STEPS) and not torch.equal(obs["actor"][valid, -1, 6:9], cmd_t[valid]):
          raise RuntimeError(f"Command/history alignment mismatch on {kind} at step {step}")
        actions = actor(obs)
        if clip_actions is not None:
          actions = actions.clamp(-clip_actions, clip_actions)
        values, _, _, _, _ = env.step(torch.where(valid[:, None], actions, 0.0))
        obs = TensorDict(values, batch_size=[collision_envs])

        finite = (
          torch.isfinite(env.sim.data.qpos).all(-1)
          & torch.isfinite(env.sim.data.qvel).all(-1)
          & torch.isfinite(obs["actor"]).flatten(1).all(-1)
          & torch.isfinite(robot.data.root_link_lin_vel_b).all(-1)
        )
        sf = _sensor_max_force(leg_self, collision_envs)
        bf = _sensor_max_force(body_touch, collision_envs)
        hf = _sensor_max_force(hip_touch, collision_envs)
        tf = _sensor_max_force(thigh_touch, collision_envs)
        cf = _sensor_max_force(calf_touch, collision_envs)

        events = {
          "tilt": robot.data.projected_gravity_b[:, 2] > -math.cos(math.radians(70.0)),
          "leg_self_collision": sf > 0.0,
          "body_ground": bf > 0.0,
          "hip_ground": hf > 1.0,
          "thigh_ground": tf > 1.0,
          "patch_exit": ((robot.data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]).abs() > half_extent).any(-1),
          "numerical": ~finite,
        }
        fail = valid & torch.stack(tuple(events.values())).any(0)
        for key, mask in events.items():
          flags[key] |= fail & mask

        # Record non-redline calf touch ONLY on valid surviving measurement steps.
        if step >= SETTLE_STEPS:
          obs_mask = valid & (~fail) & finite
          calf_active_steps += obs_mask.long()
          calf_steps_gt1 += (obs_mask & (cf > 1.0)).long()
          calf_steps_gt30 += (obs_mask & (cf > 30.0)).long()
          calf_peak_n = torch.where(obs_mask, torch.maximum(calf_peak_n, cf), calf_peak_n)

        finished = fail | (valid & (step == total_steps - 1))
        failed_ever |= fail
        active &= ~finished
        cmd_term.active.copy_(active)
        reset_ids = (finished | (~finite & ~active)).nonzero().flatten()
        if reset_ids.numel():
          values, _ = env.reset(env_ids=reset_ids)
          obs = TensorDict(values, batch_size=[collision_envs])
        if not active.any():
          break
      if active.any():
        raise RuntimeError(f"Unfinished trials in terrain collision audit for {kind}")

      surv_arr = (~failed_ever).cpu().numpy()
      lvl_arr = np.asarray(levels, dtype=np.int64)
      redline_counts = {k: int(v.sum().item()) for k, v in flags.items()}
      per_level = {}
      for lvl in (1, 2, 3, 4):
        m = lvl_arr == lvl
        per_level[f"L{lvl}"] = {
          "trials": int(m.sum()),
          "survived": int(surv_arr[m].sum()),
          "survival_rate": round(float(surv_arr[m].mean()), 4),
          **{f"{k}_fails": int(flags[k].cpu().numpy()[m].sum()) for k in REDLINE_FAILURE_KEYS},
        }

      gt1_arr = calf_steps_gt1.cpu().numpy()
      gt30_arr = calf_steps_gt30.cpu().numpy()
      act_arr = calf_active_steps.cpu().numpy()
      peak_arr = calf_peak_n.cpu().numpy()
      tot_act = max(1, int(act_arr.sum()))

      per_terrain[kind] = {
        "condition": condition.name,
        "trials": int(collision_envs),
        "survived": int(surv_arr.sum()),
        "survival_rate": round(float(surv_arr.mean()), 4),
        "redline_failures": {
          k: {"count": redline_counts[k], "rate": round(redline_counts[k] / collision_envs, 4)}
          for k in REDLINE_FAILURE_KEYS
        },
        "per_level": per_level,
        "calf_reference_non_redline": {
          "note": "Informational only on rough terrain; NOT a failure criterion.",
          "active_measurement_steps": int(act_arr.sum()),
          "step_rate_gt1n": round(float(gt1_arr.sum() / tot_act), 4),
          "step_rate_gt30n": round(float(gt30_arr.sum() / tot_act), 4),
          "trial_any_gt1n_rate": round(float((gt1_arr > 0).mean()), 4),
          "trial_any_gt30n_rate": round(float((gt30_arr > 0).mean()), 4),
          "trial_peak_force_p95_n": round(float(np.percentile(peak_arr, 95)), 2),
        },
      }
      overall_trials += int(collision_envs)
      overall_survived += int(surv_arr.sum())
      for k in REDLINE_FAILURE_KEYS:
        overall_redline[k] += redline_counts[k]
      overall_calf_gt1_steps += int(gt1_arr.sum())
      overall_calf_gt30_steps += int(gt30_arr.sum())
      overall_calf_active_steps += int(act_arr.sum())
      overall_calf_trials_gt1 += int((gt1_arr > 0).sum())
      overall_calf_trials_gt30 += int((gt30_arr > 0).sum())
    finally:
      env.close()

  tot_calf_act = max(1, overall_calf_active_steps)
  return {
    "trials": overall_trials,
    "survived": overall_survived,
    "survival_rate": round(overall_survived / max(1, overall_trials), 4),
    "redline_failures": {
      k: {"count": overall_redline[k], "rate": round(overall_redline[k] / max(1, overall_trials), 4)}
      for k in REDLINE_FAILURE_KEYS
    },
    "calf_reference_non_redline_overall": {
      "note": "Informational only on rough terrain; NOT a failure criterion.",
      "active_measurement_steps": overall_calf_active_steps,
      "step_rate_gt1n": round(overall_calf_gt1_steps / tot_calf_act, 4),
      "step_rate_gt30n": round(overall_calf_gt30_steps / tot_calf_act, 4),
      "trial_any_gt1n_rate": round(overall_calf_trials_gt1 / max(1, overall_trials), 4),
      "trial_any_gt30n_rate": round(overall_calf_trials_gt30 / max(1, overall_trials), 4),
    },
    "terrains": per_terrain,
  }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint", type=Path, required=True, help="Checkpoint model_*.pt path.")
  parser.add_argument("--label", default="", help="Human-readable run label.")
  parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for health_check.json.")
  parser.add_argument("--device", default="cuda:0", help="Torch device for evaluation (default: cuda:0).")
  parser.add_argument("--collision-envs", type=int, default=256, help="Trials per terrain family (multiple of 8).")
  parser.add_argument("--seed", type=int, default=20261010, help="Evaluation seed.")
  parser.add_argument("--preflight", action="store_true", help="Run CPU-only config and contract validation.")
  return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
  args = parse_args(argv)
  checkpoint = args.checkpoint.resolve()
  if not checkpoint.is_file():
    raise FileNotFoundError(f"Missing checkpoint: {checkpoint}")
  if args.collision_envs < 8 or args.collision_envs % 8:
    raise ValueError(f"--collision-envs must be a multiple of 8 >= 8, got {args.collision_envs}")

  saved_env_path = checkpoint.parent / "params" / "env.yaml"
  output_dir = args.output_dir.resolve()

  if args.preflight:
    flat_cfg, phase_mode = build_flat_health_cfg(24, args.seed, saved_env_path)
    terr_cfg, terr_phase = build_terrain_health_cfg("stairs", args.collision_envs, 24, args.seed, saved_env_path)
    if phase_mode != terr_phase:
      raise RuntimeError(f"Phase mode mismatch between flat ({phase_mode}) and terrain ({terr_phase})")
    expected_sensors = {
      "feet",
      "leg_self_contact",
      "body_ground_touch",
      "hip_ground_touch",
      "thigh_ground_touch",
      "calf_ground_touch",
    }
    flat_names = {s.name for s in (flat_cfg.scene.sensors or ())}
    terr_names = {s.name for s in (terr_cfg.scene.sensors or ())}
    if not expected_sensors <= flat_names or not expected_sensors <= terr_names:
      raise RuntimeError("Missing expected health contact sensors")
    if flat_cfg.scene.entities["robot"].collisions != (LEG_SELF_COLLISION,):
      raise RuntimeError("LEG_SELF_COLLISION not attached to flat cfg")
    if torch.cuda.is_initialized():
      raise RuntimeError("CPU preflight initialized CUDA")
    print(
      json.dumps(
        {
          "status": "passed",
          "checkpoint": str(checkpoint),
          "phase_mode": phase_mode,
          "flat_cases": len(FLAT_SWEEP_CASES),
          "dynamic_stages": len(DYNAMIC_STEP_STAGES),
          "collision_envs": args.collision_envs,
          "sensors": sorted(expected_sensors),
          "cuda_initialized": torch.cuda.is_initialized(),
        },
        indent=2,
      )
    )
    return 0

  runtime = {**verify_runtime(), "role": "base_health_check"}
  configure_torch_backends()
  actor, history_length, checkpoint_info = load_policy(checkpoint, args.device)
  original_sha = state_sha(actor)

  output_dir.mkdir(parents=True, exist_ok=True)
  phase_mode, dyn_report, sweep_cases = run_flat_health_suite(
    actor=actor,
    history_length=history_length,
    clip_actions=checkpoint_info["clip_actions"],
    saved_env_path=saved_env_path,
    device=args.device,
    seed=args.seed,
  )
  terrain_audit = run_terrain_collision_audit(
    actor=actor,
    history_length=history_length,
    clip_actions=checkpoint_info["clip_actions"],
    saved_env_path=saved_env_path,
    collision_envs=args.collision_envs,
    device=args.device,
    seed=args.seed,
  )
  policy_unchanged = (state_sha(actor) == original_sha) and (sha_file(checkpoint) == checkpoint_info["sha256"])
  if not policy_unchanged:
    raise RuntimeError("Policy or checkpoint mutated during health check")

  payload = {
    "schema": "base-health-check-v1",
    "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
    "label": args.label or checkpoint.parent.name,
    "checkpoint": checkpoint_info,
    "checkpoint_sha256": checkpoint_info["sha256"],
    "phase_mode": phase_mode,
    "device": args.device,
    "seed": args.seed,
    "runtime": runtime,
    "policy_unchanged": policy_unchanged,
    "flat_speed_sweep": sweep_cases,
    "dynamic_step_response": dyn_report,
    "terrain_collision_audit": terrain_audit,
  }
  out_json = output_dir / "health_check.json"
  out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
  print(
    f"[HEALTH-CHECK] label={payload['label']} phase={phase_mode} "
    f"flat_survived={sum(1 for c in sweep_cases if c['survived'])}/{len(sweep_cases)} "
    f"dyn_survived={dyn_report['survived']} "
    f"terrain_survived={terrain_audit['survived']}/{terrain_audit['trials']} -> {out_json}",
    flush=True,
  )
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
