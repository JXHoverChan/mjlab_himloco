#!/usr/bin/env python3
"""Read-only GB 50352-2019 staircase evaluation and pure-yaw spin demo."""
from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from src.mujoco_warp_runtime import configure_runtime, verify_runtime

configure_runtime()

import imageio.v2 as imageio
import mujoco
import numpy as np
from tensordict import TensorDict
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.terrains import BoxInvertedPyramidStairsTerrainCfg, BoxPyramidStairsTerrainCfg
from mjlab.terrains.terrain_generator import SubTerrainCfg
from mjlab.utils.torch import configure_torch_backends
from mjlab.viewer.viewer_config import ViewerConfig

from scripts.eval_base_health_check import (
  REDLINE_FAILURE_KEYS,
  _quat_to_roll_pitch_deg_batch,
  _sensor_max_force,
  attach_health_sensors,
)
from scripts.record_him_terrain_videos import (
  CommandPhase,
  TITLE_CARD_SECONDS,
  _load_font,
  composite_hud,
  render_title_card,
)
from src.assets.robots.unitree_go2.go2_constants import LEG_SELF_COLLISION
from src.benchmarks.blind_loco.environment import make_environment_cfg, validate_observation
from src.benchmarks.blind_loco.metrics import tracking_errors
from src.benchmarks.blind_loco.policy import load_policy, sha_file, state_sha
from src.benchmarks.him_tracking.protocol import DURATION_SECONDS, SETTLE_SECONDS, STEP_DT
from src.tasks.velocity.mdp.observations import apply_saved_phase_observation

FOOT_NAMES = ("FR", "FL", "RR", "RL")
SETTLE_STEPS = round(SETTLE_SECONDS / STEP_DT)
MEASURE_STEPS = round(DURATION_SECONDS / STEP_DT)
PURE_YAW_RATES = (0.8, -0.8, 1.2, -1.2)
BASE_SPAWN_XY = (4.0, 0.0)


@dataclass(frozen=True)
class GbStairSpec:
  """Chinese National Standard (GB 50352-2019) staircase specification."""

  key: str
  title: str
  step_height_m: float
  step_width_m: float
  patch_size_m: float = 40.0
  platform_width_m: float = 3.0


GB_STAIR_SPECS: tuple[GbStairSpec, ...] = (
  GbStairSpec(
    key="gb_15x30",
    title="GB 150x300mm Public Stairs (26.6 deg, 2h+b=600mm)",
    step_height_m=0.150,
    step_width_m=0.300,
  ),
  GbStairSpec(
    key="gb_16x30",
    title="GB 160x300mm Public Max Stairs (28.1 deg, 2h+b=620mm)",
    step_height_m=0.160,
    step_width_m=0.300,
  ),
  GbStairSpec(
    key="gb_17.5x26",
    title="GB 175x260mm Residential Steep Stairs (33.9 deg, 2h+b=610mm)",
    step_height_m=0.175,
    step_width_m=0.260,
  ),
)
GB_STAIR_BY_KEY = {s.key: s for s in GB_STAIR_SPECS}


@dataclass(kw_only=True)
class GbStairsTerrainCfg(SubTerrainCfg):
  """Deterministic staircase tile for GB 50352-2019 evaluation."""

  spec: GbStairSpec
  sign: int = -1  # -1 = ascending outward (BoxInverted), +1 = descending outward (BoxPyramid)

  def function(self, difficulty, spec, rng):
    del difficulty
    cls = BoxPyramidStairsTerrainCfg if self.sign > 0 else BoxInvertedPyramidStairsTerrainCfg
    h = float(self.spec.step_height_m)
    return cls(
      size=self.size,
      platform_width=self.spec.platform_width_m,
      step_height_range=(h, h),
      step_width=self.spec.step_width_m,
    ).function(0.0, spec, rng)


@dataclass(frozen=True)
class GbClipSegment:
  """One rollout segment inside a GB stairs demo video."""

  seg_id: str
  description: str
  sign: int
  duration_s: float
  phases: tuple[CommandPhase, ...]
  xy_jitter: tuple[float, float] = (0.0, 0.0)


@dataclass(frozen=True)
class GbClipSpec:
  """Definition of one GB staircase demo MP4."""

  spec: GbStairSpec
  filename: str
  title: str
  segments: tuple[GbClipSegment, ...]


def build_gb_clip_specs() -> tuple[GbClipSpec, ...]:
  """Build the 4 uncut GB staircase demo clips (3 pure-yaw spins + 1 up/down climb)."""
  spin_phases = (
    CommandPhase(0.0, 1.5, (0.00, 0.00, 0.00), "settle"),
    CommandPhase(1.5, 7.5, (0.00, 0.00, 0.85), "spin_left_+0.85"),
    CommandPhase(7.5, 13.5, (0.00, 0.00, -0.85), "spin_right_-0.85"),
    CommandPhase(13.5, 15.0, (0.00, 0.00, 0.00), "hold"),
  )
  clips: list[GbClipSpec] = []
  for idx, spec in enumerate(GB_STAIR_SPECS, start=1):
    clips.append(
      GbClipSpec(
        spec=spec,
        filename=f"0{idx}_{spec.key}_pure_yaw_spin.mp4",
        title=f"{spec.title} | Pure-Yaw In-Place Spin (vx=0, vy=0)",
        segments=(
          GbClipSegment(
            seg_id=f"{spec.key}_pure_yaw",
            description=f"{spec.title}: Stand -> +0.85 rad/s -> -0.85 rad/s -> Hold",
            sign=-1,
            duration_s=15.0,
            phases=spin_phases,
            xy_jitter=(0.0, 0.0),
          ),
        ),
      )
    )
  spec_16 = GB_STAIR_BY_KEY["gb_16x30"]
  clips.append(
    GbClipSpec(
      spec=spec_16,
      filename="04_gb_16x30_up_and_down.mp4",
      title=f"{spec_16.title} | Continuous Upstairs & Downstairs (0.65 m/s)",
      segments=(
        GbClipSegment(
          seg_id="gb_16x30_upstairs",
          description="GB 16x30cm Upstairs (0.65 m/s)",
          sign=-1,
          duration_s=8.0,
          phases=(
            CommandPhase(0.0, 1.0, (0.00, 0.00, 0.00), "settle"),
            CommandPhase(1.0, 8.0, (0.65, 0.00, 0.00), "upstairs_0.65"),
          ),
          xy_jitter=(0.0, 0.0),
        ),
        GbClipSegment(
          seg_id="gb_16x30_downstairs",
          description="GB 16x30cm Downstairs (0.65 m/s)",
          sign=1,
          duration_s=8.0,
          phases=(
            CommandPhase(0.0, 1.0, (0.00, 0.00, 0.00), "settle"),
            CommandPhase(1.0, 8.0, (0.65, 0.00, 0.00), "downstairs_0.65"),
          ),
          xy_jitter=(0.0, 0.0),
        ),
      ),
    )
  )
  return tuple(clips)


@lru_cache(maxsize=16)
def _compile_gb_probe(spec: GbStairSpec, sign: int):
  mj_spec = mujoco.MjSpec()
  mj_spec.worldbody.add_body(name="terrain")
  cfg = GbStairsTerrainCfg(spec=spec, sign=int(sign), size=(spec.patch_size_m, spec.patch_size_m))
  output = cfg.function(0.0, mj_spec, np.random.default_rng(0))
  model = mj_spec.compile()
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)
  return model, data, np.asarray(output.origin, dtype=np.float64)


def compute_gb_spawn_offsets(
  spec: GbStairSpec,
  signs: np.ndarray,
  xy_jitter: np.ndarray,
  *,
  base_spawn_xy: tuple[float, float] = BASE_SPAWN_XY,
) -> tuple[np.ndarray, np.ndarray]:
  """Place robots on sloped steps (+4, 0) + jitter via downward rays from z_origin + 30 m."""
  n = len(signs)
  if xy_jitter.shape != (n, 2):
    raise ValueError(f"Expected xy_jitter shape ({n}, 2), got {xy_jitter.shape}")
  offsets = np.zeros((n, 3), dtype=np.float32)
  offsets[:, 0] = float(base_spawn_xy[0]) + xy_jitter[:, 0]
  offsets[:, 1] = float(base_spawn_xy[1]) + xy_jitter[:, 1]
  spans = np.zeros(n, dtype=np.float32)

  downward = np.array([0.0, 0.0, -1.0], dtype=np.float64)
  probe_id = np.array([-1], dtype=np.int32)
  footprint = [(x, y) for x in (-0.35, 0.0, 0.35) for y in (-0.20, 0.0, 0.20)]

  for sign in np.unique(signs):
    model, data, origin = _compile_gb_probe(spec, int(sign))
    ray_z = float(origin[2]) + 30.0
    for idx in np.flatnonzero(signs == sign):
      hits = []
      for dx, dy in footprint:
        pt = np.array(
          [origin[0] + float(offsets[idx, 0]) + dx, origin[1] + float(offsets[idx, 1]) + dy, ray_z],
          dtype=np.float64,
        )
        dist = mujoco.mj_ray(model, data, pt, downward, None, 1, -1, probe_id)
        if dist < 0.0:
          raise ValueError(
            f"GB stair spawn ray missed terrain ({spec.key}, sign={sign}, idx={idx}, dx={dx}, dy={dy})"
          )
        hits.append(ray_z - dist)
      offsets[idx, 2] = float(max(hits) - origin[2])
      spans[idx] = float(max(hits) - min(hits))
  return offsets, spans


def build_gb_env_cfg(
  spec: GbStairSpec,
  num_envs: int,
  history_length: int,
  seed: int,
  saved_env_path: Path | None,
  *,
  width: int = 640,
  height: int = 360,
  distance: float = 2.25,
  elevation: float = -22.0,
  azimuth: float = 125.0,
) -> tuple[Any, str]:
  """Construct read-only GB staircase eval config with saved phase and LEG_SELF_COLLISION."""
  cfg = make_environment_cfg((), num_envs, history_length, seed)
  patch = (spec.patch_size_m, spec.patch_size_m)
  cfg.scene.terrain.terrain_generator.size = patch
  cfg.scene.terrain.terrain_generator.sub_terrains = {
    "inv_stairs": GbStairsTerrainCfg(spec=spec, sign=-1, size=patch),
    "pyr_stairs": GbStairsTerrainCfg(spec=spec, sign=1, size=patch),
  }
  phase_mode = apply_saved_phase_observation(
    cfg, saved_env_path if saved_env_path is not None and saved_env_path.is_file() else None
  )
  attach_health_sensors(cfg)
  cfg.viewer = ViewerConfig(
    origin_type=ViewerConfig.OriginType.ASSET_BODY,
    entity_name="robot",
    body_name="base_link",
    width=int(width),
    height=int(height),
    distance=float(distance),
    elevation=float(elevation),
    azimuth=float(azimuth),
    enable_shadows=True,
    enable_reflections=False,
  )
  return cfg, phase_mode


def _summarize_subset(
  mask: np.ndarray,
  surv_arr: np.ndarray,
  flags: dict[str, torch.Tensor],
) -> dict[str, Any]:
  n = int(mask.sum())
  if n == 0:
    return {"trials": 0, "survived": 0, "survival_rate": 0.0, "redlines": {}}
  s = int(surv_arr[mask].sum())
  return {
    "trials": n,
    "survived": s,
    "survival_rate": round(s / n, 4),
    "redlines": {
      k: int(flags[k].cpu().numpy()[mask].sum())
      for k in REDLINE_FAILURE_KEYS
      if int(flags[k].cpu().numpy()[mask].sum()) > 0
    },
  }


@torch.inference_mode()
def run_gb_batch_eval(
  *,
  actor: Any,
  history_length: int,
  clip_actions: float | None,
  saved_env_path: Path | None,
  batch_envs: int,
  device: str,
  seed: int,
) -> tuple[str, dict[str, Any]]:
  """Evaluate pure_yaw_spin and straight_climb across all 3 GB staircase sizes."""
  total_steps = SETTLE_STEPS + MEASURE_STEPS
  half_b = batch_envs // 2
  signs = np.array([-1] * half_b + [1] * (batch_envs - half_b), dtype=np.int64)
  terrain_types = np.where(signs < 0, 0, 1).astype(np.int64)

  rng = np.random.default_rng(seed)
  xy_jitter = rng.uniform(-0.30, 0.30, size=(batch_envs, 2)).astype(np.float32)

  results: dict[str, Any] = {}
  detected_phase = "fixed_default"

  for spec in GB_STAIR_SPECS:
    offsets, spans = compute_gb_spawn_offsets(spec, signs, xy_jitter)
    min_span = float(spans.min())
    if min_span < 0.9 * spec.step_height_m:
      raise RuntimeError(
        f"Spawn not on staircase slope for {spec.key}: min footprint span {min_span:.4f} < {0.9 * spec.step_height_m:.4f}"
      )

    cfg, phase_mode = build_gb_env_cfg(spec, batch_envs, history_length, seed, saved_env_path)
    detected_phase = phase_mode
    half_extent = float(spec.patch_size_m) * 0.5 - 1.0

    spec_report: dict[str, Any] = {
      "step_height_m": spec.step_height_m,
      "step_width_m": spec.step_width_m,
      "slope_deg": round(math.degrees(math.atan2(spec.step_height_m, spec.step_width_m)), 2),
      "formula_2h_plus_b_mm": round((2.0 * spec.step_height_m + spec.step_width_m) * 1000.0, 1),
      "spawn_footprint_span_min_m": round(min_span, 4),
    }

    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    try:
      robot = env.scene["robot"]
      leg_self = env.scene["leg_self_contact"]
      body_touch = env.scene["body_ground_touch"]
      hip_touch = env.scene["hip_ground_touch"]
      thigh_touch = env.scene["thigh_ground_touch"]
      calf_touch = env.scene["calf_ground_touch"]
      cmd_term = env.command_manager.get_term("twist")
      terrain = env.scene.terrain

      for mode_name in ("pure_yaw_spin", "straight_climb"):
        cmds = np.zeros((batch_envs, 3), dtype=np.float32)
        if mode_name == "pure_yaw_spin":
          for i in range(batch_envs):
            cmds[i, 2] = PURE_YAW_RATES[i % len(PURE_YAW_RATES)]
        else:
          cmds[:, 0] = 0.65

        schedule = torch.zeros(batch_envs, total_steps + 1, 3, device=device)
        schedule[:, SETTLE_STEPS:, :] = torch.as_tensor(cmds, device=device)[:, None, :]
        cmd_term.schedule = schedule
        cmd_term.active.fill_(True)

        terrain.terrain_types[:] = torch.as_tensor(terrain_types, device=device)
        terrain.terrain_levels[:] = 0
        terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
        env.benchmark_initial_offsets = torch.as_tensor(offsets, device=device)
        env.benchmark_initial_pitch = torch.zeros(batch_envs, device=device)

        values, _ = env.reset(seed=seed)
        obs = TensorDict(values, batch_size=[batch_envs])
        validate_observation(obs, history_length)
        if hasattr(actor, "reset"):
          actor.reset()

        active = torch.ones(batch_envs, dtype=torch.bool, device=device)
        cmd_term.active.copy_(active)
        failed_ever = torch.zeros(batch_envs, dtype=torch.bool, device=device)
        flags = {k: torch.zeros(batch_envs, dtype=torch.bool, device=device) for k in REDLINE_FAILURE_KEYS}

        meas_steps = torch.zeros(batch_envs, dtype=torch.long, device=device)
        sum_err_xy = torch.zeros(batch_envs, dtype=torch.float64, device=device)
        sum_err_yaw = torch.zeros(batch_envs, dtype=torch.float64, device=device)
        sum_abs_yaw = torch.zeros(batch_envs, dtype=torch.float64, device=device)
        calf_steps_gt1 = torch.zeros(batch_envs, dtype=torch.long, device=device)
        calf_steps_gt30 = torch.zeros(batch_envs, dtype=torch.long, device=device)

        anchor_recorded = False
        anchor_xyz = torch.zeros((batch_envs, 3), dtype=torch.float32, device=device)
        max_xy_drift = torch.zeros(batch_envs, dtype=torch.float32, device=device)
        final_xyz = torch.zeros((batch_envs, 3), dtype=torch.float32, device=device)

        for step in range(total_steps):
          valid = active.clone()
          cmd_t = cmd_term.command.clone()
          if step in (0, SETTLE_STEPS) and not torch.equal(obs["actor"][valid, -1, 6:9], cmd_t[valid]):
            raise RuntimeError(f"Command/history mismatch on {spec.key}/{mode_name} step={step}")

          actions = actor(obs)
          if clip_actions is not None:
            actions = actions.clamp(-clip_actions, clip_actions)
          values, _, _, _, _ = env.step(torch.where(valid[:, None], actions, 0.0))
          obs = TensorDict(values, batch_size=[batch_envs])

          lin_vel_b = robot.data.root_link_lin_vel_b[:, :2]
          ang_vel_b = robot.data.root_link_ang_vel_b[:, 2]
          finite = (
            torch.isfinite(env.sim.data.qpos).all(-1)
            & torch.isfinite(env.sim.data.qvel).all(-1)
            & torch.isfinite(obs["actor"]).flatten(1).all(-1)
            & torch.isfinite(lin_vel_b).all(-1)
            & torch.isfinite(ang_vel_b).all(-1)
          )
          sf = _sensor_max_force(leg_self, batch_envs)
          bf = _sensor_max_force(body_touch, batch_envs)
          hf = _sensor_max_force(hip_touch, batch_envs)
          tf = _sensor_max_force(thigh_touch, batch_envs)
          cf = _sensor_max_force(calf_touch, batch_envs)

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

          if step == SETTLE_STEPS - 1 and not anchor_recorded:
            anchor_xyz = robot.data.root_link_pos_w.clone()
            anchor_recorded = True

          if step >= SETTLE_STEPS:
            ok_step = valid & (~fail) & finite
            xy_err, yaw_err = tracking_errors(lin_vel_b, ang_vel_b, cmd_t)
            meas_steps += ok_step.long()
            sum_err_xy += torch.where(ok_step, xy_err.double(), 0.0)
            sum_err_yaw += torch.where(ok_step, yaw_err.double(), 0.0)
            sum_abs_yaw += torch.where(ok_step, ang_vel_b.abs().double(), 0.0)
            calf_steps_gt1 += (ok_step & (cf > 1.0)).long()
            calf_steps_gt30 += (ok_step & (cf > 30.0)).long()
            drift = torch.linalg.vector_norm(robot.data.root_link_pos_w[:, :2] - anchor_xyz[:, :2], dim=-1)
            max_xy_drift = torch.where(ok_step, torch.maximum(max_xy_drift, drift), max_xy_drift)
            final_xyz = torch.where(ok_step[:, None], robot.data.root_link_pos_w, final_xyz)

          finished = fail | (valid & (step == total_steps - 1))
          failed_ever |= fail
          active &= ~finished
          cmd_term.active.copy_(active)
          if not active.any():
            break

        surv_arr = (~failed_ever).cpu().numpy()
        up_mask = signs < 0
        down_mask = signs > 0
        ms = meas_steps.cpu().numpy()
        surv_meas = surv_arr & (ms > 0)
        tot_ms = max(1, int(ms.sum()))

        mode_summary: dict[str, Any] = {
          "trials": batch_envs,
          "survived": int(surv_arr.sum()),
          "survival_rate": round(float(surv_arr.mean()), 4),
          "redlines": {
            k: int(flags[k].sum().item()) for k in REDLINE_FAILURE_KEYS if int(flags[k].sum().item()) > 0
          },
          "calf_reference_non_redline": {
            "step_rate_gt1n": round(float(calf_steps_gt1.sum().item() / tot_ms), 4),
            "step_rate_gt30n": round(float(calf_steps_gt30.sum().item() / tot_ms), 4),
          },
          "mean_err_xy_m_s": (
            round(float((sum_err_xy.cpu().numpy()[surv_meas] / ms[surv_meas]).mean()), 4)
            if surv_meas.any()
            else None
          ),
          "mean_err_yaw_rad_s": (
            round(float((sum_err_yaw.cpu().numpy()[surv_meas] / ms[surv_meas]).mean()), 4)
            if surv_meas.any()
            else None
          ),
        }
        if mode_name == "pure_yaw_spin":
          mode_summary["inv_stairs_spin"] = _summarize_subset(up_mask, surv_arr, flags)
          mode_summary["pyr_stairs_spin"] = _summarize_subset(down_mask, surv_arr, flags)
          yaw_deg = np.degrees(sum_abs_yaw.cpu().numpy() * STEP_DT)
          drift_max = max_xy_drift.cpu().numpy()
          drift_end = np.linalg.norm(
            (final_xyz[:, :2] - anchor_xyz[:, :2]).cpu().numpy(), axis=-1
          )
          mode_summary["surviving_mean_total_yaw_deg"] = (
            round(float(yaw_deg[surv_meas].mean()), 1) if surv_meas.any() else None
          )
          mode_summary["surviving_mean_max_xy_drift_m"] = (
            round(float(drift_max[surv_meas].mean()), 3) if surv_meas.any() else None
          )
          mode_summary["surviving_mean_final_xy_drift_m"] = (
            round(float(drift_end[surv_meas].mean()), 3) if surv_meas.any() else None
          )
        else:
          dz = (final_xyz[:, 2] - anchor_xyz[:, 2]).cpu().numpy()
          up_surv = up_mask & surv_meas
          down_surv = down_mask & surv_meas
          mode_summary["upstairs"] = {
            **_summarize_subset(up_mask, surv_arr, flags),
            "mean_delta_z_m": round(float(dz[up_surv].mean()), 3) if up_surv.any() else None,
          }
          mode_summary["downstairs"] = {
            **_summarize_subset(down_mask, surv_arr, flags),
            "mean_delta_z_m": round(float(dz[down_surv].mean()), 3) if down_surv.any() else None,
          }

        spec_report[mode_name] = mode_summary
    finally:
      env.close()

    results[spec.key] = spec_report

  return detected_phase, results


def _phase_name_at(phases: Sequence[CommandPhase], t_s: float) -> str:
  for p in phases:
    if p.start_s - 1e-9 <= t_s < p.end_s - 1e-9:
      return p.name or "move"
  return phases[-1].name if phases else "move"


def _build_schedule(segment: GbClipSegment, device: str) -> torch.Tensor:
  n_steps = max(1, int(round(segment.duration_s / STEP_DT)))
  sched = torch.zeros((n_steps + 1, 3), dtype=torch.float32, device=device)
  for p in segment.phases:
    s0 = max(0, min(n_steps + 1, int(round(p.start_s / STEP_DT))))
    s1 = max(0, min(n_steps + 1, int(round(p.end_s / STEP_DT))))
    if s1 > s0:
      sched[s0:s1] = torch.tensor(p.command, dtype=torch.float32, device=device)
  if segment.phases:
    sched[n_steps] = torch.tensor(segment.phases[-1].command, dtype=torch.float32, device=device)
  return sched


def _sha256_file(path: Path) -> str:
  h = hashlib.sha256()
  with path.open("rb") as f:
    for chunk in iter(lambda: f.read(1024 * 1024), b""):
      h.update(chunk)
  return h.hexdigest()


@torch.inference_mode()
def record_gb_demo_videos(
  *,
  actor: Any,
  history_length: int,
  clip_actions: float | None,
  label: str,
  out_dir: Path,
  device: str,
  seed: int,
  saved_env_path: Path | None,
  width: int = 640,
  height: int = 360,
  fps: int = 25,
  post_fail_s: float = 1.0,
) -> list[dict[str, Any]]:
  """Render 4 uncut GB staircase demo videos with full red-line + calf telemetry HUD."""
  out_dir.mkdir(parents=True, exist_ok=True)
  render_stride = max(1, int(round((1.0 / STEP_DT) / max(1, int(fps)))))
  post_fail_steps = max(1, int(round(post_fail_s / STEP_DT)))
  title_frames = max(1, int(round(TITLE_CARD_SECONDS * fps)))
  font = _load_font(11)
  clip_results: list[dict[str, Any]] = []

  for clip in build_gb_clip_specs():
    out_path = out_dir / clip.filename
    tmp_mp4 = out_dir / f".{clip.filename}.{os.getpid()}.tmp.mp4"
    tmp_mp4.unlink(missing_ok=True)

    cfg, phase_mode = build_gb_env_cfg(
      clip.spec, 1, history_length, seed, saved_env_path, width=width, height=height
    )
    half_extent = float(clip.spec.patch_size_m) * 0.5 - 1.0
    frames_written = 0
    seg_summaries: list[dict[str, Any]] = []

    env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode="rgb_array")
    try:
      robot = env.scene["robot"]
      feet = env.scene["feet"]
      leg_self = env.scene["leg_self_contact"]
      body_touch = env.scene["body_ground_touch"]
      hip_touch = env.scene["hip_ground_touch"]
      thigh_touch = env.scene["thigh_ground_touch"]
      calf_touch = env.scene["calf_ground_touch"]
      terrain = env.scene.terrain
      cmd_term = env.command_manager.get_term("twist")
      contact_names = [name.split("/")[-1] for name in feet.primary_names]
      foot_order = [contact_names.index(f"{leg}_foot_collision") for leg in FOOT_NAMES]

      with imageio.get_writer(
        str(tmp_mp4),
        fps=int(fps),
        codec="libx264",
        pixelformat="yuv420p",
        quality=7,
        macro_block_size=16,
      ) as writer:
        for seg_idx, segment in enumerate(clip.segments):
          if seg_idx > 0:
            card = render_title_card(
              width,
              height,
              title=f"{clip.spec.key} | {segment.seg_id}",
              subtitle=segment.description,
              font=_load_font(16),
            )
            for _ in range(title_frames):
              writer.append_data(card)
              frames_written += 1

          schedule = _build_schedule(segment, device)
          n_steps = max(1, int(round(segment.duration_s / STEP_DT)))
          cmd_term.schedule = schedule.unsqueeze(0)
          cmd_term.active.fill_(True)

          t_idx = 0 if segment.sign < 0 else 1
          terrain.terrain_types[:] = t_idx
          terrain.terrain_levels[:] = 0
          terrain.env_origins[:] = terrain.terrain_origins[0, t_idx]
          jitter = np.asarray([segment.xy_jitter], dtype=np.float32)
          offset_arr, _ = compute_gb_spawn_offsets(
            clip.spec, np.array([segment.sign], dtype=np.int64), jitter
          )
          env.benchmark_initial_offsets = torch.as_tensor(offset_arr, device=device)
          env.benchmark_initial_pitch = torch.zeros(1, device=device)

          values, _ = env.reset(seed=seed + seg_idx)
          obs = TensorDict(values, batch_size=[1])
          validate_observation(obs, history_length)
          if hasattr(actor, "reset"):
            actor.reset()

          anchor_xy = robot.data.root_link_pos_w[0, :2].clone()
          anchor_set = False
          err_xy_hist: list[float] = []
          err_yaw_hist: list[float] = []
          roll_hist: list[float] = []
          pitch_hist: list[float] = []
          cum_yaw_deg = 0.0
          max_drift_m = 0.0
          calf_steps_gt1 = 0
          active_meas = 0
          first_fail_t: float | None = None
          fail_reasons: list[str] = []
          post_fail_left: int | None = None

          for step in range(n_steps):
            t_s = step * STEP_DT
            cmd_t = command_term_val = cmd_term.command.clone()
            actions = actor(obs)
            if not torch.isfinite(actions).all():
              first_fail_t = first_fail_t if first_fail_t is not None else t_s
              fail_reasons = fail_reasons or ["nonfinite_action"]
              break
            if clip_actions is not None:
              actions = actions.clamp(-clip_actions, clip_actions)

            values, _, _, _, _ = env.step(actions)
            obs = TensorDict(values, batch_size=[1])

            lin_vel_b = robot.data.root_link_lin_vel_b[:, :2]
            ang_vel_b = robot.data.root_link_ang_vel_b[:, 2]
            finite = bool(
              (
                torch.isfinite(env.sim.data.qpos).all()
                & torch.isfinite(env.sim.data.qvel).all()
                & torch.isfinite(obs["actor"]).all()
                & torch.isfinite(lin_vel_b).all()
                & torch.isfinite(ang_vel_b).all()
              ).item()
            )
            if not finite:
              first_fail_t = first_fail_t if first_fail_t is not None else (step + 1) * STEP_DT
              if "numerical" not in fail_reasons:
                fail_reasons.append("numerical")
              break

            xy_err, yaw_err = tracking_errors(lin_vel_b, ang_vel_b, cmd_t)
            exy = float(xy_err[0].item())
            eyaw = float(yaw_err[0].item())
            r_arr, p_arr = _quat_to_roll_pitch_deg_batch(robot.data.root_link_quat_w[0:1].cpu().numpy())
            roll_deg, pitch_deg = float(r_arr[0]), float(p_arr[0])

            sf = float(_sensor_max_force(leg_self, 1)[0].item())
            bf = float(_sensor_max_force(body_touch, 1)[0].item())
            hf = float(_sensor_max_force(hip_touch, 1)[0].item())
            tf = float(_sensor_max_force(thigh_touch, 1)[0].item())
            cf = float(_sensor_max_force(calf_touch, 1)[0].item())
            tilt = bool((robot.data.projected_gravity_b[0, 2] > -math.cos(math.radians(70.0))).item())
            patch_exit = bool(
              ((robot.data.root_link_pos_w[0, :2] - env.scene.env_origins[0, :2]).abs() > half_extent)
              .any()
              .item()
            )
            active_reasons = [
              rname
              for rname, hit in (
                ("tilt", tilt),
                ("leg_self_collision", sf > 0.0),
                ("body_ground", bf > 0.0),
                ("hip_ground", hf > 1.0),
                ("thigh_ground", tf > 1.0),
                ("patch_exit", patch_exit),
              )
              if hit
            ]
            if active_reasons and first_fail_t is None:
              first_fail_t = (step + 1) * STEP_DT
              fail_reasons = active_reasons
              post_fail_left = post_fail_steps

            seg_tag = _phase_name_at(segment.phases, t_s)
            if not anchor_set and bool((cmd_t.abs() > 1e-4).any().item()):
              anchor_xy = robot.data.root_link_pos_w[0, :2].clone()
              anchor_set = True
            drift_now = float(
              torch.linalg.vector_norm(robot.data.root_link_pos_w[0, :2] - anchor_xy).item()
            )
            if first_fail_t is None and bool((cmd_t.abs() > 1e-4).any().item()):
              err_xy_hist.append(exy)
              err_yaw_hist.append(eyaw)
              roll_hist.append(abs(roll_deg))
              pitch_hist.append(abs(pitch_deg))
              cum_yaw_deg += math.degrees(abs(float(ang_vel_b[0].item())) * STEP_DT)
              max_drift_m = max(max_drift_m, drift_now)
              active_meas += 1
              if cf > 1.0:
                calf_steps_gt1 += 1

            foot_found = (feet.data.found > 0).reshape(1, 4)[0, foot_order].detach().cpu().tolist()
            if step % render_stride == 0 or (post_fail_left is not None and post_fail_left <= 1):
              raw = env.render()
              if raw is not None:
                cvx, cvy, cwz = [float(x) for x in cmd_t[0].tolist()]
                avx, avy = [float(x) for x in lin_vel_b[0].tolist()]
                awz = float(ang_vel_b[0].item())
                top_line = (
                  f"{clip.spec.key} | {seg_tag} | t={t_s:4.1f}s | "
                  f"c({cvx:+.2f},{cvy:+.2f},{cwz:+.2f}) v({avx:+.2f},{avy:+.2f},{awz:+.2f})"
                )
                bot_line = (
                  f"yaw={cum_yaw_deg:5.0f}deg drift={drift_now:.2f}m "
                  f"eXY={exy:.2f} eW={eyaw:.2f}"
                )
                badge = f"FAIL:{','.join(fail_reasons)}" if fail_reasons else "OK"
                composed = composite_hud(
                  raw,
                  top_text=top_line,
                  bottom_text=bot_line,
                  foot_contacts=[bool(x) for x in foot_found],
                  status_badge=badge,
                  failed=bool(fail_reasons),
                  font=font,
                )
                writer.append_data(composed)
                frames_written += 1

            if post_fail_left is not None:
              post_fail_left -= 1
              if post_fail_left <= 0:
                break

          seg_summaries.append(
            {
              "seg_id": segment.seg_id,
              "description": segment.description,
              "sign": segment.sign,
              "survived": not fail_reasons,
              "first_fail_time_s": round(float(first_fail_t), 3) if first_fail_t is not None else None,
              "failure_reason": ",".join(fail_reasons),
              "mean_err_xy": round(float(np.mean(err_xy_hist)), 4) if err_xy_hist else None,
              "mean_err_yaw": round(float(np.mean(err_yaw_hist)), 4) if err_yaw_hist else None,
              "total_yaw_deg": round(float(cum_yaw_deg), 1),
              "max_xy_drift_m": round(float(max_drift_m), 3),
              "roll_p95_deg": round(float(np.percentile(roll_hist, 95)), 2) if roll_hist else None,
              "pitch_p95_deg": round(float(np.percentile(pitch_hist, 95)), 2) if pitch_hist else None,
              "calf_step_rate_gt1n": round(float(calf_steps_gt1 / max(1, active_meas)), 4),
            }
          )
      os.replace(tmp_mp4, out_path)
    finally:
      env.close()
      tmp_mp4.unlink(missing_ok=True)

    info = {
      "spec": clip.spec.key,
      "title": clip.title,
      "filename": clip.filename,
      "video_path": str(out_path),
      "sha256": _sha256_file(out_path),
      "size_mb": round(out_path.stat().st_size / (1024.0 * 1024.0), 3),
      "frames": int(frames_written),
      "fps": int(fps),
      "phase_mode": phase_mode,
      "all_segments_survived": all(s["survived"] for s in seg_summaries),
      "segments": seg_summaries,
    }
    clip_results.append(info)
    print(
      f"[GB-VIDEO] {clip.spec.key}: file={clip.filename} frames={frames_written} "
      f"size={info['size_mb']:.3f}MB survived={info['all_segments_survived']}",
      flush=True,
    )
  return clip_results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--checkpoint", type=Path, required=True, help="Checkpoint model_*.pt path.")
  p.add_argument("--label", default="", help="Human-readable label.")
  p.add_argument("--output-dir", type=Path, required=True, help="Directory for reports and MP4 clips.")
  p.add_argument("--batch-envs", type=int, default=64, help="Trials per GB stair size & mode (even >= 8).")
  p.add_argument("--seed", type=int, default=20261010, help="Evaluation seed.")
  p.add_argument("--device", default="cuda:0", help="Torch device (default: cuda:0).")
  p.add_argument("--width", type=int, default=640)
  p.add_argument("--height", type=int, default=360)
  p.add_argument("--fps", type=int, default=25)
  p.add_argument("--post-fail-s", type=float, default=1.0)
  p.add_argument("--skip-videos", action="store_true", help="Run only batch numerical evaluation.")
  p.add_argument("--preflight", action="store_true", help="CPU-only geometry/sensor/phase preflight.")
  return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
  args = parse_args(argv)
  checkpoint = args.checkpoint.expanduser().resolve()
  if not checkpoint.is_file():
    raise FileNotFoundError(f"Missing checkpoint: {checkpoint}")
  if args.batch_envs < 8 or args.batch_envs % 2:
    raise ValueError(f"--batch-envs must be even and >= 8, got {args.batch_envs}")

  saved_env_path = checkpoint.parent / "params" / "env.yaml"
  resolved_env_path = saved_env_path if saved_env_path.is_file() else None
  output_dir = args.output_dir.expanduser().resolve()

  if args.preflight:
    rng = np.random.default_rng(args.seed)
    xy_jitter = rng.uniform(-0.30, 0.30, size=(args.batch_envs, 2)).astype(np.float32)
    half_b = args.batch_envs // 2
    signs = np.array([-1] * half_b + [1] * (args.batch_envs - half_b), dtype=np.int64)
    preflight_specs: dict[str, Any] = {}
    phase_modes: set[str] = set()
    expected_sensors = {
      "feet",
      "leg_self_contact",
      "body_ground_touch",
      "hip_ground_touch",
      "thigh_ground_touch",
      "calf_ground_touch",
    }
    for spec in GB_STAIR_SPECS:
      offsets, spans = compute_gb_spawn_offsets(spec, signs, xy_jitter)
      min_span = float(spans.min())
      if min_span < 0.9 * spec.step_height_m or not np.isfinite(offsets).all():
        raise RuntimeError(f"Invalid spawn geometry for {spec.key}: min_span={min_span}")
      cfg, phase_mode = build_gb_env_cfg(spec, args.batch_envs, 24, args.seed, resolved_env_path)
      phase_modes.add(phase_mode)
      if cfg.scene.entities["robot"].collisions != (LEG_SELF_COLLISION,):
        raise RuntimeError(f"LEG_SELF_COLLISION missing on {spec.key}")
      sensor_names = {s.name for s in (cfg.scene.sensors or ())}
      if not expected_sensors <= sensor_names:
        raise RuntimeError(f"Missing health sensors on {spec.key}")
      preflight_specs[spec.key] = {
        "min_footprint_span_m": round(min_span, 4),
        "phase_mode": phase_mode,
      }
    if torch.cuda.is_initialized():
      raise RuntimeError("CPU preflight initialized CUDA")
    print(
      json.dumps(
        {
          "status": "passed",
          "checkpoint": str(checkpoint),
          "phase_modes": sorted(phase_modes),
          "specs": preflight_specs,
          "clips": [c.filename for c in build_gb_clip_specs()],
          "cuda_initialized": torch.cuda.is_initialized(),
        },
        indent=2,
      )
    )
    return 0

  runtime = {**verify_runtime(), "role": "gb_stairs_demo"}
  configure_torch_backends()
  actor, history_length, ckpt_info = load_policy(checkpoint, args.device)
  original_sha = state_sha(actor)

  output_dir.mkdir(parents=True, exist_ok=True)
  phase_mode, batch_results = run_gb_batch_eval(
    actor=actor,
    history_length=history_length,
    clip_actions=ckpt_info["clip_actions"],
    saved_env_path=resolved_env_path,
    batch_envs=args.batch_envs,
    device=args.device,
    seed=args.seed,
  )

  video_clips: list[dict[str, Any]] = []
  if not args.skip_videos:
    video_clips = record_gb_demo_videos(
      actor=actor,
      history_length=history_length,
      clip_actions=ckpt_info["clip_actions"],
      label=args.label or checkpoint.parent.name,
      out_dir=output_dir / "videos",
      device=args.device,
      seed=args.seed,
      saved_env_path=resolved_env_path,
      width=args.width,
      height=args.height,
      fps=args.fps,
      post_fail_s=args.post_fail_s,
    )
    video_manifest = {
      "schema": "Go2-GB-Stairs-Video-v1",
      "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
      "label": args.label or checkpoint.parent.name,
      "phase_mode": phase_mode,
      "checkpoint": ckpt_info,
      "all_clips_survived": all(c["all_segments_survived"] for c in video_clips),
      "clips": video_clips,
    }
    (output_dir / "video_manifest.json").write_text(
      json.dumps(video_manifest, ensure_ascii=False, indent=2) + "\n"
    )

  policy_unchanged = (state_sha(actor) == original_sha) and (
    sha_file(checkpoint) == ckpt_info["sha256"]
  )
  if not policy_unchanged:
    raise RuntimeError("Policy or checkpoint mutated during GB stairs evaluation")

  report = {
    "schema": "gb-stairs-eval-v1",
    "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
    "label": args.label or checkpoint.parent.name,
    "checkpoint": ckpt_info,
    "phase_mode": phase_mode,
    "seed": int(args.seed),
    "batch_envs_per_spec": int(args.batch_envs),
    "runtime": runtime,
    "policy_unchanged": policy_unchanged,
    "results": batch_results,
    "video_clips": [
      {
        "spec": c["spec"],
        "filename": c["filename"],
        "all_segments_survived": c["all_segments_survived"],
        "size_mb": c["size_mb"],
        "segments": c["segments"],
      }
      for c in video_clips
    ],
  }
  out_json = output_dir / "gb_stairs_report.json"
  out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
  print(f"GB_STAIRS_OK {out_json}", flush=True)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
