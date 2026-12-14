#!/usr/bin/env python3
"""Headless MuJoCo EGL video recorder for Stage 3A proprioceptive takeover rollouts."""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(_REPO_ROOT))

from src.mujoco_warp_runtime import configure_runtime

configure_runtime()

import argparse
import json
import math
from typing import Any, Sequence

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tensordict import TensorDict
import torch

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.viewer.viewer_config import ViewerConfig

import src.tasks
from scripts.eval_skill1_takeover import (
  _sensor_max_force_n,
  verify_compiled_platform_raycasts,
)
from scripts.eval_skill2_takeover import verify_compiled_drop_raycasts
from scripts.eval_skill3_takeover import verify_compiled_jump_raycasts
from scripts.eval_skill4_takeover import verify_compiled_crawl_raycasts
from scripts.eval_skill5_takeover import verify_compiled_fall_raycasts
from src.benchmarks.blind_loco.policy import load_policy
from src.experiment_control.blind_training import validate_blind_actor_config
from src.tasks.blind_parkour.crawl_mdp import CommandCrawlCommand
from src.tasks.blind_parkour.drop_mdp import DropRecoveryCommand
from src.tasks.blind_parkour.env_cfgs import (
  unitree_go2_blind_command_jump_env_cfg,
  unitree_go2_blind_crawl_env_cfg,
  unitree_go2_blind_drop_recovery_env_cfg,
  unitree_go2_blind_fall_recovery_env_cfg,
  unitree_go2_blind_platform_climb_env_cfg,
)
from src.tasks.blind_parkour.fall_mdp import FallRecoveryCommand
from src.tasks.blind_parkour.jump_mdp import CommandJumpCommand
from src.tasks.blind_parkour.mdp import PlatformClimbCommand
from src.tasks.blind_parkour.takeover import (
  CrawlTakeoverControllerConfig,
  DropTakeoverControllerConfig,
  FallRecoveryTakeoverControllerConfig,
  JumpTakeoverControllerConfig,
  MODE_BLENDING,
  MODE_CLIMB,
  MODE_SKILL0_ACTIVE,
  ProprioceptiveCrawlTakeoverController,
  ProprioceptiveDropTakeoverController,
  ProprioceptiveFallRecoveryTakeoverController,
  ProprioceptiveJumpTakeoverController,
  ProprioceptiveTakeoverController,
  Stage1AcceptanceConfig,
  Stage1CrawlAcceptanceConfig,
  Stage1DropAcceptanceConfig,
  Stage1FallRecoveryAcceptanceConfig,
  Stage1JumpAcceptanceConfig,
  TakeoverControllerConfig,
  evaluate_stage1_crawl_trace,
  evaluate_stage1_drop_trace,
  evaluate_stage1_fall_recovery_trace,
  evaluate_stage1_jump_trace,
  evaluate_stage1_takeover_trace,
  summarize_stage1_crawl_trials,
  summarize_stage1_drop_trials,
  summarize_stage1_fall_recovery_trials,
  summarize_stage1_jump_trials,
  summarize_stage1_trials,
)

FOOT_NAMES = ("FR", "FL", "RR", "RL")
VIDEO_PROTOCOL_VERSION = "Go2-Stage3A-Takeover-Video-v1"
DEFAULT_WIDTH = 640
DEFAULT_HEIGHT = 360
DEFAULT_FPS = 25
TITLE_CARD_SECONDS = 0.5
SUPPORTED_SKILLS = ("skill1", "skill2", "skill3", "skill4", "skill5")
_SKILL_DEFAULT_HEIGHTS: dict[str, list[float]] = {
  "skill1": [0.25, 0.30],
  "skill2": [0.35, 0.50],
  "skill3": [0.40, 0.60],
  "skill4": [0.30, 0.26],
  "skill5": [90.0, 180.0],
}
_SKILL_DEFAULT_MAX_SECONDS: dict[str, float] = {
  "skill1": 13.5,
  "skill2": 10.5,
  "skill3": 11.5,
  "skill4": 14.5,
  "skill5": 12.5,
}
_SKILL_EXPERT_LABELS: dict[str, str] = {
  "skill1": "SKILL#1:CLIMB",
  "skill2": "SKILL#2:DROP",
  "skill3": "SKILL#3:JUMP",
  "skill4": "SKILL#4:CRAWL",
  "skill5": "SKILL#5:RECOVER",
}


def _validate_skill(skill: str) -> None:
  if skill not in SUPPORTED_SKILLS:
    raise ValueError(f"Unsupported skill '{skill}'; expected one of {SUPPORTED_SKILLS}")


def default_heights_for_skill(skill: str) -> list[float]:
  """Return canonical Stage I acceptance heights/widths for a Stage 3A skill."""
  _validate_skill(skill)
  return list(_SKILL_DEFAULT_HEIGHTS[skill])


def default_max_seconds_for_skill(skill: str) -> float:
  """Return default per-segment rollout duration for a Stage 3A skill."""
  _validate_skill(skill)
  return float(_SKILL_DEFAULT_MAX_SECONDS[skill])


def mode_label(skill: str, mode: int) -> str:
  """Map takeover controller integer mode to a compact HUD badge string."""
  _validate_skill(skill)
  if mode == MODE_CLIMB:
    return _SKILL_EXPERT_LABELS[skill]
  if mode == MODE_BLENDING:
    return "HANDOVER:BLEND"
  if mode == MODE_SKILL0_ACTIVE:
    return "SKILL#0:ACTIVE"
  return f"MODE:{int(mode)}"


def _load_font(size: int = 11) -> Any:
  try:
    return ImageFont.load_default(size=size)
  except TypeError:
    return ImageFont.load_default()


def _quat_to_roll_pitch_deg(quat_wxyz: np.ndarray) -> tuple[float, float]:
  w, x, y, z = [float(v) for v in quat_wxyz]
  roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
  pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
  return math.degrees(roll), math.degrees(pitch)


def _mode_accent_colors(mode_code: int, failed: bool) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
  if failed:
    return (232, 72, 85, 255), (176, 36, 52, 240)
  if mode_code == MODE_SKILL0_ACTIVE:
    return (72, 224, 138, 255), (24, 136, 78, 235)
  if mode_code == MODE_BLENDING:
    return (245, 196, 66, 255), (184, 132, 22, 240)
  return (88, 166, 255, 255), (34, 98, 184, 235)


def composite_parkour_hud(
  frame: np.ndarray,
  *,
  top_text: str,
  bottom_text: str,
  foot_contacts: Sequence[bool],
  mode_badge: str,
  mode_code: int,
  failed: bool,
  font: Any | None = None,
) -> np.ndarray:
  """Overlay Stage 3A takeover mode telemetry and 4-foot contact dots on one RGB frame."""
  arr = np.asarray(frame, dtype=np.uint8)
  h, w = arr.shape[:2]
  img = Image.fromarray(arr)
  draw = ImageDraw.Draw(img, "RGBA")
  hud_font = font if font is not None else _load_font(11)

  top_h = min(28, max(20, h // 14))
  bot_h = min(30, max(22, h // 13))
  accent, badge_fill = _mode_accent_colors(int(mode_code), bool(failed))

  draw.rectangle([(0, 0), (w, top_h)], fill=(12, 16, 24, 212))
  draw.rectangle([(0, top_h - 2), (w, top_h)], fill=accent)
  draw.text((8, max(2, (top_h - 14) // 2)), top_text, fill=(242, 246, 252, 255), font=hud_font)

  y0 = max(top_h + 2, h - bot_h)
  draw.rectangle([(0, y0), (w, h)], fill=(12, 16, 24, 212))
  draw.rectangle([(0, y0), (w, y0 + 2)], fill=accent)
  draw.text((8, y0 + max(3, (bot_h - 14) // 2)), bottom_text, fill=(232, 238, 246, 255), font=hud_font)

  badge_text = f"{mode_badge}!" if failed and "FAIL" not in mode_badge else mode_badge
  badge_w = max(92, len(badge_text) * 8 + 14)
  badge_x0 = max(8, w - badge_w - 6)
  draw.rectangle([(badge_x0, y0 + 4), (w - 6, h - 4)], fill=badge_fill, outline=(255, 255, 255, 110), width=1)
  draw.text((badge_x0 + 6, y0 + max(4, (bot_h - 14) // 2)), badge_text, fill=(255, 255, 255, 255), font=hud_font)

  dot_r = 5
  gap = 28
  dots_x0 = max(210, badge_x0 - len(FOOT_NAMES) * gap - 10)
  cy = y0 + bot_h // 2
  for idx, leg in enumerate(FOOT_NAMES):
    active = bool(foot_contacts[idx]) if idx < len(foot_contacts) else False
    cx = dots_x0 + idx * gap
    dot_fill = (68, 226, 132, 255) if active else (92, 102, 118, 210)
    draw.ellipse([(cx - dot_r, cy - dot_r), (cx + dot_r, cy + dot_r)], fill=dot_fill, outline=(230, 236, 244, 200))
    draw.text((cx + dot_r + 2, y0 + max(4, (bot_h - 14) // 2)), leg, fill=(215, 224, 236, 255), font=hud_font)

  return np.asarray(img, dtype=np.uint8)


def render_title_card(
  width: int,
  height: int,
  *,
  title: str,
  subtitle: str,
  font: Any | None = None,
) -> np.ndarray:
  """Render a dark separator frame between Stage 3A height test segments."""
  img = Image.new("RGB", (int(width), int(height)), (15, 20, 30))
  draw = ImageDraw.Draw(img)
  title_font = font if font is not None else _load_font(16)
  sub_font = _load_font(13)
  draw.rectangle([(16, height // 2 - 42), (width - 16, height // 2 + 42)], fill=(24, 31, 46), outline=(88, 166, 255), width=2)
  draw.text((28, height // 2 - 26), title, fill=(240, 246, 252), font=title_font)
  draw.text((28, height // 2 + 6), subtitle, fill=(166, 194, 230), font=sub_font)
  return np.asarray(img, dtype=np.uint8)


def build_parkour_video_env_cfg(
  skill: str,
  heights_m: list[float],
  *,
  seed: int = 42,
  width: int = DEFAULT_WIDTH,
  height: int = DEFAULT_HEIGHT,
  distance: float = 2.55,
  elevation: float = -16.0,
  azimuth: float = 115.0,
  random_trigger_lead: bool = False,
  trigger_lead_range: tuple[float, float] = (0.25, 0.85),
) -> ManagerBasedRlEnvCfg:
  """Build strict blind single-env Stage 3A evaluation cfg with 3/4 tracking camera."""
  if skill not in SUPPORTED_SKILLS:
    raise ValueError(f"Unsupported skill '{skill}'; expected one of {SUPPORTED_SKILLS}")
  if not heights_m:
    raise ValueError("heights_m must contain at least one height")

  if skill == "skill1":
    cfg = unitree_go2_blind_platform_climb_env_cfg(
      play=True,
      eval_heights_m=list(heights_m),
      seed=seed,
    )
    if random_trigger_lead:
      cfg.commands["twist"].deterministic_trigger = False
      cfg.commands["twist"].trigger_lead_range_m = (
        float(trigger_lead_range[0]),
        float(trigger_lead_range[1]),
      )
  elif skill == "skill2":
    cfg = unitree_go2_blind_drop_recovery_env_cfg(
      play=True,
      eval_heights_m=list(heights_m),
      seed=seed,
    )
  elif skill == "skill3":
    cfg = unitree_go2_blind_command_jump_env_cfg(
      play=True,
      eval_widths_m=list(heights_m),
      seed=seed,
    )
  elif skill == "skill4":
    cfg = unitree_go2_blind_crawl_env_cfg(
      play=True,
      eval_clearances_m=list(heights_m),
      seed=seed,
    )
  else:
    cfg = unitree_go2_blind_fall_recovery_env_cfg(
      play=True,
      eval_roll_deg=list(heights_m),
      seed=seed,
    )

  cfg.scene.num_envs = 1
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
  validate_blind_actor_config(cfg)
  return cfg


def _extract_foot_contacts(env: ManagerBasedRlEnv) -> list[bool]:
  try:
    feet = env.scene["feet_ground_contact"]
  except KeyError:
    return [False, False, False, False]
  found = getattr(feet.data, "found", None)
  if found is None:
    return [False, False, False, False]
  contact_names = [str(name).split("/")[-1] for name in getattr(feet, "primary_names", ())]
  foot_order = [
    contact_names.index(f"{leg}_foot_collision")
    if f"{leg}_foot_collision" in contact_names
    else idx
    for idx, leg in enumerate(FOOT_NAMES)
  ]
  arr = (found > 0).reshape(1, -1)[0].detach().cpu().tolist()
  return [bool(arr[idx]) if idx < len(arr) else False for idx in foot_order]


def _make_controller(skill: str, device: str, step_dt: float) -> Any:
  if skill == "skill1":
    return ProprioceptiveTakeoverController(
      1,
      device=device,
      cfg=TakeoverControllerConfig(step_dt=step_dt),
    )
  if skill == "skill2":
    return ProprioceptiveDropTakeoverController(
      1,
      device=device,
      cfg=DropTakeoverControllerConfig(step_dt=step_dt),
    )
  if skill == "skill3":
    return ProprioceptiveJumpTakeoverController(
      1,
      device=device,
      cfg=JumpTakeoverControllerConfig(step_dt=step_dt),
    )
  if skill == "skill4":
    return ProprioceptiveCrawlTakeoverController(
      1,
      device=device,
      cfg=CrawlTakeoverControllerConfig(step_dt=step_dt),
    )
  return ProprioceptiveFallRecoveryTakeoverController(
    1,
    device=device,
    cfg=FallRecoveryTakeoverControllerConfig(step_dt=step_dt),
  )


def _step_controller(
  skill: str,
  controller: Any,
  *,
  projected_gravity_b: torch.Tensor,
  base_ang_vel_b: torch.Tensor,
  pred_aux_state: torch.Tensor,
  a_expert: torch.Tensor,
  a_skill0: torch.Tensor,
  climb_triggered: torch.Tensor | None = None,
  jump_triggered: torch.Tensor | None = None,
  crouch_active: torch.Tensor | None = None,
) -> torch.Tensor:
  if skill == "skill1":
    return controller.step(
      projected_gravity_b=projected_gravity_b,
      base_ang_vel_b=base_ang_vel_b,
      pred_aux_state=pred_aux_state,
      a_skill1=a_expert,
      a_skill0=a_skill0,
      climb_triggered=climb_triggered,
    )
  if skill == "skill2":
    return controller.step(
      projected_gravity_b=projected_gravity_b,
      base_ang_vel_b=base_ang_vel_b,
      pred_aux_state=pred_aux_state,
      a_skill2=a_expert,
      a_skill0=a_skill0,
    )
  if skill == "skill3":
    return controller.step(
      projected_gravity_b=projected_gravity_b,
      base_ang_vel_b=base_ang_vel_b,
      pred_aux_state=pred_aux_state,
      a_skill3=a_expert,
      a_skill0=a_skill0,
      jump_triggered=jump_triggered,
    )
  if skill == "skill4":
    return controller.step(
      projected_gravity_b=projected_gravity_b,
      base_ang_vel_b=base_ang_vel_b,
      pred_aux_state=pred_aux_state,
      a_skill4=a_expert,
      a_skill0=a_skill0,
      crouch_active=crouch_active,
    )
  return controller.step(
    projected_gravity_b=projected_gravity_b,
    base_ang_vel_b=base_ang_vel_b,
    pred_aux_state=pred_aux_state,
    a_skill5=a_expert,
    a_skill0=a_skill0,
  )


def _evaluate_segment_trace(
  skill: str,
  trace: dict[str, Any],
  *,
  col_meta: dict[str, float],
  step_dt: float,
  accept_cfg: Any,
) -> dict[str, Any]:
  single_trace: dict[str, Any] = {k: np.asarray(v) for k, v in trace.items()}
  single_trace["origin_y_m"] = col_meta["origin_y_m"]
  single_trace["deck_half_y_m"] = col_meta["deck_half_y_m"]
  single_trace["step_dt"] = step_dt
  if skill == "skill1":
    single_trace["step_x_m"] = col_meta["step_x_m"]
    single_trace["platform_height_m"] = col_meta["height_m"]
    return evaluate_stage1_takeover_trace(single_trace, accept_cfg)
  if skill == "skill2":
    single_trace["edge_x_m"] = col_meta["edge_x_m"]
    single_trace["drop_height_m"] = col_meta["height_m"]
    single_trace["landing_z_m"] = col_meta["landing_z_m"]
    return evaluate_stage1_drop_trace(single_trace, accept_cfg)
  if skill == "skill3":
    single_trace["gap_end_x_m"] = col_meta["gap_end_x_m"]
    single_trace["gap_width_m"] = col_meta["height_m"]
    single_trace["landing_z_m"] = col_meta["landing_z_m"]
    return evaluate_stage1_jump_trace(single_trace, accept_cfg)
  if skill == "skill4":
    single_trace["tunnel_end_x_m"] = col_meta["tunnel_end_x_m"]
    single_trace["clearance_m"] = col_meta["height_m"]
    single_trace["deck_z_m"] = col_meta["deck_z_m"]
    return evaluate_stage1_crawl_trace(single_trace, accept_cfg)
  single_trace["init_roll_deg"] = col_meta["height_m"]
  single_trace["deck_z_m"] = col_meta["deck_z_m"]
  return evaluate_stage1_fall_recovery_trace(single_trace, accept_cfg)


def record_parkour_takeover_video(
  *,
  skill: str,
  skill0_checkpoint: Path,
  expert_checkpoint: Path,
  heights_m: list[float] | None = None,
  output_mp4: Path | None = None,
  device: str = "cpu",
  seed: int = 42,
  width: int = DEFAULT_WIDTH,
  height: int = DEFAULT_HEIGHT,
  fps: int = DEFAULT_FPS,
  distance: float = 2.55,
  elevation: float = -16.0,
  azimuth: float = 115.0,
  max_seconds: float | None = None,
  label: str | None = None,
  preflight: bool = False,
  random_trigger_lead: bool = False,
  trigger_lead_range: tuple[float, float] = (0.25, 0.85),
) -> dict[str, Any]:
  """Record headless EGL MP4 (or run CPU-only preflight) for Stage 3A Skill -> Skill #0."""
  if skill not in SUPPORTED_SKILLS:
    raise ValueError(f"Unsupported skill '{skill}'; expected one of {SUPPORTED_SKILLS}")
  target_heights = list(heights_m) if heights_m is not None else default_heights_for_skill(skill)
  horizon_s = float(max_seconds) if max_seconds is not None else default_max_seconds_for_skill(skill)
  run_label = label or f"{skill}_takeover"

  if not preflight and output_mp4 is None:
    raise ValueError("output_mp4 is required unless preflight=True")

  src.tasks.register_tasks()
  actor_s0, hist_s0, meta_s0 = load_policy(skill0_checkpoint, device=device)
  actor_exp, hist_exp, meta_exp = load_policy(expert_checkpoint, device=device)
  if hist_s0 != hist_exp:
    raise ValueError(f"History mismatch between Skill #0 ({hist_s0}) and {skill} ({hist_exp})")
  if getattr(actor_exp.source_encoder, "aux_state_dim", 0) < 16:
    raise ValueError(f"{skill} source_encoder must expose >= 16D predicted aux_state")

  cfg = build_parkour_video_env_cfg(
    skill,
    target_heights,
    seed=seed,
    width=width,
    height=height,
    distance=distance,
    elevation=elevation,
    azimuth=azimuth,
    random_trigger_lead=random_trigger_lead,
    trigger_lead_range=trigger_lead_range,
  )

  tmp_mp4: Path | None = None
  if not preflight and output_mp4 is not None:
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp4 = output_mp4.parent / f".{output_mp4.name}.{os.getpid()}.tmp.mp4"
    tmp_mp4.unlink(missing_ok=True)

  render_mode = None if preflight else "rgb_array"
  env = ManagerBasedRlEnv(cfg, device=device, render_mode=render_mode)
  frames_written = 0
  hud_font = _load_font(11)
  card_font = _load_font(16)

  try:
    if skill == "skill1":
      ray_checks = verify_compiled_platform_raycasts(env, target_heights)
      accept_cfg: Any = Stage1AcceptanceConfig(
        platform_heights_m=tuple(target_heights),
        step_dt=float(env.step_dt),
      )
    elif skill == "skill2":
      ray_checks = verify_compiled_drop_raycasts(env, target_heights)
      accept_cfg = Stage1DropAcceptanceConfig(
        drop_heights_m=tuple(target_heights),
        step_dt=float(env.step_dt),
      )
    elif skill == "skill3":
      ray_checks = verify_compiled_jump_raycasts(env, target_heights)
      accept_cfg = Stage1JumpAcceptanceConfig(
        gap_widths_m=tuple(target_heights),
        step_dt=float(env.step_dt),
      )
    elif skill == "skill4":
      ray_checks = verify_compiled_crawl_raycasts(env, target_heights)
      accept_cfg = Stage1CrawlAcceptanceConfig(
        clearances_m=tuple(target_heights),
        step_dt=float(env.step_dt),
      )
    else:
      ray_checks = verify_compiled_fall_raycasts(env, target_heights)
      accept_cfg = Stage1FallRecoveryAcceptanceConfig(
        eval_roll_deg=tuple(target_heights),
        step_dt=float(env.step_dt),
      )

    terrain = env.scene.terrain
    assert terrain is not None and terrain.terrain_origins is not None
    robot = env.scene["robot"]
    cmd = env.command_manager.get_term("twist")
    step_dt = float(env.step_dt)
    max_steps = 25 if preflight else max(1, int(round(horizon_s / step_dt)))
    render_stride = max(1, int(round((1.0 / step_dt) / max(1, int(fps)))))
    title_frames = max(1, int(round(TITLE_CARD_SECONDS * int(fps))))

    segment_reports: list[dict[str, Any]] = []
    verdicts: list[dict[str, Any]] = []

    writer = None
    if tmp_mp4 is not None:
      writer = imageio.get_writer(
        str(tmp_mp4),
        fps=int(fps),
        codec="libx264",
        pixelformat="yuv420p",
        quality=7,
        macro_block_size=16,
      )

    try:
      for col_idx, target_h in enumerate(target_heights):
        terrain.terrain_levels[:] = 0
        terrain.terrain_types[:] = col_idx
        terrain.env_origins[:] = terrain.terrain_origins[0, col_idx]

        obs, _ = env.reset(seed=seed + col_idx)
        env_idx = torch.zeros(1, dtype=torch.long, device=device)
        if skill == "skill1":
          assert isinstance(cmd, PlatformClimbCommand)
          cmd._refresh_env_platform_cache(env_idx)
          lead_m = float(cmd.trigger_lead_m[0].item())
          col_meta = {
            "step_x_m": float(cmd.step_x_w[0].item()),
            "height_m": float(cmd.platform_height_m[0].item()),
            "origin_y_m": float(terrain.env_origins[0, 1].item()),
            "deck_half_y_m": float(cmd.deck_half_y[0].item()),
            "trigger_lead_m": lead_m,
          }
          height_tag = f"climb +{target_h:.2f}m (lead {lead_m:.2f}m)"
        elif skill == "skill2":
          assert isinstance(cmd, DropRecoveryCommand)
          cmd._refresh_env_drop_cache(env_idx)
          col_meta = {
            "edge_x_m": float(cmd.edge_x_w[0].item()),
            "height_m": float(cmd.drop_height_m[0].item()),
            "landing_z_m": float(cmd.landing_z_w[0].item()),
            "origin_y_m": float(terrain.env_origins[0, 1].item()),
            "deck_half_y_m": float(cmd.landing_half_y[0].item()),
          }
          height_tag = f"drop -{target_h:.2f}m"
        elif skill == "skill3":
          assert isinstance(cmd, CommandJumpCommand)
          cmd._refresh_env_jump_cache(env_idx)
          col_meta = {
            "gap_end_x_m": float(cmd.gap_end_x_w[0].item()),
            "height_m": float(cmd.gap_width_m[0].item()),
            "landing_z_m": float(cmd.landing_z_w[0].item()),
            "origin_y_m": float(terrain.env_origins[0, 1].item()),
            "deck_half_y_m": float(cmd.deck_half_y[0].item()),
          }
          height_tag = f"jump {target_h:.2f}m"
        elif skill == "skill4":
          assert isinstance(cmd, CommandCrawlCommand)
          cmd._refresh_env_crawl_cache(env_idx)
          col_meta = {
            "tunnel_end_x_m": float(cmd.tunnel_end_x_w[0].item()),
            "height_m": float((cmd.clearance_z_w[0] - cmd.deck_z_w[0]).item()),
            "deck_z_m": float(cmd.deck_z_w[0].item()),
            "origin_y_m": float(terrain.env_origins[0, 1].item()),
            "deck_half_y_m": float(cmd.deck_half_y[0].item()),
          }
          height_tag = f"crawl {target_h:.2f}m"
        else:
          assert isinstance(cmd, FallRecoveryCommand)
          cmd._refresh_env_fall_cache(env_idx)
          col_meta = {
            "height_m": float(cmd.init_roll_deg[0].item()),
            "deck_z_m": float(cmd.deck_z_w[0].item()),
            "origin_y_m": float(terrain.env_origins[0, 1].item()),
            "deck_half_y_m": float(cmd.deck_half_y[0].item()),
          }
          height_tag = f"roll {target_h:.0f}deg"

        if writer is not None:
          card = render_title_card(
            width,
            height,
            title=f"{run_label} | {skill.upper()} {height_tag}",
            subtitle=f"100% proprioceptive {mode_label(skill, 0)} -> Skill #0 <= 0.2s handover",
            font=card_font,
          )
          for _ in range(title_frames):
            writer.append_data(card)
            frames_written += 1

        controller = _make_controller(skill, device=device, step_dt=step_dt)
        trace: dict[str, list[Any]] = {
          "root_x_m": [],
          "root_y_m": [],
          "root_z_m": [],
          "upright_z": [],
          "vx_mps": [],
          "cmd_vx_mps": [],
          "upper_contact_n": [],
          "mode": [],
        }
        if skill == "skill1":
          trace["hip_contact_n"] = []
          trace["head_lidar_contact_n"] = []
          trace["base_torso_contact_n"] = []
          trace["thigh_contact_n"] = []
          trace["triggered"] = []

        seg_frames = 0
        ended_reason = "horizon"
        with torch.no_grad():
          for step in range(max_steps):
            actor_hist = obs["actor"]
            if not torch.isfinite(actor_hist).all():
              raise RuntimeError("Non-finite actor observation encountered during video rollout")
            td = TensorDict({"actor": actor_hist}, batch_size=[1])
            _, _, pred_aux = actor_exp.source_encoder.encode_all(actor_hist)
            a_exp = actor_exp(td)
            if skill == "skill1":
              actor_hist_s0 = actor_hist.clone()
              actor_hist_s0[:, :, 7] = 0.0
              a_s0 = actor_s0(TensorDict({"actor": actor_hist_s0}, batch_size=[1]))
            else:
              a_s0 = actor_s0(td)
            if not (torch.isfinite(pred_aux).all() and torch.isfinite(a_exp).all() and torch.isfinite(a_s0).all()):
              raise RuntimeError("Non-finite policy or aux_state prediction during video rollout")

            action = _step_controller(
              skill,
              controller,
              projected_gravity_b=robot.data.projected_gravity_b,
              base_ang_vel_b=robot.data.root_link_ang_vel_b,
              pred_aux_state=pred_aux,
              a_expert=a_exp,
              a_skill0=a_s0,
              climb_triggered=cmd.triggered if skill == "skill1" else None,
              jump_triggered=cmd.triggered if skill == "skill3" else None,
              crouch_active=cmd.crouch_active if skill == "skill4" else None,
            )

            root_pos = robot.data.root_link_pos_w[0].detach().cpu().numpy()
            up_z = float((-robot.data.projected_gravity_b[0, 2]).item())
            if skill == "skill5":
              vx_val = float(robot.data.root_link_lin_vel_b[0, 0].item())
              cmd_vx_val = float(cmd.command[0, 0].item())
            else:
              vx_val = float(robot.data.root_link_lin_vel_w[0, 0].item())
              cmd_vx_val = float(cmd.target_vx[0].item())
            thigh_val = float(_sensor_max_force_n(env, "thigh_ground_touch")[0].item())
            upper_val = max(
              float(_sensor_max_force_n(env, "base_ground_touch")[0].item()),
              thigh_val,
            )
            mode_val = int(controller.mode[0].item())
            if skill == "skill1":
              hip_val = float(_sensor_max_force_n(env, "hip_ground_touch")[0].item())
              head_val = float(_sensor_max_force_n(env, "head_lidar_touch")[0].item())
              torso_val = float(_sensor_max_force_n(env, "base_torso_touch")[0].item())
              trace["hip_contact_n"].append(hip_val)
              trace["head_lidar_contact_n"].append(head_val)
              trace["base_torso_contact_n"].append(torso_val)
              trace["thigh_contact_n"].append(thigh_val)
              trace["triggered"].append(bool(cmd.triggered[0].item()))
              hud_failed = (
                (hip_val > 2.0)
                or (head_val > 40.0)
                or (torso_val > 80.0)
                or (mode_val >= 1 and upper_val > 1.0)
              )
            else:
              hud_failed = upper_val > 1.0

            trace["root_x_m"].append(float(root_pos[0]))
            trace["root_y_m"].append(float(root_pos[1]))
            trace["root_z_m"].append(float(root_pos[2]))
            trace["upright_z"].append(up_z)
            trace["vx_mps"].append(vx_val)
            trace["cmd_vx_mps"].append(cmd_vx_val)
            trace["upper_contact_n"].append(upper_val)
            trace["mode"].append(mode_val)

            if writer is not None and step % render_stride == 0:
              raw = env.render()
              if raw is not None:
                quat = robot.data.root_link_quat_w[0].detach().cpu().numpy()
                roll_deg, pitch_deg = _quat_to_roll_pitch_deg(quat)
                t_s = step * step_dt
                badge = mode_label(skill, mode_val)
                top_line = (
                  f"{run_label} | {height_tag} | t={t_s:4.1f}s | "
                  f"vx={vx_val:+.2f}/{cmd_vx_val:+.2f} z={float(root_pos[2]):.2f}m"
                )
                bot_line = f"x={float(root_pos[0]):.2f}m r={roll_deg:+5.1f}deg p={pitch_deg:+5.1f}deg"
                composed = composite_parkour_hud(
                  raw,
                  top_text=top_line,
                  bottom_text=bot_line,
                  foot_contacts=_extract_foot_contacts(env),
                  mode_badge=badge,
                  mode_code=mode_val,
                  failed=hud_failed,
                  font=hud_font,
                )
                writer.append_data(composed)
                frames_written += 1
                seg_frames += 1

            obs, _, terminated, truncated, _ = env.step(action)
            if bool((terminated | truncated)[0].item()):
              ended_reason = "terminated" if bool(terminated[0].item()) else "truncated"
              break

        verdict = _evaluate_segment_trace(
          skill,
          trace,
          col_meta=col_meta,
          step_dt=step_dt,
          accept_cfg=accept_cfg,
        )
        verdicts.append(verdict)
        seg_entry: dict[str, Any] = {
          "col_idx": col_idx,
          "target_height_m": float(target_h),
          "steps_recorded": len(trace["mode"]),
          "frames_written": seg_frames,
          "ended_reason": ended_reason,
          "handover_delay_s": verdict["handover_duration_s"],
          "failure_reason": ", ".join(verdict["failures"]),
          **verdict,
        }
        if "trigger_lead_m" in col_meta:
          seg_entry["trigger_lead_m"] = float(col_meta["trigger_lead_m"])
        segment_reports.append(seg_entry)
    finally:
      if writer is not None:
        writer.close()

    if preflight:
      dummy = np.full((height, width, 3), 96, dtype=np.uint8)
      hud_check = composite_parkour_hud(
        dummy,
        top_text=f"{run_label} | preflight | t=0.0s",
        bottom_text="x=0.00m r=+0.0deg p=+0.0deg",
        foot_contacts=[True, True, True, True],
        mode_badge=mode_label(skill, MODE_CLIMB),
        mode_code=MODE_CLIMB,
        failed=False,
        font=hud_font,
      )
      card_check = render_title_card(
        width,
        height,
        title=f"{run_label} | preflight",
        subtitle="Stage 3A HUD/title preflight",
        font=card_font,
      )
      if hud_check.shape != (height, width, 3) or card_check.shape != (height, width, 3):
        raise RuntimeError("Preflight HUD/title card shape mismatch")

    if tmp_mp4 is not None and output_mp4 is not None:
      tmp_mp4.replace(output_mp4)

    if skill == "skill1":
      summary = summarize_stage1_trials(verdicts, accept_cfg)
    elif skill == "skill2":
      summary = summarize_stage1_drop_trials(verdicts, accept_cfg)
    elif skill == "skill3":
      summary = summarize_stage1_jump_trials(verdicts, accept_cfg)
    elif skill == "skill4":
      summary = summarize_stage1_crawl_trials(verdicts, accept_cfg)
    else:
      summary = summarize_stage1_fall_recovery_trials(verdicts, accept_cfg)
    return {
      "protocol": VIDEO_PROTOCOL_VERSION,
      "preflight": bool(preflight),
      "skill": skill,
      "label": run_label,
      "device": device,
      "heights_m": [float(h) for h in target_heights],
      "skill0_checkpoint": meta_s0["path"],
      "expert_checkpoint": meta_exp["path"],
      "output_mp4": str(output_mp4) if output_mp4 is not None else None,
      "frames_written": frames_written,
      "raycast_checks": ray_checks,
      "segments": segment_reports,
      "summary": summary,
    }
  except Exception:
    if tmp_mp4 is not None:
      tmp_mp4.unlink(missing_ok=True)
    raise
  finally:
    env.close()


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--skill", choices=SUPPORTED_SKILLS, required=True)
  parser.add_argument("--skill0-checkpoint", type=Path, required=True)
  parser.add_argument("--expert-checkpoint", type=Path, required=True)
  parser.add_argument("--heights", type=float, nargs="+", default=None)
  parser.add_argument("--output-mp4", type=Path, default=None)
  parser.add_argument("--output-json", type=Path, default=None)
  parser.add_argument("--device", default="cpu")
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--width", type=int, default=DEFAULT_WIDTH)
  parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
  parser.add_argument("--fps", type=int, default=DEFAULT_FPS)
  parser.add_argument("--distance", type=float, default=2.55)
  parser.add_argument("--elevation", type=float, default=-16.0)
  parser.add_argument("--azimuth", type=float, default=115.0)
  parser.add_argument("--max-seconds", type=float, default=None)
  parser.add_argument("--label", default=None)
  parser.add_argument("--random-trigger-lead", action="store_true")
  parser.add_argument("--trigger-lead-range", type=float, nargs=2, default=[0.25, 0.85])
  parser.add_argument("--preflight", action="store_true")
  args = parser.parse_args(argv)

  if not args.preflight and args.output_mp4 is None:
    parser.error("--output-mp4 is required unless --preflight is set")

  report = record_parkour_takeover_video(
    skill=args.skill,
    skill0_checkpoint=args.skill0_checkpoint,
    expert_checkpoint=args.expert_checkpoint,
    heights_m=list(args.heights) if args.heights is not None else None,
    output_mp4=args.output_mp4,
    device=args.device,
    seed=args.seed,
    width=args.width,
    height=args.height,
    fps=args.fps,
    distance=args.distance,
    elevation=args.elevation,
    azimuth=args.azimuth,
    max_seconds=args.max_seconds,
    label=args.label,
    preflight=args.preflight,
    random_trigger_lead=args.random_trigger_lead,
    trigger_lead_range=(float(args.trigger_lead_range[0]), float(args.trigger_lead_range[1])),
  )

  out_json = args.output_json
  if out_json is None and args.output_mp4 is not None and not args.preflight:
    out_json = args.output_mp4.with_suffix(".summary.json")
  if out_json is not None:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n")

  if args.preflight:
    print(json.dumps(report["raycast_checks"]))
    print("PARKOUR_VIDEO_PREFLIGHT_OK")
    return 0

  print(json.dumps({"output_mp4": report["output_mp4"], "frames_written": report["frames_written"], "summary": report["summary"]}, indent=2))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
