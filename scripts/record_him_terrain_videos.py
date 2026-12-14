#!/usr/bin/env python3
"""Headless MuJoCo per-terrain rollout video recorder for Unitree Go2 blind locomotion."""
from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Sequence

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tensordict import TensorDict
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.torch import configure_torch_backends
from mjlab.viewer.viewer_config import ViewerConfig

from src.benchmarks.blind_loco.environment import (
    make_environment_cfg as make_flat_env_cfg,
    validate_observation,
)
from src.benchmarks.blind_loco.metrics import tracking_errors
from src.benchmarks.blind_loco.policy import load_policy
from src.benchmarks.blind_loco.protocol import TerrainSpec
from src.benchmarks.him_tracking.protocol import (
    PATCH_SIZE,
    SETTLE_SECONDS,
    STEP_DT,
    TERRAIN_TYPES,
    terrain_bank,
)
from src.benchmarks.him_tracking.terrains import (
    make_environment_cfg as make_tracking_env_cfg,
    spawn_offsets,
)
from src.tasks.velocity.mdp.observations import apply_saved_phase_observation

FOOT_NAMES = ("FR", "FL", "RR", "RL")
VIDEO_PROTOCOL_VERSION = "Go2-HIM-Video-Inspect-v1"
DEFAULT_WIDTH = 640
DEFAULT_HEIGHT = 360
DEFAULT_FPS = 25
DEFAULT_POST_FAIL_S = 1.0
TITLE_CARD_SECONDS = 0.4


@dataclass(frozen=True)
class CommandPhase:
    """Piecewise-constant twist command over [start_s, end_s)."""

    start_s: float
    end_s: float
    command: tuple[float, float, float]
    name: str = ""


@dataclass(frozen=True)
class SegmentSpec:
    """One self-contained rollout segment inside a terrain video."""

    seg_id: str
    description: str
    terrain_name: str
    duration_s: float
    phases: tuple[CommandPhase, ...]
    xy_jitter: tuple[float, float] = (0.0, 0.0)
    is_flat: bool = False


@dataclass(frozen=True)
class TerrainClipSpec:
    """Video clip definition containing one or more segments on one terrain family."""

    terrain_key: str
    filename: str
    title: str
    segments: tuple[SegmentSpec, ...]


def build_default_clip_specs() -> tuple[TerrainClipSpec, ...]:
    """Return the fixed 5-terrain inspection battery (Go2-HIM-Video-Inspect-v1)."""
    return (
        TerrainClipSpec(
            terrain_key="flat",
            filename="01_flat_gait.mp4",
            title="Flat Gait & Nominal Stability (0-12s)",
            segments=(
                SegmentSpec(
                    seg_id="flat_all_axes",
                    description="Stand -> Forward -> Backward -> Lateral -> Pure Yaw",
                    terrain_name="flat",
                    duration_s=12.0,
                    xy_jitter=(0.0, 0.0),
                    is_flat=True,
                    phases=(
                        CommandPhase(0.0, 2.0, (0.00, 0.00, 0.00), "stand"),
                        CommandPhase(2.0, 5.0, (0.80, 0.00, 0.00), "forward"),
                        CommandPhase(5.0, 7.5, (-0.60, 0.00, 0.00), "backward"),
                        CommandPhase(7.5, 10.0, (0.00, 0.60, 0.00), "lateral"),
                        CommandPhase(10.0, 12.0, (0.00, 0.00, 1.00), "yaw_pivot"),
                    ),
                ),
            ),
        ),
        TerrainClipSpec(
            terrain_key="slopes",
            filename="02_slopes.mp4",
            title="Smooth Slopes L4 (17.78 deg): Downhill Combined & Uphill Linear",
            segments=(
                SegmentSpec(
                    seg_id="slopes_A_downhill_r2_comb",
                    description="L4 slopes s+1 downhill combined (1.40, +0.30, +0.80)",
                    terrain_name="slopes_l4_s1_g0",
                    duration_s=6.0,
                    xy_jitter=(0.0, 0.0),
                    phases=(
                        CommandPhase(0.0, 1.0, (0.00, 0.00, 0.00), "settle"),
                        CommandPhase(1.0, 6.0, (1.40, 0.30, 0.80), "down_comb"),
                    ),
                ),
                SegmentSpec(
                    seg_id="slopes_B_uphill_r2_lin",
                    description="L4 slopes s-1 uphill linear (1.50, 0.00, 0.00)",
                    terrain_name="slopes_l4_s-1_g0",
                    duration_s=6.0,
                    xy_jitter=(0.0, 0.0),
                    phases=(
                        CommandPhase(0.0, 1.0, (0.00, 0.00, 0.00), "settle"),
                        CommandPhase(1.0, 6.0, (1.50, 0.00, 0.00), "up_lin"),
                    ),
                ),
            ),
        ),
        TerrainClipSpec(
            terrain_key="rough_slopes",
            filename="03_rough_slopes.mp4",
            title="Rough Slopes L4 (17.78 deg + 4.11 cm): Downhill & Uphill",
            segments=(
                SegmentSpec(
                    seg_id="rough_A_downhill_r2_comb",
                    description="L4 rough_slopes s+1 downhill combined (1.30, -0.30, -0.80)",
                    terrain_name="rough_slopes_l4_s1_g0",
                    duration_s=6.0,
                    xy_jitter=(0.0, 0.0),
                    phases=(
                        CommandPhase(0.0, 1.0, (0.00, 0.00, 0.00), "settle"),
                        CommandPhase(1.0, 6.0, (1.30, -0.30, -0.80), "rough_down_comb"),
                    ),
                ),
                SegmentSpec(
                    seg_id="rough_B_uphill_r2_lin",
                    description="L4 rough_slopes s-1 uphill linear (1.40, 0.00, 0.00)",
                    terrain_name="rough_slopes_l4_s-1_g0",
                    duration_s=6.0,
                    xy_jitter=(0.0, 0.0),
                    phases=(
                        CommandPhase(0.0, 1.0, (0.00, 0.00, 0.00), "settle"),
                        CommandPhase(1.0, 6.0, (1.40, 0.00, 0.00), "rough_up_lin"),
                    ),
                ),
            ),
        ),
        TerrainClipSpec(
            terrain_key="stairs",
            filename="04_stairs.mp4",
            title="Stairs L4 (13.0 cm): Forward Upstairs & Backward/Oblique Upstairs",
            segments=(
                SegmentSpec(
                    seg_id="stairs_A_fwd_up",
                    description="L4 stairs s-1 spawn (+4,0) forward upstairs (0.85, 0.00, 0.00)",
                    terrain_name="stairs_l4_s-1_g0",
                    duration_s=6.0,
                    xy_jitter=(0.0, 0.0),
                    phases=(
                        CommandPhase(0.0, 1.0, (0.00, 0.00, 0.00), "settle"),
                        CommandPhase(1.0, 6.0, (0.85, 0.00, 0.00), "stairs_fwd"),
                    ),
                ),
                SegmentSpec(
                    seg_id="stairs_B_back_oblique_up",
                    description="L4 stairs s-1 spawn (-4,0) back/oblique up (-0.65, +0.40, +0.35)",
                    terrain_name="stairs_l4_s-1_g0",
                    duration_s=6.0,
                    xy_jitter=(-8.0, 0.0),
                    phases=(
                        CommandPhase(0.0, 1.0, (0.00, 0.00, 0.00), "settle"),
                        CommandPhase(1.0, 6.0, (-0.65, 0.40, 0.35), "stairs_back_obl"),
                    ),
                ),
            ),
        ),
        TerrainClipSpec(
            terrain_key="discrete_obstacles",
            filename="05_discrete_obstacles.mp4",
            title="Discrete Obstacles L4 (9.44 cm): Fwd+Lat & Combined Turning",
            segments=(
                SegmentSpec(
                    seg_id="discrete_A_fwd_lat",
                    description="L4 discrete s+1 fwd+lat (0.85, +0.25, 0.00)",
                    terrain_name="discrete_obstacles_l4_s1_g0",
                    duration_s=6.0,
                    xy_jitter=(0.0, 0.0),
                    phases=(
                        CommandPhase(0.0, 1.0, (0.00, 0.00, 0.00), "settle"),
                        CommandPhase(1.0, 6.0, (0.85, 0.25, 0.00), "disc_fwd_lat"),
                    ),
                ),
                SegmentSpec(
                    seg_id="discrete_B_comb_turn",
                    description="L4 discrete s+1 combined turn (0.75, -0.30, +0.70)",
                    terrain_name="discrete_obstacles_l4_s1_g0",
                    duration_s=6.0,
                    xy_jitter=(0.0, 0.0),
                    phases=(
                        CommandPhase(0.0, 1.0, (0.00, 0.00, 0.00), "settle"),
                        CommandPhase(1.0, 6.0, (0.75, -0.30, 0.70), "disc_comb"),
                    ),
                ),
            ),
        ),
    )


def build_multispeed_flat_clip_spec() -> TerrainClipSpec:
    """Return optional multi-speed flat-gait clip covering 0.45 / 0.80 / 1.50 m/s."""
    return TerrainClipSpec(
        terrain_key="flat_multispeed",
        filename="00_flat_multispeed.mp4",
        title="Flat Multi-Speed Gait (0.45 / 0.80 / 1.50 m/s)",
        segments=(
            SegmentSpec(
                seg_id="flat_multispeed_045_080_150",
                description="Stand -> 0.45 m/s -> 0.80 m/s -> 1.50 m/s",
                terrain_name="flat",
                duration_s=12.0,
                xy_jitter=(0.0, 0.0),
                is_flat=True,
                phases=(
                    CommandPhase(0.0, 1.5, (0.00, 0.00, 0.00), "stand"),
                    CommandPhase(1.5, 5.0, (0.45, 0.00, 0.00), "slow_0.45"),
                    CommandPhase(5.0, 8.5, (0.80, 0.00, 0.00), "mid_0.80"),
                    CommandPhase(8.5, 12.0, (1.50, 0.00, 0.00), "fast_1.50"),
                ),
            ),
        ),
    )


def build_command_schedule(
    segment: SegmentSpec,
    step_dt: float = STEP_DT,
    device: str = "cpu",
) -> torch.Tensor:
    """Build deterministic ``[n_steps + 1, 3]`` command schedule and phase mask helpers."""
    n_steps = max(1, int(round(segment.duration_s / step_dt)))
    schedule = torch.zeros((n_steps + 1, 3), dtype=torch.float32, device=device)
    for phase in segment.phases:
        start_idx = max(0, min(n_steps + 1, int(round(phase.start_s / step_dt))))
        end_idx = max(0, min(n_steps + 1, int(round(phase.end_s / step_dt))))
        if end_idx > start_idx:
            schedule[start_idx:end_idx] = torch.tensor(phase.command, dtype=torch.float32, device=device)
    if segment.phases:
        last_cmd = torch.tensor(segment.phases[-1].command, dtype=torch.float32, device=device)
        schedule[n_steps] = last_cmd
    return schedule


def _phase_name_at(segment: SegmentSpec, t_s: float) -> str:
    for phase in segment.phases:
        if phase.start_s - 1e-9 <= t_s < phase.end_s - 1e-9:
            return phase.name or "move"
    return segment.phases[-1].name if segment.phases else "move"


def filter_clip_bank(clip: TerrainClipSpec) -> tuple[dict[str, Any], ...]:
    """Return ONLY the unique sub-terrain entries required for ``clip``."""
    if clip.terrain_key in ("flat", "flat_multispeed"):
        return ()
    if clip.terrain_key not in TERRAIN_TYPES:
        raise ValueError(f"Unsupported terrain_key: {clip.terrain_key}")
    needed = tuple(dict.fromkeys(seg.terrain_name for seg in clip.segments))
    bank_by_name = {entry["name"]: entry for entry in terrain_bank(clip.terrain_key)}
    missing = [name for name in needed if name not in bank_by_name]
    if missing:
        raise ValueError(f"Unknown terrain names for {clip.terrain_key}: {missing}")
    return tuple(bank_by_name[name] for name in needed)


def build_clip_env_cfg(
    clip: TerrainClipSpec,
    history_length: int,
    seed: int = 20261010,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    distance: float = 2.35,
    elevation: float = -18.0,
    azimuth: float = 125.0,
    saved_env_path: Path | None = None,
):
    """Build frozen physics/terrain env cfg for one terrain clip without mutating benchmarks."""
    if clip.terrain_key in ("flat", "flat_multispeed"):
        cfg = make_flat_env_cfg((TerrainSpec("flat", "flat"),), 1, history_length, seed)
    else:
        filtered = filter_clip_bank(clip)
        cfg = make_tracking_env_cfg(filtered, 1, history_length, seed)

    if saved_env_path is not None:
        apply_saved_phase_observation(cfg, saved_env_path)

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
    return cfg


def _load_font(size: int = 11) -> Any:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def composite_hud(
    frame: np.ndarray,
    *,
    top_text: str,
    bottom_text: str,
    foot_contacts: Sequence[bool],
    status_badge: str,
    failed: bool,
    font: Any | None = None,
) -> np.ndarray:
    """Overlay clean top/bottom telemetry banners and per-foot contact indicators."""
    arr = np.asarray(frame, dtype=np.uint8)
    h, w = arr.shape[:2]
    img = Image.fromarray(arr)
    draw = ImageDraw.Draw(img, "RGBA")
    hud_font = font if font is not None else _load_font(11)

    top_h = min(28, max(20, h // 14))
    bot_h = min(30, max(22, h // 13))
    accent = (232, 72, 85, 255) if failed else (72, 224, 138, 255)

    # Top bar
    draw.rectangle([(0, 0), (w, top_h)], fill=(12, 16, 24, 210))
    draw.rectangle([(0, top_h - 2), (w, top_h)], fill=accent)
    draw.text((8, max(2, (top_h - 14) // 2)), top_text, fill=(242, 246, 252, 255), font=hud_font)

    # Bottom bar
    y0 = max(top_h + 2, h - bot_h)
    draw.rectangle([(0, y0), (w, h)], fill=(12, 16, 24, 210))
    draw.rectangle([(0, y0), (w, y0 + 2)], fill=accent)
    draw.text((8, y0 + max(3, (bot_h - 14) // 2)), bottom_text, fill=(232, 238, 246, 255), font=hud_font)

    # Right-side foot contact dots [FR, FL, RR, RL] + status badge
    badge_w = max(72, len(status_badge) * 8 + 14)
    badge_x0 = max(8, w - badge_w - 6)
    badge_fill = (176, 36, 52, 240) if failed else (24, 136, 78, 235)
    draw.rectangle([(badge_x0, y0 + 4), (w - 6, h - 4)], fill=badge_fill, outline=(255, 255, 255, 90), width=1)
    draw.text((badge_x0 + 6, y0 + max(4, (bot_h - 14) // 2)), status_badge, fill=(255, 255, 255, 255), font=hud_font)

    dot_r = 5
    gap = 28
    dots_x0 = max(220, badge_x0 - len(FOOT_NAMES) * gap - 10)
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
    """Create a crisp dark separator frame between stitched rollout segments."""
    img = Image.new("RGB", (int(width), int(height)), (15, 20, 30))
    draw = ImageDraw.Draw(img)
    title_font = font if font is not None else _load_font(16)
    sub_font = _load_font(13)
    draw.rectangle([(16, height // 2 - 42), (width - 16, height // 2 + 42)], fill=(24, 31, 46), outline=(88, 166, 255), width=2)
    draw.text((28, height // 2 - 26), title, fill=(240, 246, 252), font=title_font)
    draw.text((28, height // 2 + 6), subtitle, fill=(166, 194, 230), font=sub_font)
    return np.asarray(img, dtype=np.uint8)


def _quat_to_roll_pitch_deg(quat_wxyz: np.ndarray) -> tuple[float, float]:
    w, x, y, z = [float(v) for v in quat_wxyz]
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sinp)
    return math.degrees(roll), math.degrees(pitch)


def summarize_segment_telemetry(
    *,
    err_xy: Sequence[float],
    err_yaw: Sequence[float],
    roll_deg: Sequence[float],
    pitch_deg: Sequence[float],
    foot_contacts: np.ndarray,
    moving_mask: Sequence[bool],
    stand_mask: Sequence[bool] | None = None,
    first_fail_time_s: float | None = None,
    failure_reason: str = "",
) -> dict[str, Any]:
    """Compute interpretable gait, posture, and tracking statistics for one segment."""
    exy = np.asarray(err_xy, dtype=np.float64)
    eyaw = np.asarray(err_yaw, dtype=np.float64)
    rolls = np.abs(np.asarray(roll_deg, dtype=np.float64))
    pitches = np.abs(np.asarray(pitch_deg, dtype=np.float64))
    contacts = np.asarray(foot_contacts, dtype=bool).reshape(-1, 4)
    moving = np.asarray(moving_mask, dtype=bool)

    moving_eval = moving if moving.any() else np.ones(len(exy), dtype=bool)
    diag_a = contacts[:, 0] & contacts[:, 3] & (~contacts[:, 1]) & (~contacts[:, 2])
    diag_b = contacts[:, 1] & contacts[:, 2] & (~contacts[:, 0]) & (~contacts[:, 3])
    moving_contacts = contacts[moving] if moving.any() else contacts
    diag_sync = float(((diag_a | diag_b)[moving]).mean()) if moving.any() else 0.0
    if moving_contacts.size:
        move_frac = {leg: round(float(moving_contacts[:, i].mean()), 4) for i, leg in enumerate(FOOT_NAMES)}
    else:
        move_frac = {leg: 0.0 for leg in FOOT_NAMES}

    stand_all4 = None
    if stand_mask is not None:
        sm = np.asarray(stand_mask, dtype=bool)
        if sm.any():
            stand_all4 = round(float(contacts[sm].all(axis=1).mean()), 4)

    return {
        "steps_recorded": int(len(exy)),
        "survived": failure_reason == "",
        "first_fail_time_s": round(float(first_fail_time_s), 3) if first_fail_time_s is not None else None,
        "failure_reason": failure_reason,
        "mean_err_xy": round(float(exy[moving_eval].mean()), 4) if exy.size else None,
        "mean_err_yaw": round(float(eyaw[moving_eval].mean()), 4) if eyaw.size else None,
        "roll_p95_deg": round(float(np.percentile(rolls, 95)), 2) if rolls.size else None,
        "pitch_p95_deg": round(float(np.percentile(pitches, 95)), 2) if pitches.size else None,
        "roll_max_deg": round(float(rolls.max()), 2) if rolls.size else None,
        "pitch_max_deg": round(float(pitches.max()), 2) if pitches.size else None,
        "foot_contact_frac": move_frac,
        "diagonal_trot_sync": round(diag_sync, 4),
        "stand_all4_contact_frac": stand_all4,
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.inference_mode()
def record_clip(
    clip: TerrainClipSpec,
    *,
    actor: Any,
    history_length: int,
    clip_actions: float | None,
    label: str,
    out_dir: Path,
    device: str,
    seed: int,
    width: int,
    height: int,
    fps: int,
    post_fail_s: float,
    saved_env_path: Path | None = None,
) -> dict[str, Any]:
    out_path = out_dir / clip.filename
    tmp_mp4 = out_dir / f".{clip.filename}.{os.getpid()}.tmp.mp4"
    tmp_mp4.unlink(missing_ok=True)

    cfg = build_clip_env_cfg(
        clip,
        history_length,
        seed=seed,
        width=width,
        height=height,
        saved_env_path=saved_env_path,
    )
    phase_func = cfg.observations["actor"].terms["phase"].func
    phase_mode = (
        "adaptive_gait_phase"
        if getattr(phase_func, "__name__", None) == "adaptive_gait_phase"
        else "fixed_default"
    )
    bank = filter_clip_bank(clip)
    bank_index = {entry["name"]: idx for idx, entry in enumerate(bank)}
    half_extent = float(cfg.scene.terrain.terrain_generator.size[0]) * 0.5 - 0.5
    render_stride = max(1, int(round((1.0 / STEP_DT) / max(1, int(fps)))))
    post_fail_steps = max(1, int(round(post_fail_s / STEP_DT)))
    title_frames = max(1, int(round(TITLE_CARD_SECONDS * fps)))
    font = _load_font(11)

    env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode="rgb_array")
    frames_written = 0
    segment_summaries: list[dict[str, Any]] = []
    try:
        robot = env.scene["robot"]
        feet = env.scene["feet"]
        thighs = env.scene["thigh"]
        terrain = env.scene.terrain
        command_term = env.command_manager.get_term("twist")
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
                        title=f"{clip.terrain_key} | {segment.seg_id}",
                        subtitle=segment.description,
                        font=_load_font(16),
                    )
                    for _ in range(title_frames):
                        writer.append_data(card)
                        frames_written += 1

                schedule = build_command_schedule(segment, step_dt=STEP_DT, device=device)
                n_steps = max(1, int(round(segment.duration_s / STEP_DT)))
                command_term.schedule = schedule.unsqueeze(0)
                command_term.active.fill_(True)

                if segment.is_flat:
                    terrain.terrain_types[:] = 0
                    terrain.terrain_levels[:] = 0
                    terrain.env_origins[:] = terrain.terrain_origins[0, 0]
                    offset_arr = np.zeros((1, 3), dtype=np.float32)
                else:
                    t_idx = bank_index[segment.terrain_name]
                    terrain.terrain_types[:] = t_idx
                    terrain.terrain_levels[:] = 0
                    terrain.env_origins[:] = terrain.terrain_origins[0, t_idx]
                    jitter = np.asarray([segment.xy_jitter], dtype=np.float32)
                    offset_arr = spawn_offsets(bank, np.array([t_idx], dtype=np.int64), jitter)

                env.benchmark_initial_offsets = torch.as_tensor(offset_arr, device=device)
                env.benchmark_initial_pitch = torch.zeros(1, device=device)

                values, _ = env.reset(seed=seed + seg_idx)
                obs = TensorDict(values, batch_size=[1])
                validate_observation(obs, history_length)
                if hasattr(actor, "reset"):
                    actor.reset()

                err_xy_hist: list[float] = []
                err_yaw_hist: list[float] = []
                roll_hist: list[float] = []
                pitch_hist: list[float] = []
                foot_hist: list[list[bool]] = []
                moving_mask: list[bool] = []
                stand_mask: list[bool] = []
                first_fail_t: float | None = None
                fail_reasons: list[str] = []
                post_fail_left: int | None = None

                for step in range(n_steps):
                    t_s = step * STEP_DT
                    cmd_t = command_term.command.clone()
                    if step in (0, int(round(SETTLE_SECONDS / STEP_DT))) and not segment.is_flat:
                        if not torch.equal(obs["actor"][:, -1, 6:9], cmd_t):
                            raise RuntimeError("Command/history alignment mismatch during video rollout")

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

                    quat = robot.data.root_link_quat_w[0].detach().cpu().numpy()
                    roll_deg, pitch_deg = _quat_to_roll_pitch_deg(quat)
                    z_rel = float((robot.data.root_link_pos_w[0, 2] - env.scene.env_origins[0, 2]).item())

                    foot_found = (feet.data.found > 0).reshape(1, 4)[0, foot_order].detach().cpu().tolist()
                    tilt = bool((robot.data.projected_gravity_b[0, 2] > -math.cos(math.radians(70.0))).item())
                    thigh_hit = bool(
                        (torch.linalg.vector_norm(thighs.data.force, dim=-1).reshape(1, -1).max(-1).values > 1.0)[0].item()
                    )
                    patch_exit = bool(
                        ((robot.data.root_link_pos_w[0, :2] - env.scene.env_origins[0, :2]).abs() > half_extent).any().item()
                    )

                    active_reasons = [
                        name
                        for name, hit in (
                            ("tilt", tilt),
                            ("thigh_contact", thigh_hit),
                            ("patch_exit", patch_exit),
                        )
                        if hit
                    ]
                    if active_reasons and first_fail_t is None:
                        first_fail_t = (step + 1) * STEP_DT
                        fail_reasons = active_reasons
                        post_fail_left = post_fail_steps

                    if first_fail_t is None:
                        phase_name = _phase_name_at(segment, t_s)
                        is_cmd_nonzero = bool((cmd_t.abs() > 1e-4).any().item())
                        err_xy_hist.append(exy)
                        err_yaw_hist.append(eyaw)
                        roll_hist.append(roll_deg)
                        pitch_hist.append(pitch_deg)
                        foot_hist.append([bool(x) for x in foot_found])
                        moving_mask.append(is_cmd_nonzero and phase_name != "settle")
                        stand_mask.append((not is_cmd_nonzero) and segment.is_flat)

                    if step % render_stride == 0 or (post_fail_left is not None and post_fail_left <= 1):
                        raw = env.render()
                        if raw is not None:
                            cvx, cvy, cwz = [float(x) for x in cmd_t[0].tolist()]
                            avx, avy = [float(x) for x in lin_vel_b[0].tolist()]
                            awz = float(ang_vel_b[0].item())
                            seg_tag = _phase_name_at(segment, t_s)
                            top_line = (
                                f"{label} | {clip.terrain_key}:{seg_tag} | t={t_s:4.1f}s | "
                                f"c({cvx:+.2f},{cvy:+.2f},{cwz:+.2f}) v({avx:+.2f},{avy:+.2f},{awz:+.2f}) | "
                                f"eXY={exy:.2f} eW={eyaw:.2f}"
                            )
                            bot_line = f"r={roll_deg:+5.1f}deg p={pitch_deg:+5.1f}deg z={z_rel:.2f}m"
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

                seg_summary = summarize_segment_telemetry(
                    err_xy=err_xy_hist,
                    err_yaw=err_yaw_hist,
                    roll_deg=roll_hist,
                    pitch_deg=pitch_hist,
                    foot_contacts=np.asarray(foot_hist, dtype=bool) if foot_hist else np.zeros((0, 4), dtype=bool),
                    moving_mask=moving_mask,
                    stand_mask=stand_mask if segment.is_flat else None,
                    first_fail_time_s=first_fail_t,
                    failure_reason=",".join(fail_reasons),
                )
                seg_summary.update(
                    seg_id=segment.seg_id,
                    description=segment.description,
                    terrain_name=segment.terrain_name,
                    xy_jitter=list(segment.xy_jitter),
                )
                segment_summaries.append(seg_summary)

        os.replace(tmp_mp4, out_path)
        return {
            "terrain_key": clip.terrain_key,
            "title": clip.title,
            "filename": clip.filename,
            "video_path": str(out_path),
            "sha256": _sha256_file(out_path),
            "size_mb": round(out_path.stat().st_size / (1024.0 * 1024.0), 3),
            "frames": frames_written,
            "fps": int(fps),
            "width": int(width),
            "height": int(height),
            "phase_mode": phase_mode,
            "all_segments_survived": all(s["survived"] for s in segment_summaries),
            "segments": segment_summaries,
        }
    finally:
        tmp_mp4.unlink(missing_ok=True)
        env.close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--label", default="Go2-HIM")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=20261010)
    p.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    p.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    p.add_argument("--fps", type=int, default=DEFAULT_FPS)
    p.add_argument("--post-fail-s", type=float, default=DEFAULT_POST_FAIL_S)
    p.add_argument(
        "--include-multispeed",
        action="store_true",
        default=False,
        help="Prepend 00_flat_multispeed.mp4 covering 0.45 / 0.80 / 1.50 m/s.",
    )
    p.add_argument(
        "--terrains",
        nargs="+",
        default=None,
        choices=[c.terrain_key for c in build_default_clip_specs()] + ["flat_multispeed"],
        help="Subset of terrain keys to record (default: all 5 terrains).",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_torch_backends()
    out_dir = args.output_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.checkpoint.expanduser().resolve()
    saved_env_path = ckpt_path.parent / "params" / "env.yaml"
    resolved_saved_env = saved_env_path if saved_env_path.is_file() else None
    actor, history_length, ckpt_info = load_policy(ckpt_path, args.device)

    all_clips = build_default_clip_specs()
    selected = list(
        all_clips if args.terrains is None else tuple(c for c in all_clips if c.terrain_key in set(args.terrains))
    )
    if args.include_multispeed and (args.terrains is None or "flat_multispeed" in set(args.terrains)):
        selected = [build_multispeed_flat_clip_spec(), *selected]
    elif args.terrains is not None and "flat_multispeed" in set(args.terrains):
        selected = [build_multispeed_flat_clip_spec(), *selected]

    clip_results = []
    for clip in selected:
        info = record_clip(
            clip,
            actor=actor,
            history_length=history_length,
            clip_actions=ckpt_info["clip_actions"],
            label=args.label,
            out_dir=out_dir,
            device=args.device,
            seed=int(args.seed),
            width=int(args.width),
            height=int(args.height),
            fps=int(args.fps),
            post_fail_s=float(args.post_fail_s),
            saved_env_path=resolved_saved_env,
        )
        clip_results.append(info)
        print(f"[VIDEO] {clip.terrain_key}: file={info['filename']} frames={info['frames']} "
              f"size={info['size_mb']:.3f}MB survived={info['all_segments_survived']}", flush=True)

    manifest = {
        "schema": VIDEO_PROTOCOL_VERSION,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "label": args.label,
        "phase_mode": clip_results[0]["phase_mode"] if clip_results else "fixed_default",
        "checkpoint": ckpt_info,
        "seed": int(args.seed),
        "width": int(args.width),
        "height": int(args.height),
        "fps": int(args.fps),
        "all_terrains_survived": all(c["all_segments_survived"] for c in clip_results),
        "clips": clip_results,
    }
    manifest_path = out_dir / "video_manifest.json"
    tmp_json = out_dir / f".video_manifest.{os.getpid()}.tmp.json"
    tmp_json.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    os.replace(tmp_json, manifest_path)
    print(f"VIDEO_RECORD_OK {manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
