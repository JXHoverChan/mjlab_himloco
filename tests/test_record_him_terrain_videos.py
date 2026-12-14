"""CPU-only unit tests for scripts.record_him_terrain_videos (zero CUDA, frozen benchmarks intact)."""
from __future__ import annotations

import numpy as np
import torch

from scripts.record_him_terrain_videos import (
    DEFAULT_HEIGHT,
    DEFAULT_WIDTH,
    build_clip_env_cfg,
    build_command_schedule,
    build_default_clip_specs,
    composite_hud,
    filter_clip_bank,
    render_title_card,
    summarize_segment_telemetry,
)
from src.benchmarks.him_tracking.protocol import STEP_DT, terrain_bank
from src.benchmarks.him_tracking.terrains import spawn_offsets


def test_default_clip_specs_cover_all_five_terrains_and_valid_bank_names():
    clips = build_default_clip_specs()
    assert [c.terrain_key for c in clips] == [
        "flat",
        "slopes",
        "rough_slopes",
        "stairs",
        "discrete_obstacles",
    ]
    assert [c.filename for c in clips] == [
        "01_flat_gait.mp4",
        "02_slopes.mp4",
        "03_rough_slopes.mp4",
        "04_stairs.mp4",
        "05_discrete_obstacles.mp4",
    ]
    for clip in clips:
        assert len(clip.segments) >= 1
        if clip.terrain_key != "flat":
            full_names = {entry["name"] for entry in terrain_bank(clip.terrain_key)}
            filtered = filter_clip_bank(clip)
            filtered_names = [entry["name"] for entry in filtered]
            assert len(filtered_names) == len(set(filtered_names)) >= 1
            for seg in clip.segments:
                assert seg.terrain_name in full_names
                assert seg.terrain_name in filtered_names
    assert not torch.cuda.is_initialized()


def test_spawn_offsets_succeed_for_all_tracking_segments_including_backward_stairs():
    clips = {c.terrain_key: c for c in build_default_clip_specs()}
    for key in ("slopes", "rough_slopes", "stairs", "discrete_obstacles"):
        clip = clips[key]
        filtered = filter_clip_bank(clip)
        idx_map = {entry["name"]: i for i, entry in enumerate(filtered)}
        for seg in clip.segments:
            t_idx = idx_map[seg.terrain_name]
            jitter = np.asarray([seg.xy_jitter], dtype=np.float32)
            offsets = spawn_offsets(filtered, np.array([t_idx], dtype=np.int64), jitter)
            assert offsets.shape == (1, 3)
            assert np.isfinite(offsets).all()
            expected_xy = np.array([4.0 + seg.xy_jitter[0], seg.xy_jitter[1]], dtype=np.float32)
            np.testing.assert_allclose(offsets[0, :2], expected_xy, atol=1e-5)
    assert not torch.cuda.is_initialized()


def test_command_schedules_flat_five_phases_and_tracking_settle():
    clips = {c.terrain_key: c for c in build_default_clip_specs()}
    flat_seg = clips["flat"].segments[0]
    flat_sched = build_command_schedule(flat_seg, step_dt=STEP_DT, device="cpu")
    assert flat_sched.shape == (601, 3)
    # 5 phases: 0-2s stand, 2-5s fwd, 5-7.5s bwd, 7.5-10s lat, 10-12s yaw
    torch.testing.assert_close(flat_sched[0], torch.tensor([0.0, 0.0, 0.0]))
    torch.testing.assert_close(flat_sched[99], torch.tensor([0.0, 0.0, 0.0]))
    torch.testing.assert_close(flat_sched[100], torch.tensor([0.80, 0.0, 0.0]))
    torch.testing.assert_close(flat_sched[250], torch.tensor([-0.60, 0.0, 0.0]))
    torch.testing.assert_close(flat_sched[375], torch.tensor([0.0, 0.60, 0.0]))
    torch.testing.assert_close(flat_sched[500], torch.tensor([0.0, 0.0, 1.00]))
    torch.testing.assert_close(flat_sched[600], torch.tensor([0.0, 0.0, 1.00]))

    for key in ("slopes", "rough_slopes", "stairs", "discrete_obstacles"):
        for seg in clips[key].segments:
            sched = build_command_schedule(seg, step_dt=STEP_DT, device="cpu")
            assert sched.shape == (301, 3)
            # First 1.0s (50 steps) settle at zero
            torch.testing.assert_close(sched[:50], torch.zeros((50, 3)))
            assert float(sched[50:].abs().max()) > 0.0
    assert not torch.cuda.is_initialized()


def test_build_clip_env_cfg_flat_and_all_tracking_terrains():
    for clip in build_default_clip_specs():
        cfg = build_clip_env_cfg(clip, history_length=24, seed=20261010)
        assert cfg.scene.num_envs == 1
        assert cfg.observations["actor"].history_length == 24
        assert cfg.viewer.entity_name == "robot"
        assert cfg.viewer.body_name == "base_link"
        assert cfg.viewer.width == DEFAULT_WIDTH
        assert cfg.viewer.height == DEFAULT_HEIGHT
        sub_names = list(cfg.scene.terrain.terrain_generator.sub_terrains.keys())
        if clip.terrain_key == "flat":
            assert sub_names == ["flat"]
        else:
            expected = [e["name"] for e in filter_clip_bank(clip)]
            assert sub_names == expected
    assert not torch.cuda.is_initialized()


def test_composite_hud_and_title_card_shapes_and_overlay():
    blank = np.full((DEFAULT_HEIGHT, DEFAULT_WIDTH, 3), 120, dtype=np.uint8)
    hud_ok = composite_hud(
        blank,
        top_text="6.11 | flat:forward | t=3.0s | cmd=(+0.80,+0.00,+0.00)",
        bottom_text="roll=+1.2deg pitch=-0.5deg z=0.33m",
        foot_contacts=[True, False, False, True],
        status_badge="OK",
        failed=False,
    )
    assert hud_ok.shape == (DEFAULT_HEIGHT, DEFAULT_WIDTH, 3)
    assert hud_ok.dtype == np.uint8
    assert not np.array_equal(hud_ok[:28], blank[:28])
    assert not np.array_equal(hud_ok[-30:], blank[-30:])

    hud_fail = composite_hud(
        blank,
        top_text="6.11 | stairs_B | t=2.4s",
        bottom_text="roll=+12.0deg pitch=+18.0deg z=0.22m",
        foot_contacts=[False, False, False, False],
        status_badge="FAIL:thigh_contact",
        failed=True,
    )
    assert hud_fail.shape == (DEFAULT_HEIGHT, DEFAULT_WIDTH, 3)
    assert not np.array_equal(hud_fail[-30:], hud_ok[-30:])

    card = render_title_card(
        DEFAULT_WIDTH,
        DEFAULT_HEIGHT,
        title="stairs | stairs_B_back_oblique_up",
        subtitle="L4 stairs s-1 spawn (-4,0) back/oblique up",
    )
    assert card.shape == (DEFAULT_HEIGHT, DEFAULT_WIDTH, 3)
    assert card.dtype == np.uint8
    assert int(card.max()) > 50
    assert not torch.cuda.is_initialized()


def test_summarize_segment_telemetry_gait_and_posture_metrics():
    # 10 steps: 4 stand all-4 contact, 6 moving alternating diagonal trot
    err_xy = [0.0] * 4 + [0.05] * 6
    err_yaw = [0.0] * 4 + [0.02] * 6
    roll_deg = [1.0, -1.0, 2.0, -2.0, 3.0, -3.0, 4.0, -4.0, 2.0, -5.0]
    pitch_deg = [0.5] * 10
    contacts = np.array(
        [[True, True, True, True]] * 4
        + [
            [True, False, False, True],   # FR + RL
            [False, True, True, False],   # FL + RR
            [True, False, False, True],
            [False, True, True, False],
            [True, False, False, True],
            [False, True, True, False],
        ],
        dtype=bool,
    )
    moving = [False] * 4 + [True] * 6
    stand = [True] * 4 + [False] * 6
    summary = summarize_segment_telemetry(
        err_xy=err_xy,
        err_yaw=err_yaw,
        roll_deg=roll_deg,
        pitch_deg=pitch_deg,
        foot_contacts=contacts,
        moving_mask=moving,
        stand_mask=stand,
    )
    assert summary["survived"] is True
    assert summary["first_fail_time_s"] is None
    assert summary["mean_err_xy"] == 0.05
    assert summary["mean_err_yaw"] == 0.02
    assert summary["roll_max_deg"] == 5.0
    assert summary["diagonal_trot_sync"] == 1.0
    assert summary["stand_all4_contact_frac"] == 1.0
    assert summary["foot_contact_frac"] == {"FR": 0.5, "FL": 0.5, "RR": 0.5, "RL": 0.5}
    assert not torch.cuda.is_initialized()
