"""Pure-CPU unit tests for Stage 3A takeover video recorder and standalone CLI imports."""

from __future__ import annotations

from src.mujoco_warp_runtime import configure_runtime

configure_runtime()

from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from scripts.record_parkour_takeover_video import (
  DEFAULT_HEIGHT,
  DEFAULT_WIDTH,
  build_parkour_video_env_cfg,
  composite_parkour_hud,
  mode_label,
  record_parkour_takeover_video,
  render_title_card,
)
from src.experiment_control.blind_training import validate_blind_actor_config
from src.tasks.blind_parkour.env_cfgs import (
  unitree_go2_blind_command_jump_env_cfg,
  unitree_go2_blind_crawl_env_cfg,
  unitree_go2_blind_drop_recovery_env_cfg,
  unitree_go2_blind_fall_recovery_env_cfg,
  unitree_go2_blind_platform_climb_env_cfg,
)
from src.tasks.blind_parkour.takeover import (
  CrawlTakeoverControllerConfig,
  DropTakeoverControllerConfig,
  FallRecoveryTakeoverControllerConfig,
  JumpTakeoverControllerConfig,
  MODE_BLENDING,
  MODE_CLIMB,
  MODE_CRAWL,
  MODE_JUMP,
  MODE_RECOVER,
  MODE_SKILL0_ACTIVE,
  TakeoverControllerConfig,
)
from tests.test_blind_platform_climb import _resolve_7_0_ckpt


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_mode_label_mapping() -> None:
  assert TakeoverControllerConfig().confirm_min_loaded_feet == 2
  assert DropTakeoverControllerConfig().confirm_min_loaded_feet == 2
  assert JumpTakeoverControllerConfig().confirm_min_loaded_feet == 2
  assert CrawlTakeoverControllerConfig().confirm_min_loaded_feet == 2
  assert FallRecoveryTakeoverControllerConfig().confirm_min_loaded_feet == 2
  assert mode_label("skill1", MODE_CLIMB) == "SKILL#1:CLIMB"
  assert mode_label("skill1", MODE_BLENDING) == "HANDOVER:BLEND"
  assert mode_label("skill1", MODE_SKILL0_ACTIVE) == "SKILL#0:ACTIVE"
  assert mode_label("skill2", MODE_CLIMB) == "SKILL#2:DROP"
  assert mode_label("skill2", MODE_BLENDING) == "HANDOVER:BLEND"
  assert mode_label("skill2", MODE_SKILL0_ACTIVE) == "SKILL#0:ACTIVE"
  assert mode_label("skill3", MODE_JUMP) == "SKILL#3:JUMP"
  assert mode_label("skill3", MODE_BLENDING) == "HANDOVER:BLEND"
  assert mode_label("skill3", MODE_SKILL0_ACTIVE) == "SKILL#0:ACTIVE"
  assert mode_label("skill4", MODE_CRAWL) == "SKILL#4:CRAWL"
  assert mode_label("skill4", MODE_BLENDING) == "HANDOVER:BLEND"
  assert mode_label("skill4", MODE_SKILL0_ACTIVE) == "SKILL#0:ACTIVE"
  assert mode_label("skill5", MODE_RECOVER) == "SKILL#5:RECOVER"
  assert mode_label("skill5", MODE_BLENDING) == "HANDOVER:BLEND"
  assert mode_label("skill5", MODE_SKILL0_ACTIVE) == "SKILL#0:ACTIVE"
  with pytest.raises(ValueError, match="Unsupported skill"):
    mode_label("skill99", 0)
  assert not torch.cuda.is_initialized()


def test_composite_parkour_hud_and_title_card_shapes() -> None:
  blank = np.full((DEFAULT_HEIGHT, DEFAULT_WIDTH, 3), 120, dtype=np.uint8)
  rendered = []
  for mode_code, failed in (
    (MODE_CLIMB, False),
    (MODE_BLENDING, False),
    (MODE_SKILL0_ACTIVE, False),
    (MODE_SKILL0_ACTIVE, True),
  ):
    frame = composite_parkour_hud(
      blank,
      top_text=f"skill1 | +0.30m | t=1.2s",
      bottom_text="x=2.40m r=+1.0deg p=-2.0deg",
      foot_contacts=[True, False, True, False],
      mode_badge=mode_label("skill1", mode_code),
      mode_code=mode_code,
      failed=failed,
    )
    assert frame.shape == (DEFAULT_HEIGHT, DEFAULT_WIDTH, 3)
    assert frame.dtype == np.uint8
    assert not np.array_equal(frame[:28], blank[:28])
    assert not np.array_equal(frame[-30:], blank[-30:])
    rendered.append(frame)

  # Different mode/failure states alter the bottom HUD badge pixels cleanly.
  assert not np.array_equal(rendered[0][-28:], rendered[1][-28:])
  assert not np.array_equal(rendered[2][-28:], rendered[3][-28:])

  card = render_title_card(
    DEFAULT_WIDTH,
    DEFAULT_HEIGHT,
    title="skill1_climb_v1@500 | SKILL1 climb +0.30m",
    subtitle="100% proprioceptive SKILL#1:CLIMB -> Skill #0 <= 0.2s handover",
  )
  assert card.shape == (DEFAULT_HEIGHT, DEFAULT_WIDTH, 3)
  assert card.dtype == np.uint8
  assert int(card.max()) > 50
  assert not torch.cuda.is_initialized()


def test_build_parkour_video_env_cfg_for_all_skills() -> None:
  for skill, heights, term_key in (
    ("skill1", [0.25, 0.30], "climb_completed"),
    ("skill2", [0.35, 0.50], "drop_completed"),
    ("skill3", [0.40, 0.60], "jump_completed"),
    ("skill4", [0.30, 0.26], "crawl_completed"),
    ("skill5", [90.0, 180.0], "recovery_completed"),
  ):
    cfg = build_parkour_video_env_cfg(
      skill,
      heights,
      seed=42,
      width=DEFAULT_WIDTH,
      height=DEFAULT_HEIGHT,
      azimuth=115.0,
    )
    assert cfg.scene.num_envs == 1
    assert cfg.viewer.width == DEFAULT_WIDTH
    assert cfg.viewer.height == DEFAULT_HEIGHT
    assert cfg.viewer.azimuth == pytest.approx(115.0)
    assert cfg.observations["actor"].history_length == 24
    assert "randomize_terrain" not in cfg.events
    assert "push_robot" not in cfg.events
    assert cfg.terminations[term_key].params["runout_hold_s"] >= 5.0
    if skill == "skill4":
      assert cfg.episode_length_s >= 14.5
    elif skill == "skill5":
      assert cfg.episode_length_s >= 13.0
    validate_blind_actor_config(cfg)
  train_climb = unitree_go2_blind_platform_climb_env_cfg(play=False, eval_heights_m=None)
  train_drop = unitree_go2_blind_drop_recovery_env_cfg(play=False, eval_heights_m=None)
  train_jump = unitree_go2_blind_command_jump_env_cfg(play=False, eval_widths_m=None)
  train_crawl = unitree_go2_blind_crawl_env_cfg(play=False, eval_clearances_m=None)
  train_fall = unitree_go2_blind_fall_recovery_env_cfg(play=False, eval_roll_deg=None)
  assert train_climb.terminations["climb_completed"].params["runout_hold_s"] == pytest.approx(1.50)
  assert train_drop.terminations["drop_completed"].params["runout_hold_s"] == pytest.approx(1.50)
  assert train_jump.terminations["jump_completed"].params["runout_hold_s"] == pytest.approx(1.50)
  assert train_crawl.terminations["crawl_completed"].params["runout_hold_s"] == pytest.approx(1.50)
  assert train_fall.terminations["recovery_completed"].params["runout_hold_s"] == pytest.approx(1.50)
  assert not torch.cuda.is_initialized()


def test_record_parkour_takeover_video_cpu_preflight_all_skills() -> None:
  ckpt = _resolve_7_0_ckpt()
  if not ckpt.is_file():
    pytest.skip(f"Missing staging checkpoint at {ckpt}")

  for skill, heights in (
    ("skill1", [0.25, 0.30]),
    ("skill2", [0.35, 0.50]),
    ("skill3", [0.40, 0.60]),
    ("skill4", [0.30, 0.26]),
    ("skill5", [90.0, 180.0]),
  ):
    res = record_parkour_takeover_video(
      skill=skill,
      skill0_checkpoint=ckpt,
      expert_checkpoint=ckpt,
      heights_m=heights,
      device="cpu",
      preflight=True,
    )
    assert res["preflight"] is True
    assert res["skill"] == skill
    assert res["frames_written"] == 0
    assert len(res["raycast_checks"]) == 2
    assert len(res["segments"]) == 2
    assert res["summary"]["total"] == 2
    for seg in res["segments"]:
      assert seg["steps_recorded"] == 25
      assert "handover_delay_s" in seg
      assert "failure_reason" in seg
  assert not torch.cuda.is_initialized()


def test_standalone_stage3a_clis_exit_zero_without_pythonpath() -> None:
  clean_env = {"PATH": subprocess.os.environ.get("PATH", ""), "CUDA_VISIBLE_DEVICES": ""}
  for script_rel in (
    "scripts/eval_skill1_takeover.py",
    "scripts/eval_skill2_takeover.py",
    "scripts/eval_skill3_takeover.py",
    "scripts/eval_skill4_takeover.py",
    "scripts/eval_skill5_takeover.py",
    "scripts/record_parkour_takeover_video.py",
  ):
    proc = subprocess.run(
      [sys.executable, script_rel, "--help"],
      cwd=str(REPO_ROOT),
      env=clean_env,
      capture_output=True,
      text=True,
      check=False,
    )
    assert proc.returncode == 0, f"{script_rel} failed: {proc.stderr}"
