"""Pure-CPU unit tests for the GB 50352-2019 staircase evaluation and spin demo."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(REPO_ROOT))

from src.mujoco_warp_runtime import configure_runtime

configure_runtime()

import numpy as np
import pytest
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.os import dump_yaml

from scripts.eval_gb_stairs_demo import (
  GB_STAIR_BY_KEY,
  GB_STAIR_SPECS,
  _compile_gb_probe,
  build_gb_clip_specs,
  build_gb_env_cfg,
  compute_gb_spawn_offsets,
  parse_args,
)
from src.assets.robots.unitree_go2.go2_constants import LEG_SELF_COLLISION
from src.tasks.velocity.config.go2.env_cfgs import HIMloco_Go2_env_cfg
from src.tasks.velocity.mdp import observations as vel_obs


def test_gb_stair_specs_formula_and_geometry_compilation() -> None:
  assert len(GB_STAIR_SPECS) == 3
  for spec in GB_STAIR_SPECS:
    sum_2h_b_mm = (2.0 * spec.step_height_m + spec.step_width_m) * 1000.0
    assert 600.0 <= sum_2h_b_mm <= 620.0
    for sign in (-1, 1):
      model, _, origin = _compile_gb_probe(spec, sign)
      assert model.ngeom > 10
      assert np.isfinite(origin).all()

  signs = np.array([-1, -1, 1, 1], dtype=np.int64)
  rng = np.random.default_rng(20261010)
  xy_jitter = rng.uniform(-0.30, 0.30, size=(4, 2)).astype(np.float32)
  for spec in GB_STAIR_SPECS:
    offsets, spans = compute_gb_spawn_offsets(spec, signs, xy_jitter)
    assert offsets.shape == (4, 3)
    assert np.isfinite(offsets).all()
    assert float(spans.min()) >= 0.9 * spec.step_height_m
  assert not torch.cuda.is_initialized()


def test_build_gb_env_cfg_phase_sensors_and_clip_specs(tmp_path: Path) -> None:
  saved_cfg = HIMloco_Go2_env_cfg(reward_profile="clean_base_v1")
  yaml_path = tmp_path / "env.yaml"
  dump_yaml(yaml_path, asdict(saved_cfg))

  cfg, phase_mode = build_gb_env_cfg(
    GB_STAIR_BY_KEY["gb_16x30"],
    num_envs=4,
    history_length=24,
    seed=20261010,
    saved_env_path=yaml_path,
  )
  assert phase_mode == "adaptive_gait_phase"
  assert cfg.observations["actor"].terms["phase"].func is vel_obs.adaptive_gait_phase
  assert cfg.scene.entities["robot"].collisions == (LEG_SELF_COLLISION,)
  expected_sensors = {
    "feet",
    "leg_self_contact",
    "body_ground_touch",
    "hip_ground_touch",
    "thigh_ground_touch",
    "calf_ground_touch",
  }
  assert expected_sensors <= {s.name for s in (cfg.scene.sensors or ())}

  clips = build_gb_clip_specs()
  assert [c.filename for c in clips] == [
    "01_gb_15x30_pure_yaw_spin.mp4",
    "02_gb_16x30_pure_yaw_spin.mp4",
    "03_gb_17.5x26_pure_yaw_spin.mp4",
    "04_gb_16x30_up_and_down.mp4",
  ]
  for clip in clips[:3]:
    phases = clip.segments[0].phases
    assert any(p.command[0] == 0.0 and p.command[1] == 0.0 and p.command[2] > 0.0 for p in phases)
    assert any(p.command[0] == 0.0 and p.command[1] == 0.0 and p.command[2] < 0.0 for p in phases)

  args = parse_args(
    [
      "--checkpoint", "a.pt",
      "--output-dir", str(tmp_path),
      "--batch-envs", "64",
      "--seed", "42",
      "--device", "cpu",
      "--preflight",
    ]
  )
  assert args.batch_envs == 64
  assert args.seed == 42
  assert args.device == "cpu"
  assert args.preflight is True

  # CPU env spawn & step smoke check on GB 16x30 stairs
  env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
  try:
    signs = np.array([-1, -1, 1, 1], dtype=np.int64)
    offsets, _ = compute_gb_spawn_offsets(
      GB_STAIR_BY_KEY["gb_16x30"], signs, np.zeros((4, 2), dtype=np.float32)
    )
    terrain = env.scene.terrain
    terrain_types = np.where(signs < 0, 0, 1)
    terrain.terrain_types[:] = torch.as_tensor(terrain_types)
    terrain.terrain_levels[:] = 0
    terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
    env.benchmark_initial_offsets = torch.as_tensor(offsets)
    env.benchmark_initial_pitch = torch.zeros(4)
    obs, _ = env.reset(seed=42)
    assert torch.isfinite(obs["actor"]).all()
    for _ in range(3):
      obs, _, _, _, _ = env.step(torch.zeros((4, 12)))
      assert torch.isfinite(obs["actor"]).all()
  finally:
    env.close()
  assert not torch.cuda.is_initialized()
