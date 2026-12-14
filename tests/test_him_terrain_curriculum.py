"""The current HIM terrain ranges, separate from historical evaluation banks."""

import math
from dataclasses import replace

import mujoco
import numpy as np

import pytest

from src.tasks.velocity.config.go2.env_cfgs import (
  HIMloco_Go2_env_cfg,
  unitree_go2_rough_env_cfg,
)


@pytest.mark.parametrize("play", [False, True])
def test_him_stair_range_and_slope_endpoints(play):
  cfg = HIMloco_Go2_env_cfg(play=play)
  generator = cfg.scene.terrain.terrain_generator
  for name in ("pyramid_stairs", "pyramid_stairs_inv"):
    assert generator.sub_terrains[name].step_height_range == (0.0, 0.25)
  for name in ("hf_pyramid_slope", "hf_pyramid_slope_inv"):
    slope = generator.sub_terrains[name]
    assert slope.slope_range[0] == 0.0
    assert math.degrees(math.atan(slope.slope_range[1])) == pytest.approx(40.0)
  assert generator.num_rows == (5 if play else 10)
  assert cfg.scene.terrain.max_init_terrain_level == 10


@pytest.mark.parametrize("name", ["pyramid_stairs", "pyramid_stairs_inv"])
@pytest.mark.parametrize("level,expected_height", [(0, 0.0), (5, 0.1388888888888889), (9, 0.25)])
def test_generated_stair_risers_follow_current_height_schedule(name, level, expected_height):
  cfg = HIMloco_Go2_env_cfg()
  generator = cfg.scene.terrain.terrain_generator
  terrain = generator.sub_terrains[name]
  spec = mujoco.MjSpec()
  spec.worldbody.add_body(name="terrain")
  terrain.function(level / (generator.num_rows - 1), spec, np.random.default_rng(0))
  model = spec.compile()
  tops = np.unique(np.round(model.geom_pos[:, 2] + model.geom_size[:, 2], 9))
  if expected_height == 0.0:
    # Native box terrains use micrometer-thick solids for the zero-height case.
    assert np.ptp(tops) < 1e-5
  else:
    assert len(tops) > 2
    np.testing.assert_allclose(np.diff(tops), expected_height, atol=1e-8, rtol=0)


@pytest.mark.parametrize("name", ["hf_pyramid_slope", "hf_pyramid_slope_inv"])
def test_both_generated_slope_variants_are_shallower_than_historical_45_degrees(name):
  terrain = HIMloco_Go2_env_cfg().scene.terrain.terrain_generator.sub_terrains[name]
  old_terrain = replace(terrain, slope_range=(0.0, 1.0))

  def height_span(terrain_cfg):
    spec = mujoco.MjSpec()
    spec.worldbody.add_body(name="terrain")
    terrain_cfg.function(1.0, spec, np.random.default_rng(0))
    model = spec.compile()
    assert np.isfinite(model.hfield_data).all()
    return model.hfield_size[0, 2]

  assert 0 < height_span(terrain) < height_span(old_terrain)


def test_him_range_adjustment_does_not_mutate_the_base_rough_preset():
  for play in (False, True):
    HIMloco_Go2_env_cfg(play=play)
  terrain = unitree_go2_rough_env_cfg().scene.terrain.terrain_generator.sub_terrains
  for name in ("pyramid_stairs", "pyramid_stairs_inv"):
    assert terrain[name].step_height_range == (0.0, 0.1)
  for name in ("hf_pyramid_slope", "hf_pyramid_slope_inv"):
    assert terrain[name].slope_range == (0.0, 1.0)


def test_terrain_promotion_gates_are_not_relaxed_by_changing_physical_difficulty():
  cfg = HIMloco_Go2_env_cfg()
  assert cfg.curriculum["terrain_levels"].params == {
    "command_name": "twist",
    "command_activity_threshold": 0.1,
    "terrain_down_distance_ratio": 0.5,
    "linear_error_up_threshold": 0.75,
    "linear_error_down_threshold": 1.10,
    "yaw_error_up_threshold": 0.20,
    "yaw_error_down_threshold": 0.35,
  }
