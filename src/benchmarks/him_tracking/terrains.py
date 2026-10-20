"""Paper level severity with mjlab's existing procedural terrain algorithms."""

from dataclasses import dataclass
from functools import lru_cache
import json
import math

import mujoco
import numpy as np

from mjlab.terrains import (
  BoxInvertedPyramidStairsTerrainCfg, BoxPyramidStairsTerrainCfg,
  HfDiscreteObstaclesTerrainCfg, HfPyramidSlopedTerrainCfg, HfRandomUniformTerrainCfg,
)
from mjlab.terrains.terrain_generator import SubTerrainCfg

from .protocol import PATCH_SIZE, SPAWN_XY


@dataclass(kw_only=True)
class TrackingTerrainCfg(SubTerrainCfg):
  parameters: dict

  def function(self, difficulty, spec, rng):
    del difficulty, rng
    p = self.parameters
    rng = np.random.default_rng(p["seed"])
    common = {"size": self.size, "platform_width": 3.}
    if p["kind"] in ("slopes", "rough_slopes"):
      gradient = math.tan(math.radians(p["slope_degrees"]))
      native = HfPyramidSlopedTerrainCfg(
        **common, slope_range=(gradient, gradient), inverted=p["sign"] < 0)
      output = native.function(0., spec, rng)
      if p["kind"] == "rough_slopes":
        # Compose native slope and native quantized/interpolated height noise.
        noise_spec = mujoco.MjSpec()
        noise_spec.worldbody.add_body(name="terrain")
        amplitude = p["roughness_amplitude_m"]
        noise = HfRandomUniformTerrainCfg(
          size=self.size, noise_range=(-amplitude, amplitude), downsampled_scale=.2)
        noise_output = noise.function(0., noise_spec, rng)
        surface, perturbation = output.geometries[0], noise_output.geometries[0]
        field, other = surface.hfield, perturbation.hfield
        shape = (field.nrow, field.ncol)
        if shape != (other.nrow, other.ncol):
          raise ValueError("Native roughness and slope grids differ")
        heights = (np.asarray(field.userdata).reshape(shape)*field.size[2]+surface.geom.pos[2]
                   + np.asarray(other.userdata).reshape(shape)*other.size[2]+perturbation.geom.pos[2])
        low, high = float(heights.min()), float(heights.max())
        field.size = [self.size[0]/2, self.size[1]/2, high-low, .3]
        field.userdata = ((heights-low)/(high-low)).astype(np.float32).ravel().tolist()
        surface.geom.pos[2] = low
        center = np.array(shape)//2
        output.origin[2] = float(heights[center[0]-4:center[0]+5, center[1]-4:center[1]+5].max())
      return output
    if p["kind"] == "stairs":
      cls = BoxPyramidStairsTerrainCfg if p["sign"] > 0 else BoxInvertedPyramidStairsTerrainCfg
      return cls(**common, step_height_range=(p["step_height_m"], p["step_height_m"]),
                 step_width=.30).function(0., spec, rng)
    if p["kind"] == "discrete_obstacles":
      height = p["obstacle_height_m"]
      return HfDiscreteObstaclesTerrainCfg(
        **common, obstacle_width_range=(1., 2.), obstacle_height_range=(height, height),
        num_obstacles=round(20*self.size[0]*self.size[1]/100),
      ).function(0., spec, rng)
    raise ValueError(f"Unknown terrain: {p['kind']}")


def make_environment_cfg(bank, num_envs, history_length, seed):
  from src.benchmarks.blind_loco.environment import make_environment_cfg as make_sensor_environment
  cfg = make_sensor_environment((), num_envs, history_length, seed)
  cfg.scene.terrain.terrain_generator.sub_terrains = {
    p["name"]: TrackingTerrainCfg(parameters=p, size=(PATCH_SIZE, PATCH_SIZE)) for p in bank}
  cfg.scene.terrain.terrain_generator.size = (PATCH_SIZE, PATCH_SIZE)
  return cfg


@lru_cache(maxsize=64)
def _terrain_probe(parameters_json):
  spec = mujoco.MjSpec()
  spec.worldbody.add_body(name="terrain")
  output = TrackingTerrainCfg(parameters=json.loads(parameters_json), size=(PATCH_SIZE, PATCH_SIZE)).function(
    0., spec, np.random.default_rng(0))
  model = spec.compile()
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)
  return model, data, output.origin


def spawn_offsets(bank, types, xy_jitter):
  """Place nominal robots on the specified test surface using compiled geometry."""
  result = np.zeros((len(types), 3), dtype=np.float32)
  result[:, :2] = xy_jitter + np.asarray(SPAWN_XY)
  downward = np.array([0., 0., -1.])
  probe_id = np.array([-1], dtype=np.int32)
  footprint = [(x, y) for x in (-.35, 0., .35) for y in (-.20, 0., .20)]
  for terrain_index in np.unique(types):
    model, data, origin = _terrain_probe(json.dumps(bank[terrain_index], sort_keys=True))
    ray_z = float(origin[2])+10.
    for index in np.flatnonzero(types == terrain_index):
      heights = []
      for dx, dy in footprint:
        point = np.array([origin[0]+result[index, 0]+dx, origin[1]+result[index, 1]+dy, ray_z])
        distance = mujoco.mj_ray(model, data, point, downward, None, 1, -1, probe_id)
        if distance < 0:
          raise ValueError("Initial footprint misses its assigned terrain")
        heights.append(ray_z-distance)
      result[index, 2] = max(heights)-origin[2]
  return result
