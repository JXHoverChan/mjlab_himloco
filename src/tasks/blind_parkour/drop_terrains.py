"""Procedural blind drop-down recovery terrains for Stage 3A Skill #2.

Each sub-terrain patch spawns Go2 atop an elevated solid launch deck
(``z = +drop_height_m``) followed by a vertical drop edge at ``x = edge_x`` onto
a solid lower landing slab (``z = 0.0``). Randomized edge distance forces true
proprioceptive unweighting/free-fall detection rather than step counting.
"""

from __future__ import annotations

from dataclasses import dataclass
import itertools
from typing import Sequence

import mujoco
import numpy as np
import torch

from mjlab.terrains.terrain_generator import (
  SubTerrainCfg,
  TerrainGeneratorCfg,
  TerrainGeometry,
  TerrainOutput,
)

from .terrains import DEFAULT_PATCH_SIZE, DEFAULT_SLAB_DEPTH_M, DEFAULT_SPAWN_X_M

DROP_LAUNCH_GEOM_PREFIX: str = "bd_launch_"
DROP_LANDING_GEOM_PREFIX: str = "bd_land_"
DROP_SIDE_GEOM_PREFIX: str = "bd_side_"

_DROP_PATCH_UID_COUNTER = itertools.count(0)


def drop_height_for_difficulty(
  difficulty: float,
  *,
  min_height_m: float = 0.12,
  max_height_m: float = 0.50,
  target_band_start: float = 0.65,
  target_band_low_m: float = 0.35,
) -> float:
  """Map curriculum difficulty ``[0, 1]`` to drop height in meters.

  Ramps monotonically from ``min_height_m`` to ``target_band_low_m`` over
  ``difficulty in [0, target_band_start]``, then refines the Stage 3A target
  band ``[0.35, 0.50] m`` over ``[target_band_start, 1.0]``.
  """
  if max_height_m < min_height_m:
    raise ValueError(f"max_height_m ({max_height_m}) < min_height_m ({min_height_m})")
  if abs(max_height_m - min_height_m) <= 1e-8:
    return float(min_height_m)

  d = float(np.clip(difficulty, 0.0, 1.0))
  band_low = float(np.clip(target_band_low_m, min_height_m, max_height_m))
  split = float(np.clip(target_band_start, 0.05, 0.95))

  if d <= split:
    frac = d / split
    return float(min_height_m + frac * (band_low - min_height_m))
  frac = (d - split) / (1.0 - split)
  return float(band_low + frac * (max_height_m - band_low))


@dataclass
class DropCatalog:
  """Compiled MuJoCo drop geometry catalog indexed by ``(terrain_level, terrain_type)``."""

  edge_x_rel: torch.Tensor
  drop_height: torch.Tensor
  landing_z_rel: torch.Tensor
  landing_end_x_rel: torch.Tensor
  landing_half_y: torch.Tensor


@dataclass
class BlindDropRecoveryTerrainCfg(SubTerrainCfg):
  """Elevated launch deck dropping down onto a solid landing runout slab."""

  min_height_m: float = 0.12
  max_height_m: float = 0.50
  target_band_start: float = 0.65
  target_band_low_m: float = 0.35
  height_jitter_m: float = 0.015
  spawn_x_m: float = DEFAULT_SPAWN_X_M
  approach_length_m: float = 3.8
  edge_x_jitter_m: float = 0.55
  deck_width_m: float = 2.6
  slab_depth_m: float = DEFAULT_SLAB_DEPTH_M

  def _sample_height(self, difficulty: float, rng: np.random.Generator) -> float:
    base_h = drop_height_for_difficulty(
      difficulty,
      min_height_m=self.min_height_m,
      max_height_m=self.max_height_m,
      target_band_start=self.target_band_start,
      target_band_low_m=self.target_band_low_m,
    )
    if self.height_jitter_m <= 0.0 or abs(self.max_height_m - self.min_height_m) <= 1e-8:
      return float(base_h)
    jitter = float(rng.uniform(-self.height_jitter_m, self.height_jitter_m))
    return float(np.clip(base_h + jitter, self.min_height_m, max(self.max_height_m, base_h)))

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    patch_sx, patch_sy = self.size
    cy = 0.5 * float(patch_sy)
    patch_uid = next(_DROP_PATCH_UID_COUNTER)

    drop_h = self._sample_height(difficulty, rng)
    edge_jitter = (
      float(rng.uniform(-self.edge_x_jitter_m, self.edge_x_jitter_m))
      if self.edge_x_jitter_m > 0.0
      else 0.0
    )
    # Guarantee >= 1.05m approach runway ahead of spawn and >= 4.5m lower landing slab.
    min_edge_x = self.spawn_x_m + 1.05
    max_edge_x = float(patch_sx) - 4.5
    edge_x = float(np.clip(self.approach_length_m + edge_jitter, min_edge_x, max_edge_x))

    body = spec.body("terrain")
    geometries: list[TerrainGeometry] = []

    slab_depth = float(self.slab_depth_m)
    launch_hx = 0.5 * edge_x
    launch_hy = 0.5 * float(min(self.deck_width_m, patch_sy))
    launch_hz = 0.5 * (drop_h + slab_depth)
    launch_center_z = drop_h - launch_hz  # Top surface sits at z = +drop_h.
    h_frac = float(np.clip((drop_h - 0.12) / 0.38, 0.0, 1.0))
    launch_rgba = (0.34 + 0.32 * h_frac, 0.44 + 0.06 * h_frac, 0.56 - 0.24 * h_frac, 1.0)
    launch_geom = body.add_geom(
      name=f"{DROP_LAUNCH_GEOM_PREFIX}{patch_uid:04d}",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=(launch_hx, launch_hy, launch_hz),
      pos=(launch_hx, cy, launch_center_z),
      quat=(1.0, 0.0, 0.0, 0.0),
      rgba=launch_rgba,
    )
    geometries.append(TerrainGeometry(geom=launch_geom, color=launch_rgba))

    land_len = float(patch_sx) - edge_x
    land_hx = 0.5 * land_len
    land_hy = 0.5 * float(patch_sy)
    land_hz = 0.5 * slab_depth
    land_rgba = (0.34, 0.42, 0.46, 1.0)
    land_geom = body.add_geom(
      name=f"{DROP_LANDING_GEOM_PREFIX}{patch_uid:04d}",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=(land_hx, land_hy, land_hz),
      pos=(edge_x + land_hx, cy, -land_hz),
      quat=(1.0, 0.0, 0.0, 0.0),
      rgba=land_rgba,
    )
    geometries.append(TerrainGeometry(geom=land_geom, color=land_rgba))

    # Optional flush side floor slabs along launch approach outside narrow decks.
    if launch_hy < 0.5 * float(patch_sy) - 0.02:
      side_hy = 0.5 * (0.5 * float(patch_sy) - launch_hy)
      for side_sign, tag in ((-1.0, "l"), (1.0, "r")):
        side_y = cy + side_sign * (launch_hy + side_hy)
        side_geom = body.add_geom(
          name=f"{DROP_SIDE_GEOM_PREFIX}{patch_uid:04d}_{tag}",
          type=mujoco.mjtGeom.mjGEOM_BOX,
          size=(launch_hx, side_hy, land_hz),
          pos=(launch_hx, side_y, -land_hz),
          quat=(1.0, 0.0, 0.0, 0.0),
          rgba=land_rgba,
        )
        geometries.append(TerrainGeometry(geom=side_geom, color=land_rgba))

    # Spawn standing cleanly on the elevated launch deck top (z = drop_h).
    origin = np.array([self.spawn_x_m, cy, drop_h], dtype=np.float64)
    return TerrainOutput(origin=origin, geometries=geometries)


def parse_drop_catalog_from_mjmodel(
  mj_model: mujoco.MjModel,
  terrain_origins: torch.Tensor,
  patch_size: tuple[float, float],
  *,
  spawn_x_m: float = DEFAULT_SPAWN_X_M,
  device: torch.device | str = "cpu",
) -> DropCatalog:
  """Read compiled launch deck & lower landing slab geometry per terrain grid patch."""
  origins_cpu = terrain_origins.detach().cpu()
  num_rows, num_cols = origins_cpu.shape[:2]
  patch_sx, patch_sy = float(patch_size[0]), float(patch_size[1])

  raw_launches: list[tuple[torch.Tensor, torch.Tensor]] = []
  raw_lands: list[tuple[torch.Tensor, torch.Tensor]] = []
  for gid in range(mj_model.ngeom):
    gname = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_GEOM, gid)
    if not gname:
      continue
    pos = torch.tensor(mj_model.geom_pos[gid], dtype=torch.float32)
    size = torch.tensor(mj_model.geom_size[gid], dtype=torch.float32)
    if gname.startswith(DROP_LAUNCH_GEOM_PREFIX):
      raw_launches.append((pos, size))
    elif gname.startswith(DROP_LANDING_GEOM_PREFIX):
      raw_lands.append((pos, size))

  if not raw_launches or not raw_lands:
    raise RuntimeError("Missing blind drop launch/landing geoms in compiled MjModel.")

  edge_x_rel = torch.zeros(num_rows, num_cols, dtype=torch.float32)
  drop_height = torch.zeros(num_rows, num_cols, dtype=torch.float32)
  landing_z_rel = torch.zeros(num_rows, num_cols, dtype=torch.float32)
  landing_end_x_rel = torch.zeros(num_rows, num_cols, dtype=torch.float32)
  landing_half_y = torch.zeros(num_rows, num_cols, dtype=torch.float32)

  eps = 1e-2
  for r in range(num_rows):
    for c in range(num_cols):
      ox, oy, oz = origins_cpu[r, c].tolist()
      x_lo = ox - spawn_x_m - eps
      x_hi = ox - spawn_x_m + patch_sx + eps
      y_lo = oy - 0.5 * patch_sy - eps
      y_hi = oy + 0.5 * patch_sy + eps

      launch_m = [
        (p, s)
        for p, s in raw_launches
        if (x_lo <= float(p[0]) <= x_hi) and (y_lo <= float(p[1]) <= y_hi)
      ]
      land_m = [
        (p, s)
        for p, s in raw_lands
        if (x_lo <= float(p[0]) <= x_hi) and (y_lo <= float(p[1]) <= y_hi)
      ]
      if len(launch_m) != 1 or len(land_m) != 1:
        raise RuntimeError(
          f"Patch ({r}, {c}) expected 1 launch and 1 landing geom, found {len(launch_m)} / {len(land_m)}."
        )
      l_pos, l_sz = launch_m[0]
      g_pos, g_sz = land_m[0]
      launch_top_z = l_pos[2] + l_sz[2]
      land_top_z = g_pos[2] + g_sz[2]

      edge_x_rel[r, c] = (l_pos[0] + l_sz[0]) - ox
      drop_height[r, c] = launch_top_z - land_top_z
      landing_z_rel[r, c] = land_top_z - oz
      landing_end_x_rel[r, c] = (g_pos[0] + g_sz[0]) - ox
      landing_half_y[r, c] = torch.minimum(l_sz[1], g_sz[1])

  return DropCatalog(
    edge_x_rel=edge_x_rel.to(device),
    drop_height=drop_height.to(device),
    landing_z_rel=landing_z_rel.to(device),
    landing_end_x_rel=landing_end_x_rel.to(device),
    landing_half_y=landing_half_y.to(device),
  )


def make_blind_drop_terrain_generator_cfg(
  *,
  curriculum: bool = True,
  num_rows: int = 10,
  num_cols: int = 4,
  min_height_m: float = 0.12,
  max_height_m: float = 0.50,
  patch_size: tuple[float, float] = DEFAULT_PATCH_SIZE,
  seed: int = 42,
) -> TerrainGeneratorCfg:
  """Build curriculum TerrainGeneratorCfg for Stage 3A Skill #2 drop-down recovery."""
  return TerrainGeneratorCfg(
    seed=seed,
    curriculum=curriculum,
    size=patch_size,
    border_width=2.0,
    border_height=0.5,
    num_rows=num_rows,
    num_cols=num_cols,
    color_scheme="none",
    difficulty_range=(0.0, 1.0),
    add_lights=True,
    sub_terrains={
      "drop_wide": BlindDropRecoveryTerrainCfg(
        proportion=0.70,
        min_height_m=min_height_m,
        max_height_m=max_height_m,
        target_band_start=0.65,
        target_band_low_m=min(0.35, max_height_m),
        height_jitter_m=0.015,
        approach_length_m=3.8,
        edge_x_jitter_m=0.55,
        deck_width_m=2.8,
      ),
      "drop_corridor": BlindDropRecoveryTerrainCfg(
        proportion=0.30,
        min_height_m=min_height_m,
        max_height_m=max_height_m,
        target_band_start=0.65,
        target_band_low_m=min(0.35, max_height_m),
        height_jitter_m=0.015,
        approach_length_m=3.6,
        edge_x_jitter_m=0.70,
        deck_width_m=1.9,
      ),
    },
  )


def make_eval_drop_terrain_generator_cfg(
  heights_m: Sequence[float] = (0.35, 0.50),
  *,
  approach_length_m: float = 3.8,
  patch_size: tuple[float, float] = DEFAULT_PATCH_SIZE,
  seed: int = 42,
) -> TerrainGeneratorCfg:
  """Build single-row deterministic terrain grid with exact target drop heights."""
  if not heights_m:
    raise ValueError("heights_m must be non-empty")
  sub_terrains: dict[str, SubTerrainCfg] = {}
  for idx, h in enumerate(heights_m):
    h_val = float(h)
    sub_terrains[f"eval_drop_{idx}_{int(round(h_val * 100.0))}cm"] = (
      BlindDropRecoveryTerrainCfg(
        proportion=1.0 / len(heights_m),
        min_height_m=h_val,
        max_height_m=h_val,
        target_band_start=0.5,
        target_band_low_m=h_val,
        height_jitter_m=0.0,
        approach_length_m=approach_length_m,
        edge_x_jitter_m=0.0,
        deck_width_m=2.6,
      )
    )
  return TerrainGeneratorCfg(
    seed=seed,
    curriculum=True,
    size=patch_size,
    border_width=2.0,
    border_height=0.5,
    num_rows=1,
    num_cols=len(heights_m),
    color_scheme="none",
    difficulty_range=(1.0, 1.0),
    add_lights=True,
    sub_terrains=sub_terrains,
  )
