"""Procedural blind gap-jump terrains for Stage 3A Skill #3 (Commanded Jump).

Each sub-terrain patch spawns Go2 on a flat launch deck (``z = 0.0``) followed by
a recessed open pit (``z = -0.60 m``) of width ``gap_width_m`` and a long flat
landing slab (``z = 0.0``, >= 5.5 m runout) for Skill #0 steady takeover.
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

JUMP_LAUNCH_GEOM_PREFIX: str = "bj_launch_"
JUMP_PIT_GEOM_PREFIX: str = "bj_pit_"
JUMP_LANDING_GEOM_PREFIX: str = "bj_land_"
JUMP_PIT_DEPTH_M: float = 0.60

_JUMP_PATCH_UID_COUNTER = itertools.count(0)


def gap_width_for_difficulty(
  difficulty: float,
  *,
  min_width_m: float = 0.18,
  max_width_m: float = 0.60,
  target_band_start: float = 0.65,
  target_band_low_m: float = 0.40,
) -> float:
  """Map curriculum difficulty ``[0, 1]`` to gap width in meters."""
  if max_width_m < min_width_m:
    raise ValueError(f"max_width_m ({max_width_m}) < min_width_m ({min_width_m})")
  if abs(max_width_m - min_width_m) <= 1e-8:
    return float(min_width_m)

  d = float(np.clip(difficulty, 0.0, 1.0))
  band_low = float(np.clip(target_band_low_m, min_width_m, max_width_m))
  split = float(np.clip(target_band_start, 0.05, 0.95))

  if d <= split:
    frac = d / split
    return float(min_width_m + frac * (band_low - min_width_m))
  frac = (d - split) / (1.0 - split)
  return float(band_low + frac * (max_width_m - band_low))


@dataclass
class JumpCatalog:
  """Compiled MuJoCo gap-jump geometry catalog indexed by ``(terrain_level, terrain_type)``."""

  gap_start_x_rel: torch.Tensor
  gap_end_x_rel: torch.Tensor
  gap_width: torch.Tensor
  landing_end_x_rel: torch.Tensor
  deck_half_y: torch.Tensor


@dataclass
class BlindCommandJumpTerrainCfg(SubTerrainCfg):
  """Flat launch slab, recessed pit gap, and long flat landing runout slab."""

  min_width_m: float = 0.18
  max_width_m: float = 0.60
  target_band_start: float = 0.65
  target_band_low_m: float = 0.40
  width_jitter_m: float = 0.02
  spawn_x_m: float = DEFAULT_SPAWN_X_M
  approach_length_m: float = 3.8
  gap_start_jitter_m: float = 0.55
  deck_width_m: float = 2.6
  slab_depth_m: float = DEFAULT_SLAB_DEPTH_M
  pit_depth_m: float = JUMP_PIT_DEPTH_M

  def _sample_width(self, difficulty: float, rng: np.random.Generator) -> float:
    base_w = gap_width_for_difficulty(
      difficulty,
      min_width_m=self.min_width_m,
      max_width_m=self.max_width_m,
      target_band_start=self.target_band_start,
      target_band_low_m=self.target_band_low_m,
    )
    if self.width_jitter_m <= 0.0 or abs(self.max_width_m - self.min_width_m) <= 1e-8:
      return float(base_w)
    jitter = float(rng.uniform(-self.width_jitter_m, self.width_jitter_m))
    return float(np.clip(base_w + jitter, self.min_width_m, max(self.max_width_m, base_w)))

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    patch_sx, patch_sy = self.size
    cy = 0.5 * float(patch_sy)
    patch_uid = next(_JUMP_PATCH_UID_COUNTER)

    gap_w = self._sample_width(difficulty, rng)
    start_jitter = (
      float(rng.uniform(-self.gap_start_jitter_m, self.gap_start_jitter_m))
      if self.gap_start_jitter_m > 0.0
      else 0.0
    )
    # Preserve >=1.05 m approach runway before gap and >=5.5 m landing slab after gap.
    min_start_x = self.spawn_x_m + 1.05
    max_start_x = float(patch_sx) - 5.5 - gap_w
    gap_start_x = float(np.clip(self.approach_length_m + start_jitter, min_start_x, max_start_x))
    gap_end_x = gap_start_x + gap_w

    body = spec.body("terrain")
    geometries: list[TerrainGeometry] = []
    slab_depth = float(self.slab_depth_m)
    slab_hz = 0.5 * slab_depth
    corridor_hy = 0.5 * float(min(self.deck_width_m, patch_sy))
    full_hy = 0.5 * float(patch_sy)

    # Launch slab [0, gap_start_x] at z = 0.0.
    launch_hx = 0.5 * gap_start_x
    w_frac = float(np.clip((gap_w - 0.18) / 0.42, 0.0, 1.0))
    launch_rgba = (0.34 + 0.28 * w_frac, 0.48, 0.56 - 0.20 * w_frac, 1.0)
    launch_geom = body.add_geom(
      name=f"{JUMP_LAUNCH_GEOM_PREFIX}{patch_uid:04d}",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=(launch_hx, full_hy, slab_hz),
      pos=(launch_hx, cy, -slab_hz),
      quat=(1.0, 0.0, 0.0, 0.0),
      rgba=launch_rgba,
    )
    geometries.append(TerrainGeometry(geom=launch_geom, color=launch_rgba))

    # Recessed pit floor [gap_start_x, gap_end_x] spanning full width so there is no side bridge.
    pit_hx = 0.5 * gap_w
    pit_rgba = (0.20, 0.22, 0.26, 1.0)
    pit_geom = body.add_geom(
      name=f"{JUMP_PIT_GEOM_PREFIX}{patch_uid:04d}",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=(pit_hx, full_hy, slab_hz),
      pos=(gap_start_x + pit_hx, cy, -float(self.pit_depth_m) - slab_hz),
      quat=(1.0, 0.0, 0.0, 0.0),
      rgba=pit_rgba,
    )
    geometries.append(TerrainGeometry(geom=pit_geom, color=pit_rgba))

    # Landing runout slab [gap_end_x, patch_sx] at z = 0.0; corridor_hy sets effective deck half-width.
    land_len = float(patch_sx) - gap_end_x
    land_hx = 0.5 * land_len
    land_rgba = (0.36, 0.46, 0.44, 1.0)
    land_geom = body.add_geom(
      name=f"{JUMP_LANDING_GEOM_PREFIX}{patch_uid:04d}",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=(land_hx, corridor_hy, slab_hz),
      pos=(gap_end_x + land_hx, cy, -slab_hz),
      quat=(1.0, 0.0, 0.0, 0.0),
      rgba=land_rgba,
    )
    geometries.append(TerrainGeometry(geom=land_geom, color=land_rgba))

    origin = np.array([self.spawn_x_m, cy, 0.0], dtype=np.float64)
    return TerrainOutput(origin=origin, geometries=geometries)


def parse_jump_catalog_from_mjmodel(
  mj_model: mujoco.MjModel,
  terrain_origins: torch.Tensor,
  patch_size: tuple[float, float],
  *,
  spawn_x_m: float = DEFAULT_SPAWN_X_M,
  device: torch.device | str = "cpu",
) -> JumpCatalog:
  """Read compiled launch slab & far landing slab geometry per terrain grid patch."""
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
    if gname.startswith(JUMP_LAUNCH_GEOM_PREFIX):
      raw_launches.append((pos, size))
    elif gname.startswith(JUMP_LANDING_GEOM_PREFIX):
      raw_lands.append((pos, size))

  if not raw_launches or not raw_lands:
    raise RuntimeError("Missing blind jump launch/landing geoms in compiled MjModel.")

  gap_start_x_rel = torch.zeros(num_rows, num_cols, dtype=torch.float32)
  gap_end_x_rel = torch.zeros(num_rows, num_cols, dtype=torch.float32)
  gap_width = torch.zeros(num_rows, num_cols, dtype=torch.float32)
  landing_end_x_rel = torch.zeros(num_rows, num_cols, dtype=torch.float32)
  deck_half_y = torch.zeros(num_rows, num_cols, dtype=torch.float32)

  eps = 1e-2
  for r in range(num_rows):
    for c in range(num_cols):
      ox, oy, _ = origins_cpu[r, c].tolist()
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

      g_start_rel = (l_pos[0] + l_sz[0]) - ox
      g_end_rel = (g_pos[0] - g_sz[0]) - ox
      gap_start_x_rel[r, c] = g_start_rel
      gap_end_x_rel[r, c] = g_end_rel
      gap_width[r, c] = g_end_rel - g_start_rel
      landing_end_x_rel[r, c] = (g_pos[0] + g_sz[0]) - ox
      deck_half_y[r, c] = torch.minimum(l_sz[1], g_sz[1])

  return JumpCatalog(
    gap_start_x_rel=gap_start_x_rel.to(device),
    gap_end_x_rel=gap_end_x_rel.to(device),
    gap_width=gap_width.to(device),
    landing_end_x_rel=landing_end_x_rel.to(device),
    deck_half_y=deck_half_y.to(device),
  )


def make_blind_jump_terrain_generator_cfg(
  *,
  curriculum: bool = True,
  num_rows: int = 10,
  num_cols: int = 4,
  min_width_m: float = 0.18,
  max_width_m: float = 0.60,
  patch_size: tuple[float, float] = DEFAULT_PATCH_SIZE,
  seed: int = 42,
) -> TerrainGeneratorCfg:
  """Build curriculum TerrainGeneratorCfg for Stage 3A Skill #3 commanded jump."""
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
      "jump_wide": BlindCommandJumpTerrainCfg(
        proportion=0.70,
        min_width_m=min_width_m,
        max_width_m=max_width_m,
        target_band_start=0.65,
        target_band_low_m=min(0.40, max_width_m),
        width_jitter_m=0.02,
        approach_length_m=3.8,
        gap_start_jitter_m=0.55,
        deck_width_m=2.8,
      ),
      "jump_corridor": BlindCommandJumpTerrainCfg(
        proportion=0.30,
        min_width_m=min_width_m,
        max_width_m=max_width_m,
        target_band_start=0.65,
        target_band_low_m=min(0.40, max_width_m),
        width_jitter_m=0.02,
        approach_length_m=3.6,
        gap_start_jitter_m=0.70,
        deck_width_m=2.1,
      ),
    },
  )


def make_eval_jump_terrain_generator_cfg(
  widths_m: Sequence[float] = (0.40, 0.60),
  *,
  approach_length_m: float = 3.8,
  patch_size: tuple[float, float] = DEFAULT_PATCH_SIZE,
  seed: int = 42,
) -> TerrainGeneratorCfg:
  """Build single-row deterministic terrain grid with exact target gap widths."""
  if not widths_m:
    raise ValueError("widths_m must be non-empty")
  sub_terrains: dict[str, SubTerrainCfg] = {}
  for idx, w in enumerate(widths_m):
    w_val = float(w)
    sub_terrains[f"eval_jump_{idx}_{int(round(w_val * 100.0))}cm"] = (
      BlindCommandJumpTerrainCfg(
        proportion=1.0 / len(widths_m),
        min_width_m=w_val,
        max_width_m=w_val,
        target_band_start=0.5,
        target_band_low_m=w_val,
        width_jitter_m=0.0,
        approach_length_m=approach_length_m,
        gap_start_jitter_m=0.0,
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
    num_cols=len(widths_m),
    color_scheme="none",
    difficulty_range=(1.0, 1.0),
    add_lights=True,
    sub_terrains=sub_terrains,
  )
