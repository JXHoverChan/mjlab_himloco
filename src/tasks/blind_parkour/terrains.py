"""Procedural blind platform-climb terrains for Stage 3A Skill #1.

Each sub-terrain patch places the robot on a flat approach slab (top ``z = 0``)
followed by a solid vertical-riser platform deck (top ``z = h``) occupying
``x >= step_x``. Riser offsets are randomized per patch during training so a
pure-proprioceptive policy cannot rely on step counting and must climb from
contact/proprioceptive feedback alone.
"""

from __future__ import annotations

from dataclasses import dataclass, field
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

DEFAULT_PATCH_SIZE: tuple[float, float] = (14.0, 3.2)
DEFAULT_SPAWN_X_M: float = 1.6
DEFAULT_APPROACH_LENGTH_M: float = 4.0
DEFAULT_SLAB_DEPTH_M: float = 0.5

APPROACH_GEOM_PREFIX: str = "bp_approach_"
DECK_GEOM_PREFIX: str = "bp_deck_"

_PATCH_UID_COUNTER = itertools.count(0)


def platform_height_for_difficulty(
  difficulty: float,
  *,
  min_height_m: float = 0.08,
  max_height_m: float = 0.30,
  target_band_start: float = 0.70,
  target_band_low_m: float = 0.25,
) -> float:
  """Map curriculum difficulty ``[0, 1]`` to platform height in meters.

  The curve ramps smoothly from ``min_height_m`` up to ``target_band_low_m``
  over ``difficulty in [0, target_band_start]``, then spends the upper
  curriculum levels refining the Stage 3A target band ``[0.25, 0.30] m``.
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
class PlatformCatalog:
  """Compiled MuJoCo geometry catalog indexed by ``(terrain_level, terrain_type)``."""

  step_x_rel: torch.Tensor
  platform_height: torch.Tensor
  deck_end_x_rel: torch.Tensor
  deck_half_y: torch.Tensor


@dataclass
class BlindPlatformClimbTerrainCfg(SubTerrainCfg):
  """Single-step solid platform climb patch (flat approach -> raised deck)."""

  min_height_m: float = 0.08
  max_height_m: float = 0.30
  target_band_start: float = 0.70
  target_band_low_m: float = 0.25
  height_jitter_m: float = 0.01
  spawn_x_m: float = DEFAULT_SPAWN_X_M
  approach_length_m: float = DEFAULT_APPROACH_LENGTH_M
  step_x_jitter_m: float = 0.45
  deck_width_m: float = 2.6
  slab_depth_m: float = DEFAULT_SLAB_DEPTH_M

  def _sample_height(self, difficulty: float, rng: np.random.Generator) -> float:
    base_h = platform_height_for_difficulty(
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
    patch_uid = next(_PATCH_UID_COUNTER)

    height_m = self._sample_height(difficulty, rng)
    step_jitter = (
      float(rng.uniform(-self.step_x_jitter_m, self.step_x_jitter_m))
      if self.step_x_jitter_m > 0.0
      else 0.0
    )
    # Guarantee enough pre-riser runway after spawn and >= 3.5m deck runout after step.
    min_step_x = self.spawn_x_m + 1.05
    max_step_x = float(patch_sx) - 3.5
    step_x = float(np.clip(self.approach_length_m + step_jitter, min_step_x, max_step_x))

    body = spec.body("terrain")
    geometries: list[TerrainGeometry] = []

    slab_depth = float(self.slab_depth_m)
    approach_hx = 0.5 * step_x
    approach_hy = 0.5 * float(patch_sy)
    approach_hz = 0.5 * slab_depth
    approach_rgba = (0.36, 0.42, 0.48, 1.0)
    approach_geom = body.add_geom(
      name=f"{APPROACH_GEOM_PREFIX}{patch_uid:04d}",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=(approach_hx, approach_hy, approach_hz),
      pos=(approach_hx, cy, -approach_hz),
      quat=(1.0, 0.0, 0.0, 0.0),
      rgba=approach_rgba,
    )
    geometries.append(TerrainGeometry(geom=approach_geom, color=approach_rgba))

    deck_len = float(patch_sx) - step_x
    deck_hx = 0.5 * deck_len
    deck_hy = 0.5 * float(min(self.deck_width_m, patch_sy))
    deck_hz = 0.5 * (height_m + slab_depth)
    deck_center_z = height_m - deck_hz  # Top surface sits exactly at z = height_m.
    # Color interpolates subtly from slate-teal (low) to amber (0.40m) for visual clarity.
    h_frac = float(np.clip((height_m - 0.10) / 0.30, 0.0, 1.0))
    deck_rgba = (0.32 + 0.36 * h_frac, 0.52 - 0.12 * h_frac, 0.54 - 0.28 * h_frac, 1.0)
    deck_geom = body.add_geom(
      name=f"{DECK_GEOM_PREFIX}{patch_uid:04d}",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=(deck_hx, deck_hy, deck_hz),
      pos=(step_x + deck_hx, cy, deck_center_z),
      quat=(1.0, 0.0, 0.0, 0.0),
      rgba=deck_rgba,
    )
    geometries.append(TerrainGeometry(geom=deck_geom, color=deck_rgba))

    # Add wide side curb extension slabs flush at z=0 along approach outside narrow decks
    # so lateral spawn noise does not drop off a seam before reaching the riser.
    if deck_hy < 0.5 * float(patch_sy) - 0.02:
      side_margin_hy = 0.5 * (0.5 * float(patch_sy) - deck_hy)
      for side_sign, tag in ((-1.0, "l"), (1.0, "r")):
        side_y = cy + side_sign * (deck_hy + side_margin_hy)
        side_geom = body.add_geom(
          name=f"{APPROACH_GEOM_PREFIX}{patch_uid:04d}_{tag}",
          type=mujoco.mjtGeom.mjGEOM_BOX,
          size=(deck_hx, side_margin_hy, approach_hz),
          pos=(step_x + deck_hx, side_y, -approach_hz),
          quat=(1.0, 0.0, 0.0, 0.0),
          rgba=approach_rgba,
        )
        geometries.append(TerrainGeometry(geom=side_geom, color=approach_rgba))

    origin = np.array([self.spawn_x_m, cy, 0.0], dtype=np.float64)
    return TerrainOutput(origin=origin, geometries=geometries)


def parse_platform_catalog_from_mjmodel(
  mj_model: mujoco.MjModel,
  terrain_origins: torch.Tensor,
  patch_size: tuple[float, float],
  *,
  spawn_x_m: float = DEFAULT_SPAWN_X_M,
  device: torch.device | str = "cpu",
) -> PlatformCatalog:
  """Read exact compiled platform box poses from ``mj_model`` per grid patch."""
  origins_cpu = terrain_origins.detach().cpu()
  num_rows, num_cols = origins_cpu.shape[:2]
  patch_sx, patch_sy = float(patch_size[0]), float(patch_size[1])

  raw_decks: list[tuple[torch.Tensor, torch.Tensor]] = []
  for gid in range(mj_model.ngeom):
    gname = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_GEOM, gid)
    if gname is None or not gname.startswith(DECK_GEOM_PREFIX):
      continue
    pos = torch.tensor(mj_model.geom_pos[gid], dtype=torch.float32)
    size = torch.tensor(mj_model.geom_size[gid], dtype=torch.float32)
    raw_decks.append((pos, size))

  if not raw_decks:
    raise RuntimeError("No blind parkour platform deck geoms found in compiled MjModel.")

  step_x_rel = torch.zeros(num_rows, num_cols, dtype=torch.float32)
  platform_height = torch.zeros(num_rows, num_cols, dtype=torch.float32)
  deck_end_x_rel = torch.zeros(num_rows, num_cols, dtype=torch.float32)
  deck_half_y = torch.zeros(num_rows, num_cols, dtype=torch.float32)

  eps = 1e-2
  for r in range(num_rows):
    for c in range(num_cols):
      ox, oy, oz = origins_cpu[r, c].tolist()
      x_lo = ox - spawn_x_m - eps
      x_hi = ox - spawn_x_m + patch_sx + eps
      y_lo = oy - 0.5 * patch_sy - eps
      y_hi = oy + 0.5 * patch_sy + eps

      matches = [
        (pos, sz)
        for pos, sz in raw_decks
        if (x_lo <= float(pos[0]) <= x_hi) and (y_lo <= float(pos[1]) <= y_hi)
      ]
      if len(matches) != 1:
        raise RuntimeError(
          f"Patch ({r}, {c}) expected 1 platform deck geom, found {len(matches)}."
        )
      pos, sz = matches[0]
      step_x_rel[r, c] = (pos[0] - sz[0]) - ox
      platform_height[r, c] = (pos[2] + sz[2]) - oz
      deck_end_x_rel[r, c] = (pos[0] + sz[0]) - ox
      deck_half_y[r, c] = sz[1]

  return PlatformCatalog(
    step_x_rel=step_x_rel.to(device),
    platform_height=platform_height.to(device),
    deck_end_x_rel=deck_end_x_rel.to(device),
    deck_half_y=deck_half_y.to(device),
  )


def make_blind_platform_terrain_generator_cfg(
  *,
  curriculum: bool = True,
  num_rows: int = 10,
  num_cols: int = 4,
  min_height_m: float = 0.08,
  max_height_m: float = 0.30,
  target_band_start: float = 0.70,
  target_band_low_m: float | None = None,
  patch_size: tuple[float, float] = DEFAULT_PATCH_SIZE,
  seed: int = 42,
) -> TerrainGeneratorCfg:
  """Build the curriculum TerrainGeneratorCfg for Stage 3A Skill #1."""
  band_start = float(target_band_start)
  band_low = (
    min(0.25, max_height_m)
    if target_band_low_m is None
    else min(float(target_band_low_m), max_height_m)
  )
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
      "platform_climb_wide": BlindPlatformClimbTerrainCfg(
        proportion=0.70,
        min_height_m=min_height_m,
        max_height_m=max_height_m,
        target_band_start=band_start,
        target_band_low_m=band_low,
        height_jitter_m=0.01,
        approach_length_m=4.0,
        step_x_jitter_m=0.55,
        deck_width_m=2.8,
      ),
      "platform_climb_corridor": BlindPlatformClimbTerrainCfg(
        proportion=0.30,
        min_height_m=min_height_m,
        max_height_m=max_height_m,
        target_band_start=max(0.05, band_start - 0.05),
        target_band_low_m=band_low,
        height_jitter_m=0.015,
        approach_length_m=3.8,
        step_x_jitter_m=0.70,
        deck_width_m=1.9,
      ),
    },
  )


def make_eval_platform_terrain_generator_cfg(
  heights_m: Sequence[float] = (0.25, 0.30),
  *,
  approach_length_m: float = DEFAULT_APPROACH_LENGTH_M,
  patch_size: tuple[float, float] = DEFAULT_PATCH_SIZE,
  seed: int = 42,
) -> TerrainGeneratorCfg:
  """Build a single-row deterministic terrain grid with exact target heights."""
  if not heights_m:
    raise ValueError("heights_m must be non-empty")
  sub_terrains: dict[str, SubTerrainCfg] = {}
  for idx, h in enumerate(heights_m):
    h_val = float(h)
    sub_terrains[f"eval_platform_{idx}_{int(round(h_val * 100.0))}cm"] = (
      BlindPlatformClimbTerrainCfg(
        proportion=1.0 / len(heights_m),
        min_height_m=h_val,
        max_height_m=h_val,
        target_band_start=0.5,
        target_band_low_m=h_val,
        height_jitter_m=0.0,
        approach_length_m=approach_length_m,
        step_x_jitter_m=0.0,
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
