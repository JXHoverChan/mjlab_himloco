"""Procedural blind overhead-tunnel crawl terrains for Stage 3A Skill #4.

Each sub-terrain patch spawns Go2 on a flat approach+runout deck (``z = 0.0``)
spanning `[0, patch_sx]` with an overhead obstacle beam `[tunnel_start_x, tunnel_end_x]`
positioned at vertical clearance ``clearance_z`` (`0.40 m -> 0.26 m` over curriculum).
The overhead beam uses ``group=1`` so it collides with Go2 upper-body/thigh touch
sensors and renders in EGL while leaving `include_geom_groups=(0,)` downward floor
height sensors (`foot_height_scan`, `knee_height_scan`) uncorrupted.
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

CRAWL_DECK_GEOM_PREFIX: str = "bc_deck_"
CRAWL_BEAM_GEOM_PREFIX: str = "bc_beam_"
CRAWL_BEAM_THICKNESS_M: float = 0.25

_CRAWL_PATCH_UID_COUNTER = itertools.count(0)


def clearance_for_difficulty(
  difficulty: float,
  *,
  max_clearance_m: float = 0.40,
  min_clearance_m: float = 0.26,
  target_band_start: float = 0.65,
  target_band_high_m: float = 0.30,
) -> float:
  """Map curriculum difficulty ``[0, 1]`` monotonically down to overhead beam clearance."""
  if max_clearance_m < min_clearance_m:
    raise ValueError(
      f"max_clearance_m ({max_clearance_m}) < min_clearance_m ({min_clearance_m})"
    )
  if abs(max_clearance_m - min_clearance_m) <= 1e-8:
    return float(min_clearance_m)

  d = float(np.clip(difficulty, 0.0, 1.0))
  band_high = float(np.clip(target_band_high_m, min_clearance_m, max_clearance_m))
  split = float(np.clip(target_band_start, 0.05, 0.95))

  if d <= split:
    frac = d / split
    return float(max_clearance_m - frac * (max_clearance_m - band_high))
  frac = (d - split) / (1.0 - split)
  return float(band_high - frac * (band_high - min_clearance_m))


@dataclass
class CrawlCatalog:
  """Compiled MuJoCo overhead-crawl geometry catalog indexed by ``(level, type)``."""

  tunnel_start_x_rel: torch.Tensor
  tunnel_end_x_rel: torch.Tensor
  clearance_z: torch.Tensor
  deck_end_x_rel: torch.Tensor
  deck_half_y: torch.Tensor


@dataclass
class BlindCrawlTerrainCfg(SubTerrainCfg):
  """Flat approach/runout deck plus ``group=1`` overhead clearance tunnel beam."""

  max_clearance_m: float = 0.40
  min_clearance_m: float = 0.26
  target_band_start: float = 0.65
  target_band_high_m: float = 0.30
  clearance_jitter_m: float = 0.01
  spawn_x_m: float = DEFAULT_SPAWN_X_M
  approach_length_m: float = 3.6
  tunnel_length_m: float = 2.0
  tunnel_length_jitter_m: float = 0.35
  tunnel_start_jitter_m: float = 0.45
  deck_width_m: float = 2.6
  slab_depth_m: float = DEFAULT_SLAB_DEPTH_M
  beam_thickness_m: float = CRAWL_BEAM_THICKNESS_M

  def _sample_clearance(self, difficulty: float, rng: np.random.Generator) -> float:
    base_c = clearance_for_difficulty(
      difficulty,
      max_clearance_m=self.max_clearance_m,
      min_clearance_m=self.min_clearance_m,
      target_band_start=self.target_band_start,
      target_band_high_m=self.target_band_high_m,
    )
    if (
      self.clearance_jitter_m <= 0.0
      or abs(self.max_clearance_m - self.min_clearance_m) <= 1e-8
    ):
      return float(base_c)
    jitter = float(rng.uniform(-self.clearance_jitter_m, self.clearance_jitter_m))
    return float(np.clip(base_c + jitter, min(self.min_clearance_m, base_c), self.max_clearance_m))

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    patch_sx, patch_sy = self.size
    cy = 0.5 * float(patch_sy)
    patch_uid = next(_CRAWL_PATCH_UID_COUNTER)

    clearance = self._sample_clearance(difficulty, rng)
    len_jit = (
      float(rng.uniform(-self.tunnel_length_jitter_m, self.tunnel_length_jitter_m))
      if self.tunnel_length_jitter_m > 0.0
      else 0.0
    )
    max_tunnel_len = max(1.0, float(patch_sx) - self.spawn_x_m - 1.10 - 4.50)
    tunnel_len = float(np.clip(self.tunnel_length_m + len_jit, 1.0, max_tunnel_len))

    start_jitter = (
      float(rng.uniform(-self.tunnel_start_jitter_m, self.tunnel_start_jitter_m))
      if self.tunnel_start_jitter_m > 0.0
      else 0.0
    )
    # Preserve >=1.10 m open approach before beam and >=4.50 m open runout after beam.
    min_start_x = self.spawn_x_m + 1.10
    max_start_x = max(min_start_x, float(patch_sx) - 4.50 - tunnel_len)
    tunnel_start_x = float(np.clip(self.approach_length_m + start_jitter, min_start_x, max_start_x))
    tunnel_end_x = tunnel_start_x + tunnel_len

    body = spec.body("terrain")
    geometries: list[TerrainGeometry] = []
    slab_hz = 0.5 * float(self.slab_depth_m)
    beam_hz = 0.5 * float(self.beam_thickness_m)
    corridor_hy = 0.5 * float(min(self.deck_width_m, patch_sy))
    deck_hx = 0.5 * float(patch_sx)

    # Full flat deck [0, patch_sx] at z = 0.0 (group=0 floor surface).
    deck_rgba = (0.38, 0.44, 0.48, 1.0)
    deck_geom = body.add_geom(
      name=f"{CRAWL_DECK_GEOM_PREFIX}{patch_uid:04d}",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=(deck_hx, corridor_hy, slab_hz),
      pos=(deck_hx, cy, -slab_hz),
      quat=(1.0, 0.0, 0.0, 0.0),
      rgba=deck_rgba,
      group=0,
    )
    geometries.append(TerrainGeometry(geom=deck_geom, color=deck_rgba))

    # Overhead tunnel beam [tunnel_start_x, tunnel_end_x] (group=1 so floor scans ignore it).
    c_frac = float(np.clip((0.40 - clearance) / 0.14, 0.0, 1.0))
    beam_rgba = (0.30 + 0.34 * c_frac, 0.46 - 0.12 * c_frac, 0.58 - 0.22 * c_frac, 1.0)
    beam_hx = 0.5 * tunnel_len
    beam_geom = body.add_geom(
      name=f"{CRAWL_BEAM_GEOM_PREFIX}{patch_uid:04d}",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=(beam_hx, corridor_hy, beam_hz),
      pos=(tunnel_start_x + beam_hx, cy, clearance + beam_hz),
      quat=(1.0, 0.0, 0.0, 0.0),
      rgba=beam_rgba,
      group=1,
    )
    geometries.append(TerrainGeometry(geom=beam_geom, color=beam_rgba))

    origin = np.array([self.spawn_x_m, cy, 0.0], dtype=np.float64)
    return TerrainOutput(origin=origin, geometries=geometries)


def parse_crawl_catalog_from_mjmodel(
  mj_model: mujoco.MjModel,
  terrain_origins: torch.Tensor,
  patch_size: tuple[float, float],
  *,
  spawn_x_m: float = DEFAULT_SPAWN_X_M,
  device: torch.device | str = "cpu",
) -> CrawlCatalog:
  """Read compiled flat deck & overhead beam geometry per terrain grid patch."""
  origins_cpu = terrain_origins.detach().cpu()
  num_rows, num_cols = origins_cpu.shape[:2]
  patch_sx, patch_sy = float(patch_size[0]), float(patch_size[1])

  raw_decks: list[tuple[torch.Tensor, torch.Tensor]] = []
  raw_beams: list[tuple[torch.Tensor, torch.Tensor]] = []
  for gid in range(mj_model.ngeom):
    gname = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_GEOM, gid)
    if not gname:
      continue
    pos = torch.tensor(mj_model.geom_pos[gid], dtype=torch.float32)
    size = torch.tensor(mj_model.geom_size[gid], dtype=torch.float32)
    if gname.startswith(CRAWL_DECK_GEOM_PREFIX):
      raw_decks.append((pos, size))
    elif gname.startswith(CRAWL_BEAM_GEOM_PREFIX):
      raw_beams.append((pos, size))

  if not raw_decks or not raw_beams:
    raise RuntimeError("Missing blind crawl deck/beam geoms in compiled MjModel.")

  tunnel_start_x_rel = torch.zeros(num_rows, num_cols, dtype=torch.float32)
  tunnel_end_x_rel = torch.zeros(num_rows, num_cols, dtype=torch.float32)
  clearance_z = torch.zeros(num_rows, num_cols, dtype=torch.float32)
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

      deck_m = [
        (p, s)
        for p, s in raw_decks
        if (x_lo <= float(p[0]) <= x_hi) and (y_lo <= float(p[1]) <= y_hi)
      ]
      beam_m = [
        (p, s)
        for p, s in raw_beams
        if (x_lo <= float(p[0]) <= x_hi) and (y_lo <= float(p[1]) <= y_hi)
      ]
      if len(deck_m) != 1 or len(beam_m) != 1:
        raise RuntimeError(
          f"Patch ({r}, {c}) expected 1 deck and 1 beam geom, found {len(deck_m)} / {len(beam_m)}."
        )
      d_pos, d_sz = deck_m[0]
      b_pos, b_sz = beam_m[0]

      tunnel_start_x_rel[r, c] = (b_pos[0] - b_sz[0]) - ox
      tunnel_end_x_rel[r, c] = (b_pos[0] + b_sz[0]) - ox
      clearance_z[r, c] = (b_pos[2] - b_sz[2]) - oz
      deck_end_x_rel[r, c] = (d_pos[0] + d_sz[0]) - ox
      deck_half_y[r, c] = torch.minimum(d_sz[1], b_sz[1])

  return CrawlCatalog(
    tunnel_start_x_rel=tunnel_start_x_rel.to(device),
    tunnel_end_x_rel=tunnel_end_x_rel.to(device),
    clearance_z=clearance_z.to(device),
    deck_end_x_rel=deck_end_x_rel.to(device),
    deck_half_y=deck_half_y.to(device),
  )


def make_blind_crawl_terrain_generator_cfg(
  *,
  curriculum: bool = True,
  num_rows: int = 10,
  num_cols: int = 4,
  max_clearance_m: float = 0.40,
  min_clearance_m: float = 0.26,
  patch_size: tuple[float, float] = DEFAULT_PATCH_SIZE,
  seed: int = 42,
) -> TerrainGeneratorCfg:
  """Build curriculum TerrainGeneratorCfg for Stage 3A Skill #4 blind crawl."""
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
      "crawl_wide": BlindCrawlTerrainCfg(
        proportion=0.70,
        max_clearance_m=max_clearance_m,
        min_clearance_m=min_clearance_m,
        target_band_start=0.65,
        target_band_high_m=min(max_clearance_m, 0.30),
        clearance_jitter_m=0.01,
        approach_length_m=3.6,
        tunnel_length_m=2.0,
        tunnel_length_jitter_m=0.35,
        tunnel_start_jitter_m=0.45,
        deck_width_m=2.8,
      ),
      "crawl_corridor": BlindCrawlTerrainCfg(
        proportion=0.30,
        max_clearance_m=max_clearance_m,
        min_clearance_m=min_clearance_m,
        target_band_start=0.65,
        target_band_high_m=min(max_clearance_m, 0.30),
        clearance_jitter_m=0.01,
        approach_length_m=3.4,
        tunnel_length_m=2.2,
        tunnel_length_jitter_m=0.35,
        tunnel_start_jitter_m=0.60,
        deck_width_m=2.1,
      ),
    },
  )


def make_eval_crawl_terrain_generator_cfg(
  clearances_m: Sequence[float] = (0.30, 0.26),
  *,
  approach_length_m: float = 3.6,
  tunnel_length_m: float = 2.0,
  patch_size: tuple[float, float] = DEFAULT_PATCH_SIZE,
  seed: int = 42,
) -> TerrainGeneratorCfg:
  """Build single-row deterministic crawl terrain grid with exact target clearances."""
  if not clearances_m:
    raise ValueError("clearances_m must be non-empty")
  sub_terrains: dict[str, SubTerrainCfg] = {}
  for idx, c in enumerate(clearances_m):
    c_val = float(c)
    sub_terrains[f"eval_crawl_{idx}_{int(round(c_val * 100.0))}cm"] = (
      BlindCrawlTerrainCfg(
        proportion=1.0 / len(clearances_m),
        max_clearance_m=c_val,
        min_clearance_m=c_val,
        target_band_start=0.5,
        target_band_high_m=c_val,
        clearance_jitter_m=0.0,
        approach_length_m=approach_length_m,
        tunnel_length_m=tunnel_length_m,
        tunnel_length_jitter_m=0.0,
        tunnel_start_jitter_m=0.0,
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
    num_cols=len(clearances_m),
    color_scheme="none",
    difficulty_range=(1.0, 1.0),
    add_lights=True,
    sub_terrains=sub_terrains,
  )
