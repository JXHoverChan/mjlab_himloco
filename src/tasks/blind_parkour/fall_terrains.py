"""Procedural flat recovery-pad terrains for Stage 3A Skill #5 (Blind Fall Recovery).

Each sub-terrain patch provides a wide solid flat recovery deck (``group=0``,
top surface ``z = 0.0``) with generous margins around the spawn point so Go2
can self-right from side-lying (``90 deg``) through supine (``180 deg``) poses
before standing up and running forward.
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

FALL_DECK_GEOM_PREFIX: str = "bf_deck_"
DEFAULT_FALL_PATCH_SIZE: tuple[float, float] = (12.0, 12.0)
DEFAULT_FALL_SPAWN_X_M: float = 3.0
DEFAULT_FALL_SLAB_DEPTH_M: float = 0.40

_FALL_PATCH_UID_COUNTER = itertools.count(0)


def roll_deg_for_difficulty(
  difficulty: float,
  *,
  min_roll_deg: float = 55.0,
  max_roll_deg: float = 180.0,
  target_band_start: float = 0.65,
  target_band_low_deg: float = 135.0,
) -> float:
  """Map curriculum difficulty ``[0, 1]`` monotonically up to supine ``180 deg``."""
  if min_roll_deg < 0.0 or max_roll_deg > 180.0 or max_roll_deg < min_roll_deg:
    raise ValueError(
      f"Invalid roll bounds: min_roll_deg={min_roll_deg}, max_roll_deg={max_roll_deg}"
    )
  if abs(max_roll_deg - min_roll_deg) <= 1e-8:
    return float(max_roll_deg)

  d = float(np.clip(difficulty, 0.0, 1.0))
  band_low = float(np.clip(target_band_low_deg, min_roll_deg, max_roll_deg))
  split = float(np.clip(target_band_start, 0.05, 0.95))

  if d <= split:
    frac = d / split
    return float(min_roll_deg + frac * (band_low - min_roll_deg))
  frac = (d - split) / (1.0 - split)
  return float(band_low + frac * (max_roll_deg - band_low))


@dataclass
class FallRecoveryCatalog:
  """Compiled MuJoCo recovery-pad geometry catalog indexed by ``(level, type)``."""

  deck_min_x_rel: torch.Tensor
  deck_max_x_rel: torch.Tensor
  deck_half_y: torch.Tensor
  deck_z_rel: torch.Tensor


@dataclass
class BlindFallRecoveryTerrainCfg(SubTerrainCfg):
  """Wide flat recovery pad (``group=0`` top surface at ``z = 0.0``)."""

  deck_length_m: float = 12.0
  deck_width_m: float = 10.0
  slab_depth_m: float = DEFAULT_FALL_SLAB_DEPTH_M
  spawn_x_m: float = DEFAULT_FALL_SPAWN_X_M

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    del difficulty, rng
    patch_sx, patch_sy = self.size
    cy = 0.5 * float(patch_sy)
    slab_hz = 0.5 * float(self.slab_depth_m)
    deck_hx = 0.5 * float(min(self.deck_length_m, patch_sx))
    deck_hy = 0.5 * float(min(self.deck_width_m, patch_sy))
    patch_uid = next(_FALL_PATCH_UID_COUNTER)

    body = spec.body("terrain")
    deck_rgba = (0.38, 0.44, 0.48, 1.0)
    deck_geom = body.add_geom(
      name=f"{FALL_DECK_GEOM_PREFIX}{patch_uid:04d}",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=(deck_hx, deck_hy, slab_hz),
      pos=(0.5 * float(patch_sx), cy, -slab_hz),
      quat=(1.0, 0.0, 0.0, 0.0),
      rgba=deck_rgba,
      group=0,
    )
    geometries = [TerrainGeometry(geom=deck_geom, color=deck_rgba)]
    origin = np.array([self.spawn_x_m, cy, 0.0], dtype=np.float64)
    return TerrainOutput(origin=origin, geometries=geometries)


def parse_fall_catalog_from_mjmodel(
  mj_model: mujoco.MjModel,
  terrain_origins: torch.Tensor,
  patch_size: tuple[float, float],
  *,
  spawn_x_m: float = DEFAULT_FALL_SPAWN_X_M,
  device: torch.device | str = "cpu",
) -> FallRecoveryCatalog:
  """Read compiled flat recovery-pad bounds per ``(level, type)`` grid patch."""
  origins_cpu = terrain_origins.detach().cpu()
  num_rows, num_cols = origins_cpu.shape[:2]
  patch_sx, patch_sy = float(patch_size[0]), float(patch_size[1])

  raw_decks: list[tuple[torch.Tensor, torch.Tensor]] = []
  for gid in range(mj_model.ngeom):
    gname = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_GEOM, gid)
    if gname and gname.startswith(FALL_DECK_GEOM_PREFIX):
      pos = torch.tensor(mj_model.geom_pos[gid], dtype=torch.float32)
      size = torch.tensor(mj_model.geom_size[gid], dtype=torch.float32)
      raw_decks.append((pos, size))

  if not raw_decks:
    raise RuntimeError("Missing blind fall-recovery deck geoms in compiled MjModel.")

  deck_min_x_rel = torch.zeros(num_rows, num_cols, dtype=torch.float32)
  deck_max_x_rel = torch.zeros(num_rows, num_cols, dtype=torch.float32)
  deck_half_y = torch.zeros(num_rows, num_cols, dtype=torch.float32)
  deck_z_rel = torch.zeros(num_rows, num_cols, dtype=torch.float32)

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
      if len(deck_m) != 1:
        raise RuntimeError(
          f"Patch ({r}, {c}) expected 1 fall-recovery deck geom, found {len(deck_m)}."
        )
      d_pos, d_sz = deck_m[0]
      deck_min_x_rel[r, c] = (d_pos[0] - d_sz[0]) - ox
      deck_max_x_rel[r, c] = (d_pos[0] + d_sz[0]) - ox
      deck_half_y[r, c] = d_sz[1]
      deck_z_rel[r, c] = (d_pos[2] + d_sz[2]) - oz

  return FallRecoveryCatalog(
    deck_min_x_rel=deck_min_x_rel.to(device),
    deck_max_x_rel=deck_max_x_rel.to(device),
    deck_half_y=deck_half_y.to(device),
    deck_z_rel=deck_z_rel.to(device),
  )


def make_blind_fall_recovery_terrain_generator_cfg(
  *,
  curriculum: bool = True,
  num_rows: int = 10,
  num_cols: int = 4,
  patch_size: tuple[float, float] = DEFAULT_FALL_PATCH_SIZE,
  seed: int = 42,
) -> TerrainGeneratorCfg:
  """Build curriculum TerrainGeneratorCfg for Stage 3A Skill #5 blind fall recovery."""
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
      "fall_wide": BlindFallRecoveryTerrainCfg(
        proportion=0.70,
        deck_length_m=float(patch_size[0]),
        deck_width_m=min(10.0, float(patch_size[1])),
        slab_depth_m=DEFAULT_FALL_SLAB_DEPTH_M,
        spawn_x_m=DEFAULT_FALL_SPAWN_X_M,
      ),
      "fall_pad": BlindFallRecoveryTerrainCfg(
        proportion=0.30,
        deck_length_m=float(patch_size[0]),
        deck_width_m=min(8.5, float(patch_size[1])),
        slab_depth_m=DEFAULT_FALL_SLAB_DEPTH_M,
        spawn_x_m=DEFAULT_FALL_SPAWN_X_M,
      ),
    },
  )


def make_eval_fall_recovery_terrain_generator_cfg(
  eval_roll_deg: Sequence[float] = (90.0, 180.0),
  *,
  patch_size: tuple[float, float] = DEFAULT_FALL_PATCH_SIZE,
  seed: int = 42,
) -> TerrainGeneratorCfg:
  """Build single-row deterministic fall-recovery terrain grid (one col per test roll angle)."""
  if not eval_roll_deg:
    raise ValueError("eval_roll_deg must be non-empty")
  sub_terrains: dict[str, SubTerrainCfg] = {}
  for idx, deg in enumerate(eval_roll_deg):
    sub_terrains[f"eval_fall_{idx}_{int(round(abs(float(deg))))}deg"] = (
      BlindFallRecoveryTerrainCfg(
        proportion=1.0 / len(eval_roll_deg),
        deck_length_m=float(patch_size[0]),
        deck_width_m=min(10.0, float(patch_size[1])),
        slab_depth_m=DEFAULT_FALL_SLAB_DEPTH_M,
        spawn_x_m=DEFAULT_FALL_SPAWN_X_M,
      )
    )
  return TerrainGeneratorCfg(
    seed=seed,
    curriculum=True,
    size=patch_size,
    border_width=2.0,
    border_height=0.5,
    num_rows=1,
    num_cols=len(eval_roll_deg),
    color_scheme="none",
    difficulty_range=(1.0, 1.0),
    add_lights=True,
    sub_terrains=sub_terrains,
  )
