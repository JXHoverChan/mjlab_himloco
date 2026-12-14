"""Procedural compiled 6-skill chained parkour gauntlet terrains for Stage II-A."""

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

GAUNTLET_START_PREFIX: str = "bg_start_"
GAUNTLET_PLAT_PREFIX: str = "bg_plat_"
GAUNTLET_MID_PREFIX: str = "bg_mid_"
GAUNTLET_LAND_PREFIX: str = "bg_land_"
GAUNTLET_BEAM_PREFIX: str = "bg_beam_"

DEFAULT_GAUNTLET_PATCH_SIZE: tuple[float, float] = (26.0, 5.0)
DEFAULT_GAUNTLET_SPAWN_X_M: float = 1.5
DEFAULT_GAUNTLET_CORRIDOR_WIDTH_M: float = 4.0
DEFAULT_GAUNTLET_SLAB_DEPTH_M: float = 0.60
DEFAULT_GAUNTLET_BEAM_THICKNESS_M: float = 0.35

_GAUNTLET_PATCH_UID_COUNTER = itertools.count(0)


@dataclass(frozen=True)
class GauntletCourseSpec:
  """Difficulty specification for one chained 6-skill blind parkour gauntlet course."""

  name: str
  init_roll_deg: float
  platform_height_m: float
  drop_height_m: float
  gap_width_m: float
  crawl_clearance_m: float


GAUNTLET_COURSES: dict[str, GauntletCourseSpec] = {
  "easy": GauntletCourseSpec(
    name="easy",
    init_roll_deg=90.0,
    platform_height_m=0.25,
    drop_height_m=0.35,
    gap_width_m=0.40,
    crawl_clearance_m=0.30,
  ),
  "hard": GauntletCourseSpec(
    name="hard",
    init_roll_deg=180.0,
    platform_height_m=0.30,
    drop_height_m=0.50,
    gap_width_m=0.60,
    crawl_clearance_m=0.26,
  ),
}


def resolve_gauntlet_courses(
  courses: Sequence[str] = ("easy", "hard"),
) -> tuple[GauntletCourseSpec, ...]:
  """Validate and resolve named Stage II-A gauntlet presets."""
  if not courses:
    raise ValueError("courses must be non-empty")
  out: list[GauntletCourseSpec] = []
  for name in courses:
    key = str(name).strip().lower()
    if key not in GAUNTLET_COURSES:
      raise ValueError(
        f"Unsupported gauntlet course '{name}', expected one of {sorted(GAUNTLET_COURSES)}"
      )
    out.append(GAUNTLET_COURSES[key])
  return tuple(out)


@dataclass
class GauntletCatalog:
  """Compiled MuJoCo 6-skill gauntlet geometry catalog indexed by ``(level, type)``."""

  plat_x_rel: torch.Tensor
  plat_z_rel: torch.Tensor
  drop_x_rel: torch.Tensor
  lower_z_rel: torch.Tensor
  gap_start_x_rel: torch.Tensor
  gap_end_x_rel: torch.Tensor
  tunnel_start_x_rel: torch.Tensor
  tunnel_end_x_rel: torch.Tensor
  clearance_m: torch.Tensor
  deck_start_x_rel: torch.Tensor
  land_end_x_rel: torch.Tensor
  corridor_half_y: torch.Tensor


@dataclass
class BlindParkourGauntletTerrainCfg(SubTerrainCfg):
  """Chained 26m gauntlet: fall pad -> raised platform -> drop -> gap -> crawl beam (`group=1`)."""

  course_name: str = "hard"
  init_roll_deg: float = 180.0
  platform_height_m: float = 0.30
  drop_height_m: float = 0.50
  gap_width_m: float = 0.60
  crawl_clearance_m: float = 0.26

  spawn_x_m: float = DEFAULT_GAUNTLET_SPAWN_X_M
  corridor_width_m: float = DEFAULT_GAUNTLET_CORRIDOR_WIDTH_M
  slab_depth_m: float = DEFAULT_GAUNTLET_SLAB_DEPTH_M
  beam_thickness_m: float = DEFAULT_GAUNTLET_BEAM_THICKNESS_M

  plat_start_x_m: float = 4.5
  plat_end_x_m: float = 9.5
  gap_start_x_m: float = 14.5
  tunnel_start_x_m: float = 18.5
  tunnel_end_x_m: float = 20.5

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    del difficulty, rng
    patch_sx, patch_sy = self.size
    cy = 0.5 * float(patch_sy)
    corridor_hy = 0.5 * float(min(self.corridor_width_m, patch_sy))
    patch_uid = next(_GAUNTLET_PATCH_UID_COUNTER)

    z_plat = float(self.platform_height_m)
    z_lower = z_plat - float(self.drop_height_m)
    z_bot = min(0.0, z_lower) - float(self.slab_depth_m)

    gap_end_x = float(self.gap_start_x_m) + float(self.gap_width_m)
    if float(self.tunnel_start_x_m) <= gap_end_x + 1.0:
      raise ValueError("Gauntlet tunnel must start >= 1.0m beyond gap_end_x")
    if float(patch_sx) <= float(self.tunnel_end_x_m) + 3.5:
      raise ValueError("Gauntlet patch length must leave >= 3.5m runout past tunnel exit")

    body = spec.body("terrain")
    geometries: list[TerrainGeometry] = []

    def _add_slab(
      prefix: str,
      x0: float,
      x1: float,
      z_top: float,
      z_low: float,
      rgba: tuple[float, float, float, float],
      group: int,
    ) -> None:
      hx = 0.5 * (x1 - x0)
      hz = 0.5 * (z_top - z_low)
      geom = body.add_geom(
        name=f"{prefix}{patch_uid:04d}",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=(hx, corridor_hy, hz),
        pos=(0.5 * (x0 + x1), cy, 0.5 * (z_top + z_low)),
        quat=(1.0, 0.0, 0.0, 0.0),
        rgba=rgba,
        group=group,
      )
      geometries.append(TerrainGeometry(geom=geom, color=rgba))

    _add_slab(
      GAUNTLET_START_PREFIX,
      0.0,
      float(self.plat_start_x_m),
      0.0,
      z_bot,
      (0.38, 0.44, 0.48, 1.0),
      0,
    )
    _add_slab(
      GAUNTLET_PLAT_PREFIX,
      float(self.plat_start_x_m),
      float(self.plat_end_x_m),
      z_plat,
      z_bot,
      (0.28, 0.52, 0.62, 1.0),
      0,
    )
    _add_slab(
      GAUNTLET_MID_PREFIX,
      float(self.plat_end_x_m),
      float(self.gap_start_x_m),
      z_lower,
      z_bot,
      (0.42, 0.48, 0.40, 1.0),
      0,
    )
    _add_slab(
      GAUNTLET_LAND_PREFIX,
      gap_end_x,
      float(patch_sx),
      z_lower,
      z_bot,
      (0.36, 0.46, 0.50, 1.0),
      0,
    )

    beam_bot = z_lower + float(self.crawl_clearance_m)
    beam_top = beam_bot + float(self.beam_thickness_m)
    _add_slab(
      GAUNTLET_BEAM_PREFIX,
      float(self.tunnel_start_x_m),
      float(self.tunnel_end_x_m),
      beam_top,
      beam_bot,
      (0.64, 0.36, 0.34, 1.0),
      1,
    )

    origin = np.array([self.spawn_x_m, cy, 0.0], dtype=np.float64)
    return TerrainOutput(origin=origin, geometries=geometries)


def _match_single_geom(
  items: list[tuple[torch.Tensor, torch.Tensor]],
  x_lo: float,
  x_hi: float,
  y_lo: float,
  y_hi: float,
  label: str,
  r: int,
  c: int,
) -> tuple[torch.Tensor, torch.Tensor]:
  matches = [
    (p, s)
    for p, s in items
    if (x_lo <= float(p[0]) <= x_hi) and (y_lo <= float(p[1]) <= y_hi)
  ]
  if len(matches) != 1:
    raise RuntimeError(f"Patch ({r}, {c}) expected 1 {label} geom, found {len(matches)}")
  return matches[0]


def parse_gauntlet_catalog_from_mjmodel(
  mj_model: mujoco.MjModel,
  terrain_origins: torch.Tensor,
  patch_size: tuple[float, float],
  *,
  spawn_x_m: float = DEFAULT_GAUNTLET_SPAWN_X_M,
  device: torch.device | str = "cpu",
) -> GauntletCatalog:
  """Read compiled 6-skill gauntlet slab and tunnel bounds per terrain patch."""
  origins_cpu = terrain_origins.detach().cpu()
  num_rows, num_cols = origins_cpu.shape[:2]
  patch_sx, patch_sy = float(patch_size[0]), float(patch_size[1])

  buckets: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {
    GAUNTLET_START_PREFIX: [],
    GAUNTLET_PLAT_PREFIX: [],
    GAUNTLET_MID_PREFIX: [],
    GAUNTLET_LAND_PREFIX: [],
    GAUNTLET_BEAM_PREFIX: [],
  }
  for gid in range(mj_model.ngeom):
    gname = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_GEOM, gid)
    if not gname:
      continue
    for prefix, store in buckets.items():
      if gname.startswith(prefix):
        store.append(
          (
            torch.tensor(mj_model.geom_pos[gid], dtype=torch.float32),
            torch.tensor(mj_model.geom_size[gid], dtype=torch.float32),
          )
        )
        break

  for prefix, store in buckets.items():
    if not store:
      raise RuntimeError(f"Missing gauntlet geoms with prefix '{prefix}' in compiled MjModel.")

  shape = (num_rows, num_cols)
  plat_x_rel = torch.zeros(shape, dtype=torch.float32)
  plat_z_rel = torch.zeros(shape, dtype=torch.float32)
  drop_x_rel = torch.zeros(shape, dtype=torch.float32)
  lower_z_rel = torch.zeros(shape, dtype=torch.float32)
  gap_start_x_rel = torch.zeros(shape, dtype=torch.float32)
  gap_end_x_rel = torch.zeros(shape, dtype=torch.float32)
  tunnel_start_x_rel = torch.zeros(shape, dtype=torch.float32)
  tunnel_end_x_rel = torch.zeros(shape, dtype=torch.float32)
  clearance_m = torch.zeros(shape, dtype=torch.float32)
  deck_start_x_rel = torch.zeros(shape, dtype=torch.float32)
  land_end_x_rel = torch.zeros(shape, dtype=torch.float32)
  corridor_half_y = torch.zeros(shape, dtype=torch.float32)

  eps = 1e-2
  for r in range(num_rows):
    for c in range(num_cols):
      ox, oy, oz = origins_cpu[r, c].tolist()
      x_lo = ox - spawn_x_m - eps
      x_hi = ox - spawn_x_m + patch_sx + eps
      y_lo = oy - 0.5 * patch_sy - eps
      y_hi = oy + 0.5 * patch_sy + eps

      st_p, st_s = _match_single_geom(buckets[GAUNTLET_START_PREFIX], x_lo, x_hi, y_lo, y_hi, "start", r, c)
      pl_p, pl_s = _match_single_geom(buckets[GAUNTLET_PLAT_PREFIX], x_lo, x_hi, y_lo, y_hi, "plat", r, c)
      md_p, md_s = _match_single_geom(buckets[GAUNTLET_MID_PREFIX], x_lo, x_hi, y_lo, y_hi, "mid", r, c)
      ln_p, ln_s = _match_single_geom(buckets[GAUNTLET_LAND_PREFIX], x_lo, x_hi, y_lo, y_hi, "land", r, c)
      bm_p, bm_s = _match_single_geom(buckets[GAUNTLET_BEAM_PREFIX], x_lo, x_hi, y_lo, y_hi, "beam", r, c)

      lower_top_rel = (md_p[2] + md_s[2]) - oz
      beam_bot_rel = (bm_p[2] - bm_s[2]) - oz

      deck_start_x_rel[r, c] = (st_p[0] - st_s[0]) - ox
      plat_x_rel[r, c] = (pl_p[0] - pl_s[0]) - ox
      plat_z_rel[r, c] = (pl_p[2] + pl_s[2]) - oz
      drop_x_rel[r, c] = (pl_p[0] + pl_s[0]) - ox
      lower_z_rel[r, c] = lower_top_rel
      gap_start_x_rel[r, c] = (md_p[0] + md_s[0]) - ox
      gap_end_x_rel[r, c] = (ln_p[0] - ln_s[0]) - ox
      tunnel_start_x_rel[r, c] = (bm_p[0] - bm_s[0]) - ox
      tunnel_end_x_rel[r, c] = (bm_p[0] + bm_s[0]) - ox
      clearance_m[r, c] = beam_bot_rel - lower_top_rel
      land_end_x_rel[r, c] = (ln_p[0] + ln_s[0]) - ox
      corridor_half_y[r, c] = torch.min(torch.stack([st_s[1], pl_s[1], md_s[1], ln_s[1]]))

  return GauntletCatalog(
    plat_x_rel=plat_x_rel.to(device),
    plat_z_rel=plat_z_rel.to(device),
    drop_x_rel=drop_x_rel.to(device),
    lower_z_rel=lower_z_rel.to(device),
    gap_start_x_rel=gap_start_x_rel.to(device),
    gap_end_x_rel=gap_end_x_rel.to(device),
    tunnel_start_x_rel=tunnel_start_x_rel.to(device),
    tunnel_end_x_rel=tunnel_end_x_rel.to(device),
    clearance_m=clearance_m.to(device),
    deck_start_x_rel=deck_start_x_rel.to(device),
    land_end_x_rel=land_end_x_rel.to(device),
    corridor_half_y=corridor_half_y.to(device),
  )


def make_eval_gauntlet_terrain_generator_cfg(
  courses: Sequence[str] = ("easy", "hard"),
  *,
  patch_size: tuple[float, float] = DEFAULT_GAUNTLET_PATCH_SIZE,
  seed: int = 42,
) -> TerrainGeneratorCfg:
  """Build single-row deterministic terrain grid with one column per gauntlet course."""
  resolved = resolve_gauntlet_courses(courses)
  sub_terrains: dict[str, SubTerrainCfg] = {}
  for idx, spec in enumerate(resolved):
    sub_terrains[f"eval_gauntlet_{idx}_{spec.name}"] = BlindParkourGauntletTerrainCfg(
      proportion=1.0 / len(resolved),
      course_name=spec.name,
      init_roll_deg=spec.init_roll_deg,
      platform_height_m=spec.platform_height_m,
      drop_height_m=spec.drop_height_m,
      gap_width_m=spec.gap_width_m,
      crawl_clearance_m=spec.crawl_clearance_m,
    )
  return TerrainGeneratorCfg(
    seed=seed,
    curriculum=True,
    size=patch_size,
    border_width=2.0,
    border_height=0.5,
    num_rows=1,
    num_cols=len(resolved),
    color_scheme="none",
    difficulty_range=(1.0, 1.0),
    add_lights=True,
    sub_terrains=sub_terrains,
  )
