"""Pure joint-task catalogue and learning-progress sampler (no simulator imports)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from typing import Literal

import torch

from .epte import EpteConfig

TERRAIN_NAMES = ("flat", "pyramid_stairs", "pyramid_stairs_inv", "hf_pyramid_slope",
                 "hf_pyramid_slope_inv", "random_rough", "wave_terrain")
COMPLETE_TERRAIN_NAMES = TERRAIN_NAMES[:-1] + ("rough_slopes", "rough_slopes_inv", "discrete_obstacles")


def terrain_names(cfg):
  return COMPLETE_TERRAIN_NAMES if cfg.terrain_profile == "complete_v1" else TERRAIN_NAMES


# Explicit disjoint tasks; do not change legacy stratified-command mode constants.
COMMAND_TASKS = (("standing", 0., 0.),
                 ("forward", .2, .8), ("forward", .8, 1.5), ("forward", 1.5, 2.5),
                 ("backward", .2, .8), ("backward", .8, 1.5),
                 ("lateral", .2, .8), ("lateral", .8, 1.5),
                 ("yaw", .05, .5), ("yaw", .5, 1.), ("yaw", 1., 1.5),
                 ("combined", 0., 1/3), ("combined", 1/3, 2/3), ("combined", 2/3, 1.))
# Physical command box shared by sampling and geometric feasibility checks.
COMMAND_BOX_MIN = (-1.5, -1.5, -1.5)
COMMAND_BOX_MAX = (2.5, 1.5, 1.5)
# A task's first complete window establishes its baseline; a second complete,
# non-overlapping window is needed to observe one finite-difference estimate.
MIN_WINDOWS_FOR_PROGRESS = 2


def digest(value):
  return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                  separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class LpAcrlConfig:
  command_profile: Literal["legacy", "tracking_v1_1", "tracking_v1_1_planar", "tracking_v1_2_combined", "tracking_v1_3_intent"] = "legacy"
  """Explicit task distributions. Intent separates exact-zero yaw XY and 3D motion."""
  use_epte_sp: bool = True
  sampling: Literal["adaptive", "uniform"] = "adaptive"
  window_size: int = 32
  temperature: float = .2
  episode_return_scale: float = 40.
  terrain_profile: Literal["legacy_seven", "complete_v1"] = "legacy_seven"
  terrain_representation: Literal["atlas", "bank"] = "atlas"
  """Old metadata defaults to atlas; the new LP factory explicitly selects bank."""
  initial_state_profile: Literal["center", "terrain_poses_v1"] = "center"
  """Explicit initial-state semantics; old checkpoints retain center resets."""
  initial_state_xy_extent: float = 4.
  initial_state_samples: int = 256
  initial_state_seed: int = 20261110
  patch_size: float = 128.
  border_margin: float = 1.
  levels: int = 10
  epte: EpteConfig = field(default_factory=EpteConfig)
  command_reference: tuple[float, ...] = ()
  """Optional positive probability mass per command cell, before progress weighting."""
  task_prior_profile: Literal[
    "uniform_terrain", "benchmark_aligned_v1", "benchmark_aligned_v2", "benchmark_aligned_v3",
    "benchmark_aligned_v4", "benchmark_aligned_v5", "benchmark_aligned_v6", "benchmark_aligned_v7",
  ] = "uniform_terrain"
  """Optional non-uniform prior weight per (terrain, level) cell, normalized per command."""
  reference_mix_ratio: float = 0.0
  """Optional convex floor mixing ratio toward the declared base reference measure."""

  def __post_init__(self):
    if self.initial_state_profile not in ("center", "terrain_poses_v1"):
      raise ValueError("Unknown initial-state profile")
    if (type(self.initial_state_samples) is not int or self.initial_state_samples < 1
        or type(self.initial_state_seed) is not int
        or not math.isfinite(self.initial_state_xy_extent) or self.initial_state_xy_extent <= 0):
      raise ValueError("Invalid initial-state distribution parameters")
    if self.terrain_profile not in ("legacy_seven", "complete_v1"):
      raise ValueError("Unknown LP terrain profile")
    if self.terrain_representation not in ("atlas", "bank"):
      raise ValueError("Unknown terrain representation")
    if self.command_profile not in ("legacy", "tracking_v1_1", "tracking_v1_1_planar", "tracking_v1_2_combined", "tracking_v1_3_intent"):
      raise ValueError("Unknown LP command profile")
    if self.sampling not in ("adaptive", "uniform"):
      raise ValueError("Unknown LP sampling mode")
    if self.task_prior_profile not in (
      "uniform_terrain", "benchmark_aligned_v1", "benchmark_aligned_v2", "benchmark_aligned_v3",
      "benchmark_aligned_v4", "benchmark_aligned_v5", "benchmark_aligned_v6", "benchmark_aligned_v7",
    ):
      raise ValueError("Unknown LP task prior profile")
    if self.task_prior_profile != "uniform_terrain" and self.sampling != "adaptive":
      raise ValueError("Non-uniform LP task prior requires adaptive sampling")
    if (
      isinstance(self.reference_mix_ratio, bool)
      or not math.isfinite(self.reference_mix_ratio)
      or not 0.0 <= self.reference_mix_ratio <= 1.0
    ):
      raise ValueError("reference_mix_ratio must be finite and lie in [0, 1]")
    if self.reference_mix_ratio > 0.0 and self.sampling != "adaptive":
      raise ValueError("Non-zero reference_mix_ratio requires adaptive sampling")
    if self.command_reference and (
        self.sampling != "adaptive"
        or any(not math.isfinite(p) or p <= 0 for p in self.command_reference)
        or not math.isclose(math.fsum(self.command_reference), 1., rel_tol=0., abs_tol=1e-12)):
      raise ValueError("An explicit command reference needs normalized positive masses and adaptive sampling")
    if (int(self.window_size) != self.window_size or int(self.levels) != self.levels
        or self.window_size < 1 or self.levels < 2):
      raise ValueError("window_size >= 1 and levels >= 2 are required")
    if any(not math.isfinite(x) or x <= 0 for x in
           (self.temperature, self.episode_return_scale, self.patch_size, self.border_margin)):
      raise ValueError("LP scales, temperature and map dimensions must be finite and positive")
    if self.border_margin * 2 >= self.patch_size:
      raise ValueError("Patch must contain an interior after border margin")


@dataclass(frozen=True)
class JointTask:
  terrain: str
  level: int
  command_index: int


def task_catalogue(levels=10, *, commands=COMMAND_TASKS, terrains=TERRAIN_NAMES):
  return tuple(JointTask(name, level, cmd) for name in terrains
               for level in (range(1) if name == "flat" else range(levels))
               for cmd in range(len(commands)))


def command_tasks(cfg: LpAcrlConfig = LpAcrlConfig()):
  """Preserve axial intent; the intent profile adds area strata for planar commands."""
  if cfg.command_profile == "legacy":
    return COMMAND_TASKS
  tasks = list(COMMAND_TASKS)
  tasks[5] = ("backward", .8, 2.)
  tasks[10] = ("yaw", 1., 2.)
  if cfg.command_profile == "tracking_v1_1_planar":
    tasks[1:8] = [("planar", math.sqrt(i / 7), math.sqrt((i + 1) / 7)) for i in range(7)]
  elif cfg.command_profile == "tracking_v1_2_combined":
    edges = [(i / 3)**(1 / 3) for i in range(4)]
    tasks[11:] = [("combined", lo, hi) for lo, hi in zip(edges[:-1], edges[1:], strict=True)]
  elif cfg.command_profile == "tracking_v1_3_intent":
    # A scaled box has volume r**d times that of the full d-dimensional box.
    tasks[11:14] = _equal_measure_strata("combined", count=3, dimension=3)
    tasks.extend(_equal_measure_strata("planar", count=7, dimension=2))
  return tuple(tasks)


def _equal_measure_strata(mode, *, count, dimension):
  boundaries = [(i / count)**(1 / dimension) for i in range(count + 1)]
  return [(mode, lo, hi) for lo, hi in zip(boundaries[:-1], boundaries[1:], strict=True)]


def command_box(cfg: LpAcrlConfig = LpAcrlConfig()):
  if cfg.command_profile == "legacy":
    return COMMAND_BOX_MIN, COMMAND_BOX_MAX
  return (-2., -1.5, -2.), (2.5, 1.5, 2.)


def maximum_planar_command_speed(cfg: LpAcrlConfig = LpAcrlConfig()):
  """Maximum XY norm in the complete task catalogue, including box corners."""
  tasks = command_tasks(cfg)
  lower, upper = command_box(cfg)
  shell_scale = max(hi for mode, _, hi in tasks if mode in ("planar", "combined"))
  corner = math.hypot(*(max(abs(lo), abs(hi)) * shell_scale
                        for lo, hi in zip(lower[:2], upper[:2])))
  return max((corner, *(hi for mode, _, hi in tasks if mode in ("forward", "backward", "lateral"))))


def _sample_uniform_shell(n, lo, hi, generator, bounds):
  """Draw by Lebesgue measure in an asymmetric homothetic box shell."""
  lower, upper = map(torch.tensor, bounds)
  d = len(lower)
  draw = torch.rand(n, 1 + 2*d, generator=generator)
  # The largest normalized coordinate has cumulative probability r**d. Its
  # index is uniform; conditional on that maximum, the others are uniform in [0,r].
  r = (lo**d + (hi**d - lo**d)*draw[:, :1])**(1 / d)
  axis = torch.randint(d, (n, 1), generator=generator)
  magnitudes = (r*draw[:, 1:1+d]).scatter_(1, axis, r)
  # Signs are independent of the normalized magnitudes; their probabilities
  # must be proportional to the actual side lengths, not assumed 50/50.
  signed_bounds = torch.where(draw[:, 1+d:] < upper/(upper - lower), upper, lower)
  return magnitudes*signed_bounds


def _sample_planar_shell(n, lo, hi, generator, bounds):
  """Sample uniformly by area in the asymmetric XY shell without rejection."""
  lower, upper = torch.tensor(bounds[0][:2]), torch.tensor(bounds[1][:2])
  u = torch.rand(n, 5, generator=generator)
  # In normalized magnitudes the coordinates are exchangeable. Conditional
  # on the maximum radius, either axis is equally likely to be the maximum
  # and the other is uniform between zero and that radius.
  radius = (lo**2 + (hi**2 - lo**2) * u[:, 0]).sqrt()
  other = radius * u[:, 1]
  x_is_max = u[:, 2] < .5
  xy = torch.stack((torch.where(x_is_max, radius, other),
                    torch.where(x_is_max, other, radius)), dim=-1)
  # A uniform draw from the asymmetric box has signs independent of the
  # normalized magnitudes, with positive mass upper / (upper - lower).
  return xy * torch.where(u[:, 3:] < upper / (upper - lower), upper, lower)


def _sample_combined_volume_shell(n, lo, hi, generator, bounds):
  """Draw uniformly by volume without rejecting candidates from the inner box."""
  lower, upper = map(torch.tensor, bounds)
  u = torch.rand(n, 7, generator=generator)
  # The maximum normalized magnitude has CDF r**3 in the full box.
  # Given the maximum, its axis is uniform and the other magnitudes are
  # independently uniform below it.
  radius = (lo**3 + (hi**3 - lo**3) * u[:, :1])**(1 / 3)
  axis = torch.randint(3, (n, 1), generator=generator)
  magnitudes = (radius * u[:, 1:4]).scatter_(1, axis, radius)
  return magnitudes * torch.where(u[:, 4:] < upper / (upper - lower), upper, lower)


def sample_commands(command_indices, generator, cfg: LpAcrlConfig = LpAcrlConfig()):
  """Uniform speeds/signs, and volume-uniform samples inside each box shell."""
  indices = torch.as_tensor(command_indices, dtype=torch.long, device="cpu")
  values = torch.zeros(len(indices), 3)
  for index, (mode, lo, hi) in enumerate(command_tasks(cfg)):
    ids = (indices == index).nonzero().flatten()
    if not len(ids) or mode == "standing":
      continue
    if mode == "planar":
      if cfg.command_profile == "tracking_v1_1_planar":
        values[ids, :2] = _sample_planar_shell(len(ids), lo, hi, generator, command_box(cfg))
      else:
        bound_xy = tuple(row[:2] for row in command_box(cfg))
        values[ids, :2] = _sample_uniform_shell(len(ids), lo, hi, generator, bound_xy)
    elif mode == "combined" and cfg.command_profile == "tracking_v1_2_combined":
      values[ids] = _sample_combined_volume_shell(len(ids), lo, hi, generator, command_box(cfg))
    elif mode == "combined" and cfg.command_profile == "tracking_v1_3_intent":
      values[ids] = _sample_uniform_shell(len(ids), lo, hi, generator, command_box(cfg))
    elif mode == "combined":
      pending = ids
      while len(pending):
        # Physical outer box; rejection removes exactly the inner box.
        draws = torch.rand(len(pending), 3, generator=generator)
        bounds = command_box(cfg)
        lower, upper = torch.tensor(bounds[0]), torch.tensor(bounds[1])
        draws = (draws * (upper - lower) + lower) * hi
        caps = torch.where(draws >= 0, upper, -lower)
        keep = (draws.abs() / caps).amax(-1) > lo
        values[pending[keep]] = draws[keep]
        pending = pending[~keep]
    else:
      axis = {"forward": 0, "backward": 0, "lateral": 1, "yaw": 2}[mode]
      speed = lo + (hi - lo) * torch.rand(len(ids), generator=generator)
      if mode == "backward":
        speed = -speed
      elif mode in ("lateral", "yaw"):
        speed *= 2 * torch.randint(2, (len(ids),), generator=generator) - 1
      values[ids, axis] = speed
  return values


def episode_score(result, cfg):
  """A high-is-good course reward; never modifies the environment/PPO reward."""
  return (1 - result["joint"] if cfg.use_epte_sp else
          result["episode_return"] / cfg.episode_return_scale)


def _tilted_probabilities(progress, temperature, log_reference):
  """Exponential tilt of the declared task measure (None: uniform measure)."""
  logits = progress / temperature
  if log_reference is not None:
    logits = logits + log_reference
  return torch.softmax(logits, dim=0)


def terrain_level_prior_weight(terrain: str, level: int, profile: str = "uniform_terrain") -> float:
  """Prior relative mass per (terrain, level) cell before command-marginal normalization."""
  if profile == "uniform_terrain":
    return 1.0
  if profile == "benchmark_aligned_v1":
    if terrain == "flat":
      return 2.5
    if terrain in ("hf_pyramid_slope", "hf_pyramid_slope_inv", "rough_slopes", "rough_slopes_inv"):
      if 1 <= level <= 4:
        return 2.6
      if level == 5:
        return 1.5
      if level in (0, 6):
        return 0.8
      return 0.40
    if terrain in ("pyramid_stairs", "pyramid_stairs_inv"):
      if 1 <= level <= 6:
        return 2.6
      if level in (7, 8):
        return 1.4
      return 0.8
    if terrain == "discrete_obstacles":
      return 1.9 if 1 <= level <= 6 else 0.8
    return 0.5 if level <= 5 else 0.40
  if profile == "benchmark_aligned_v2":
    if terrain == "flat":
      return 2.4
    if terrain in ("hf_pyramid_slope", "hf_pyramid_slope_inv", "rough_slopes", "rough_slopes_inv"):
      if level in (1, 2):
        return 2.4
      if level in (3, 4, 5):
        return 3.4
      if level == 6:
        return 1.2
      if level == 0:
        return 0.7
      return 0.06
    if terrain in ("pyramid_stairs", "pyramid_stairs_inv"):
      if level in (1, 2):
        return 2.2
      if 3 <= level <= 6:
        return 3.2
      if level in (7, 8):
        return 1.2
      return 0.4
    if terrain == "discrete_obstacles":
      if level == 1:
        return 1.8
      if 2 <= level <= 6:
        return 2.6
      return 0.35
    return 0.5 if level <= 5 else 0.20
  if profile == "benchmark_aligned_v3":
    if terrain == "flat":
      return 2.2
    if terrain in ("hf_pyramid_slope", "hf_pyramid_slope_inv", "rough_slopes", "rough_slopes_inv"):
      if level in (1, 2):
        return 2.3
      if level in (3, 4, 5):
        return 3.5
      if level == 6:
        return 1.2
      if level == 0:
        return 0.7
      return 0.30
    if terrain in ("pyramid_stairs", "pyramid_stairs_inv"):
      if level in (1, 2):
        return 2.2
      if 3 <= level <= 6:
        return 3.4
      if level in (7, 8):
        return 1.1
      return 0.45
    if terrain == "discrete_obstacles":
      if level == 1:
        return 2.0
      if 2 <= level <= 6:
        return 2.9
      return 0.45
    return 0.50 if level <= 5 else 0.35
  if profile == "benchmark_aligned_v4":
    if terrain == "flat":
      return 2.2
    if terrain in ("hf_pyramid_slope", "hf_pyramid_slope_inv", "rough_slopes", "rough_slopes_inv"):
      if level in (1, 2):
        return 2.3
      if level in (3, 4):
        return 4.2
      if level == 5:
        return 2.6
      if level == 6:
        return 0.9
      if level == 0:
        return 0.6
      return 0.32
    if terrain in ("pyramid_stairs", "pyramid_stairs_inv"):
      if level in (1, 2):
        return 2.2
      if 3 <= level <= 5:
        return 4.0
      if level == 6:
        return 1.6
      if level in (7, 8):
        return 0.55
      return 0.40
    if terrain == "discrete_obstacles":
      if level == 1:
        return 2.0
      if 2 <= level <= 5:
        return 3.5
      if level == 6:
        return 1.4
      return 0.42
    return 0.50 if level <= 5 else 0.35
  if profile == "benchmark_aligned_v5":
    if terrain == "flat":
      return 3.0
    if terrain in ("hf_pyramid_slope", "hf_pyramid_slope_inv"):
      if level in (1, 2):
        return 2.0
      if level in (3, 4):
        return 4.4
      if level == 5:
        return 2.8
      if level == 6:
        return 1.0
      if level == 0:
        return 0.5
      return 0.25
    if terrain in ("rough_slopes", "rough_slopes_inv"):
      if level in (1, 2):
        return 1.8
      if level in (3, 4):
        return 3.8
      if level in (5, 6):
        return 3.8
      if level == 7:
        return 2.6
      if level == 8:
        return 1.5
      if level == 9:
        return 0.8
      return 0.5
    if terrain in ("pyramid_stairs", "pyramid_stairs_inv"):
      if level in (1, 2):
        return 2.0
      if 3 <= level <= 5:
        return 4.2
      if level == 6:
        return 1.8
      if level in (7, 8):
        return 0.55
      return 0.38
    if terrain == "discrete_obstacles":
      if level == 1:
        return 1.8
      if 2 <= level <= 5:
        return 3.8
      if level == 6:
        return 1.6
      return 0.40
    return 0.50 if level <= 5 else 0.35
  if profile == "benchmark_aligned_v6":
    if terrain == "flat":
      return 2.6
    if terrain in ("hf_pyramid_slope", "hf_pyramid_slope_inv"):
      if level in (1, 2):
        return 2.3
      if level in (3, 4):
        return 4.2
      if level == 5:
        return 2.6
      if level == 6:
        return 0.9
      if level == 0:
        return 0.6
      return 0.32
    if terrain in ("rough_slopes", "rough_slopes_inv"):
      if level in (1, 2):
        return 2.3
      if level in (3, 4):
        return 4.2
      if level == 5:
        return 3.2
      if level == 6:
        return 1.0
      if level == 0:
        return 0.6
      return 0.32
    if terrain == "pyramid_stairs":
      if level in (1, 2):
        return 2.2
      if 3 <= level <= 5:
        return 4.0
      if level == 6:
        return 1.6
      if level in (7, 8):
        return 0.55
      return 0.40
    if terrain == "pyramid_stairs_inv":
      if level in (1, 2):
        return 2.2
      if 3 <= level <= 5:
        return 4.6
      if level == 6:
        return 1.9
      if level in (7, 8):
        return 0.55
      return 0.40
    if terrain == "discrete_obstacles":
      if level == 1:
        return 2.0
      if 2 <= level <= 5:
        return 3.5
      if level == 6:
        return 1.4
      return 0.42
    return 0.50 if level <= 5 else 0.35
  if profile != "benchmark_aligned_v7":
    raise ValueError("Unknown LP task prior profile")
  if terrain == "flat":
    return 2.6
  if terrain in ("hf_pyramid_slope", "hf_pyramid_slope_inv"):
    if level in (1, 2):
      return 2.3
    if level in (3, 4):
      return 4.2
    if level == 5:
      return 2.8
    if level == 6:
      return 1.2
    if level == 0:
      return 0.6
    return 0.35
  if terrain in ("rough_slopes", "rough_slopes_inv"):
    if level in (1, 2):
      return 2.3
    if level in (3, 4):
      return 4.2
    if level == 5:
      return 3.4
    if level == 6:
      return 1.4
    if level == 0:
      return 0.6
    return 0.38
  if terrain == "pyramid_stairs":
    if level in (1, 2):
      return 2.2
    if 3 <= level <= 5:
      return 4.0
    if level == 6:
      return 1.8
    if level == 0:
      return 0.5
    if level in (7, 8):
      return 0.65
    return 0.40
  if terrain == "pyramid_stairs_inv":
    if level in (1, 2):
      return 2.4
    if 3 <= level <= 5:
      return 5.2
    if level == 6:
      return 2.4
    if level == 0:
      return 0.5
    if level in (7, 8):
      return 0.80
    return 0.45
  if terrain == "discrete_obstacles":
    if level == 1:
      return 2.0
    if 2 <= level <= 5:
      return 3.6
    if level == 6:
      return 1.5
    if level == 0:
      return 0.5
    return 0.42
  return 0.50 if level <= 5 else 0.35


class LearningProgressSampler:
  """Adjacent non-overlapping complete-episode windows, with explicit cold start.

  The small sampler state lives on CPU; physical per-step statistics live on the
  environment device. Only completed episode batches cross the device boundary.
  """
  def __init__(self, cfg=LpAcrlConfig(), seed=42, *, context=None):
    self.cfg = cfg
    self.command_tasks = command_tasks(cfg)
    self.tasks = task_catalogue(cfg.levels, commands=self.command_tasks, terrains=terrain_names(cfg))
    bounds = command_box(cfg)
    contract_cfg = asdict(cfg)
    if cfg.terrain_profile == "legacy_seven":
      contract_cfg.pop("terrain_profile")
    if not cfg.command_reference:
      # Absent reference is the exact existing count-uniform contract.
      contract_cfg.pop("command_reference")
    if cfg.task_prior_profile == "uniform_terrain":
      contract_cfg.pop("task_prior_profile")
    if cfg.reference_mix_ratio == 0.0:
      contract_cfg.pop("reference_mix_ratio")
    if cfg.initial_state_profile == "center":
      # Inactive new controls do not change the old center-reset task identity.
      for key in ("initial_state_profile", "initial_state_xy_extent", "initial_state_samples", "initial_state_seed"):
        contract_cfg.pop(key)
    self.contract = {"version": 5 if cfg.command_reference else 4, "cfg": contract_cfg, "context": context,
                     "tasks": [asdict(x) for x in self.tasks], "commands": self.command_tasks,
                     "command_box_min": bounds[0], "command_box_max": bounds[1]}
    if cfg.terrain_profile != "legacy_seven":
      self.contract["version"] = 6
    if cfg.task_prior_profile != "uniform_terrain":
      self.contract["version"] = 7
    if cfg.reference_mix_ratio > 0.0:
      self.contract["version"] = 8
    self.contract_sha256 = digest(self.contract)
    self.generator = torch.Generator(device="cpu").manual_seed(seed)
    n = len(self.tasks)
    self.partial_sum = torch.zeros(n, dtype=torch.float64)
    self.partial_count = torch.zeros(n, dtype=torch.long)
    self.previous_mean = torch.zeros(n, dtype=torch.float64)
    self.windows = torch.zeros(n, dtype=torch.long)
    self.samples = torch.zeros(n, dtype=torch.long)
    self.progress = torch.zeros(n, dtype=torch.float64)
    self.last_update = torch.zeros(n, dtype=torch.long)
    # Every catalogue task is eligible from the first sample.  This mask is
    # immutable sampler metadata, not a curriculum stage or unlock schedule.
    self.active_mask = torch.ones(n, dtype=torch.bool)
    self._base_probabilities = torch.full((n,), 1 / n, dtype=torch.float64)
    self._log_reference = None
    if cfg.command_reference or cfg.task_prior_profile != "uniform_terrain":
      if cfg.command_reference:
        if len(cfg.command_reference) != len(self.command_tasks):
          raise ValueError("One reference mass per command cell is required")
        masses = torch.tensor(cfg.command_reference, dtype=torch.float64)
        cmd_masses = masses / masses.sum()
      else:
        cmd_masses = torch.full((len(self.command_tasks),), 1.0 / len(self.command_tasks), dtype=torch.float64)
      # Each command's mass is distributed across (terrain, level) cells in
      # proportion to terrain_level_prior_weight, preserving exact cmd_masses marginals.
      indices = torch.tensor([t.command_index for t in self.tasks], dtype=torch.long)
      tl_weights = torch.tensor(
        [terrain_level_prior_weight(t.terrain, t.level, cfg.task_prior_profile) for t in self.tasks],
        dtype=torch.float64,
      )
      per_cmd_tl_sum = torch.zeros(len(self.command_tasks), dtype=torch.float64).scatter_add_(0, indices, tl_weights)
      self._base_probabilities = cmd_masses[indices] * (tl_weights / per_cmd_tl_sum[indices])
      if not (self._base_probabilities > 0).all():
        raise ValueError("Every joint task needs representable positive reference mass")
      self._log_reference = self._base_probabilities.log()
    self.probabilities = self._base_probabilities.clone()
    self.clock = 0

  @property
  def ready(self):
    return bool((self.windows >= MIN_WINDOWS_FOR_PROGRESS).all())

  @property
  def active_task_ids(self):
    return self.active_mask.nonzero(as_tuple=False).flatten()

  def _probabilities_for(self, progress, ready):
    if self.cfg.sampling != "adaptive" or not ready:
      return self._base_probabilities
    # argmax_p <p, progress> - temperature * KL(p || reference).
    tilted = _tilted_probabilities(progress, self.cfg.temperature, self._log_reference)
    if self.cfg.reference_mix_ratio > 0.0:
      return (1.0 - self.cfg.reference_mix_ratio) * tilted + self.cfg.reference_mix_ratio * self._base_probabilities
    return tilted

  def _update_probabilities(self):
    self.probabilities.copy_(self._probabilities_for(self.progress, self.ready))

  def sampling_diagnostics(self):
    """Read-only concentration statistics; no change to progress or sampling."""
    p = self.probabilities
    entropy = float(torch.special.entr(p).sum())
    effective_tasks = math.exp(entropy)
    return {"probability_max": float(p.max()), "probability_min": float(p.min()),
            "entropy": entropy, "effective_tasks": effective_tasks,
            "effective_task_fraction": effective_tasks / len(self.tasks),
            "progress_std": float(self.progress.std(unbiased=False)),
            "progress_min": float(self.progress.min()),
            "progress_max": float(self.progress.max())}

  def submit(self, task_ids, scores):
    ids = torch.as_tensor(task_ids, device="cpu", dtype=torch.long)
    scores = torch.as_tensor(scores, device="cpu", dtype=torch.float64)
    if ids.ndim != 1 or scores.shape != ids.shape or not torch.isfinite(scores).all():
      raise ValueError("One finite score per completed task required")
    if ((ids < 0) | (ids >= len(self.tasks))).any():
      raise ValueError("Invalid joint task ID")
    order = torch.argsort(ids, stable=True)
    ids, scores = ids[order], scores[order]
    unique, counts = ids.unique_consecutive(return_counts=True)
    offset = 0
    for task, count in zip(unique.tolist(), counts.tolist()):
      values = scores[offset:offset + count]
      offset += count
      self.samples[task] += count
      while len(values):
        take = min(len(values), self.cfg.window_size - int(self.partial_count[task]))
        self.partial_sum[task] += values[:take].sum()
        self.partial_count[task] += take
        values = values[take:]
        if self.partial_count[task] == self.cfg.window_size:
          mean = self.partial_sum[task] / self.cfg.window_size
          if self.windows[task] > 0:
            self.progress[task] = mean - self.previous_mean[task]
          self.previous_mean[task] = mean
          self.windows[task] += 1
          self.partial_sum[task] = 0
          self.partial_count[task] = 0
          self.last_update[task] = self.clock + len(ids)
    self.clock += len(ids)
    self._update_probabilities()

  def sample(self, count):
    if count == 0:
      return torch.empty(0, dtype=torch.long), torch.empty(0, 3)
    ids = torch.multinomial(self.probabilities, count, replacement=True, generator=self.generator)
    commands = sample_commands([self.tasks[i].command_index for i in ids.tolist()], self.generator, self.cfg)
    return ids, commands

  def state_dict(self):
    names = ("partial_sum", "partial_count", "previous_mean", "windows", "samples",
             "progress", "last_update", "probabilities")
    return {"contract_sha256": self.contract_sha256, "contract": self.contract,
            "clock": self.clock, "rng": self.generator.get_state().clone(),
            **{name: getattr(self, name).clone() for name in names}}

  def _is_staged_v2_checkpoint(self, state):
    """Recognize the pre-v3 checkpoint and verify its non-staging contract.

    The staged bootstrap settings are intentionally ignored: v3 has no locked
    task subset. All score, task, simulator and policy context must still match.
    """
    contract = state.get("contract")
    if (not isinstance(contract, dict) or contract.get("version") != 2
        or state.get("contract_sha256") != digest(contract)):
      return False
    old_cfg = contract.get("cfg")
    if not isinstance(old_cfg, dict):
      return False
    old_cfg = dict(old_cfg)
    for name in ("bootstrap_terrain_level", "bootstrap_command_band",
                 "promotion_windows", "promotion_min_progress",
                 "task_prior_profile", "reference_mix_ratio"):
      old_cfg.pop(name, None)
    current_cfg = dict(self.contract["cfg"])
    current_cfg.pop("command_profile")
    if old_cfg.get("initial_state_profile") == "center":
      for key in ("initial_state_profile", "initial_state_xy_extent", "initial_state_samples", "initial_state_seed"):
        old_cfg.pop(key, None)
    return (self.cfg.command_profile == "legacy" and old_cfg == current_cfg
            and contract.get("context") == self.contract["context"]
            and contract.get("tasks") == self.contract["tasks"]
            and contract.get("commands") == self.contract["commands"])

  def _is_legacy_v3_checkpoint(self, state):
    if self.cfg.command_profile != "legacy":
      return False
    cfg = dict(self.contract["cfg"])
    cfg.pop("command_profile")
    expected = {"version": 3, "cfg": cfg, "context": self.contract["context"],
                "tasks": self.contract["tasks"], "commands": COMMAND_TASKS}
    return (state.get("contract_sha256") == digest(expected)
            and digest(state.get("contract")) == digest(expected))

  def load_state_dict(self, state):
    legacy = self._is_staged_v2_checkpoint(state)
    legacy_v3 = self._is_legacy_v3_checkpoint(state)
    if not legacy and not legacy_v3 and (state.get("contract_sha256") != self.contract_sha256
                       or digest(state.get("contract")) != self.contract_sha256):
      raise ValueError("LP checkpoint task/score/config contract mismatch")
    names = ("partial_sum", "partial_count", "previous_mean", "windows", "samples",
             "progress", "last_update", "probabilities")
    required = {"clock", "rng", *names}
    if legacy:
      required |= {"active_mask", "stage", "terrain_level", "command_band"}
    if not required.issubset(state):
      raise ValueError("Incomplete LP checkpoint state")
    for name in names:
      value = state[name].cpu()
      target = getattr(self, name)
      if value.shape != target.shape or value.dtype != target.dtype:
        raise ValueError(f"Invalid LP checkpoint field: {name}")
      if not torch.isfinite(value).all():
        raise ValueError(f"Invalid LP checkpoint field: {name}")
    if legacy:
      old_mask = state["active_mask"].cpu()
      if old_mask.shape != self.active_mask.shape or old_mask.dtype != torch.bool or not old_mask.any():
        raise ValueError("Invalid staged LP checkpoint active task mask")
      if not all(isinstance(state[name], int) for name in ("stage", "terrain_level", "command_band")):
        raise ValueError("Invalid staged LP checkpoint stage fields")
    if not isinstance(state["clock"], int) or state["clock"] < 0:
      raise ValueError("Invalid LP checkpoint clock")
    partial_count = state["partial_count"].cpu()
    windows = state["windows"].cpu()
    samples = state["samples"].cpu()
    progress = state["progress"].cpu()
    if (partial_count < 0).any() or (partial_count >= self.cfg.window_size).any():
      raise ValueError("Invalid partial window counts")
    for name in ("windows", "samples", "last_update"):
      if (state[name] < 0).any():
        raise ValueError(f"Negative LP checkpoint counter: {name}")
    if (not torch.equal(samples, windows * self.cfg.window_size + partial_count)
        or int(samples.sum()) != state["clock"]
        or (state["last_update"] > state["clock"]).any()):
      raise ValueError("Inconsistent LP checkpoint counters")

    probabilities = state["probabilities"].cpu()
    if legacy:
      active = state["active_mask"].cpu()
      if (probabilities[~active] != 0).any() or not torch.isclose(
          probabilities[active].sum(), torch.tensor(1., dtype=probabilities.dtype),
          rtol=0, atol=1e-14):
        raise ValueError("Invalid staged LP checkpoint probabilities")
      legacy_cfg = state["contract"]["cfg"]
      old_ready = bool((windows[active] >= legacy_cfg["promotion_windows"]).all())
      old_expected = torch.zeros_like(probabilities)
      if legacy_cfg["sampling"] == "adaptive" and old_ready:
        old_expected[active] = torch.softmax(progress[active] / legacy_cfg["temperature"], 0)
      else:
        old_expected[active] = 1 / int(active.sum())
      if not torch.allclose(probabilities, old_expected, rtol=0, atol=1e-14):
        raise ValueError("Staged LP probabilities do not match checkpoint statistics")
    else:
      if not torch.isclose(probabilities.sum(), torch.tensor(1., dtype=probabilities.dtype),
                           rtol=0, atol=1e-14):
        raise ValueError("LP probabilities are not normalized over the full task catalogue")
      ready = bool((windows >= MIN_WINDOWS_FOR_PROGRESS).all())
      expected = self._probabilities_for(progress, ready)
      if not torch.allclose(probabilities, expected, rtol=0, atol=1e-14):
        raise ValueError("LP probabilities do not match checkpoint statistics")

    # Validate the RNG payload before mutating sampler state.
    generator = torch.Generator(device="cpu")
    try:
      generator.set_state(state["rng"].cpu())
    except (TypeError, RuntimeError) as exc:
      raise ValueError("Invalid LP checkpoint RNG state") from exc
    for name in names:
      if name != "probabilities" or not legacy:
        setattr(self, name, state[name].cpu().clone())
    self.clock = int(state["clock"])
    if legacy:
      # Preserve valid per-task observations, but discard the staged sampler's
      # zero-probability support and recompute the full-catalogue distribution.
      self._update_probabilities()
    self.generator.set_state(state["rng"].cpu())
    return legacy
