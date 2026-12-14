"""MDP terms for Stage 3A Skill #3: blind pure-proprioceptive commanded gap jump.

Encodes external discrete ``jump_trigger`` + ``gap_width_m`` solely inside the
existing 3D ``command`` channel (``command[:, 1] = gap_width_m`` during the
0.35 s trigger pulse, ``0.0`` before trigger and after landing) so the 47D x 24
actor observation and 42D Causal TCN + 16D aux_state backbone remain bit-compatible
with frozen Skill #0.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import euler_xyz_from_quat, wrap_to_pi

from .jump_terrains import (
  JumpCatalog,
  parse_jump_catalog_from_mjmodel,
)
from .terrains import DEFAULT_PATCH_SIZE, DEFAULT_SPAWN_X_M

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


DEFAULT_FOOT_SITE_NAMES: tuple[str, ...] = ("FR", "FL", "RR", "RL")
_DEFAULT_ROBOT_CFG = SceneEntityCfg("robot")


@dataclass(kw_only=True)
class CommandJumpCommandCfg(CommandTermCfg):
  """Maintains commanded jump trigger pulse & gap crossing state without leakage."""

  entity_name: str = "robot"
  foot_site_names: tuple[str, ...] = DEFAULT_FOOT_SITE_NAMES
  foot_sensor_name: str = "feet_ground_contact"
  patch_size: tuple[float, float] = DEFAULT_PATCH_SIZE
  spawn_x_m: float = DEFAULT_SPAWN_X_M
  target_vx_range: tuple[float, float] = (0.75, 1.25)
  heading_stiffness: float = 0.5
  max_yaw_rate_cmd: float = 0.8
  trigger_lead_range_m: tuple[float, float] = (0.22, 0.42)
  eval_trigger_lead_m: float = 0.32
  deterministic_trigger: bool = False
  trigger_pulse_s: float = 0.35
  landing_margin_x_m: float = 0.25
  min_landing_base_z_m: float = 0.18
  max_landing_base_z_m: float = 0.48
  max_landing_tilt_deg: float = 30.0
  min_landing_loaded_feet: int = 2
  completion_runout_x_m: float = 1.40
  completion_hold_s: float = 0.75

  def build(self, env: ManagerBasedRlEnv) -> CommandJumpCommand:
    return CommandJumpCommand(self, env)


class CommandJumpCommand(CommandTerm):
  """Issues bounded trigger pulse in ``command[:, 1]`` and tracks gap jump progress."""

  cfg: CommandJumpCommandCfg

  def __init__(self, cfg: CommandJumpCommandCfg, env: ManagerBasedRlEnv) -> None:
    self._asset: Entity = env.scene[cfg.entity_name]
    foot_site_ids, resolved_sites = self._asset.find_sites(
      cfg.foot_site_names, preserve_order=True
    )
    if len(foot_site_ids) != 4:
      raise RuntimeError(
        f"Expected 4 Go2 foot sites {cfg.foot_site_names}, got {resolved_sites}"
      )
    self._foot_site_ids = torch.tensor(foot_site_ids, device=env.device, dtype=torch.long)

    n = env.num_envs
    dev = env.device
    self.target_vx = torch.zeros(n, device=dev)
    self.trigger_lead_m = torch.full((n,), float(cfg.eval_trigger_lead_m), device=dev)
    self._command = torch.zeros(n, 3, device=dev)

    self.gap_start_x_w = torch.zeros(n, device=dev)
    self.gap_end_x_w = torch.zeros(n, device=dev)
    self.gap_width_m = torch.zeros(n, device=dev)
    self.landing_z_w = torch.zeros(n, device=dev)
    self.landing_end_x_w = torch.zeros(n, device=dev)
    self.deck_half_y = torch.zeros(n, device=dev)

    self.triggered = torch.zeros(n, device=dev, dtype=torch.bool)
    self.trigger_timer_s = torch.zeros(n, device=dev)
    self.left_launch_edge = torch.zeros(n, device=dev, dtype=torch.bool)
    self.ever_landed_across = torch.zeros(n, device=dev, dtype=torch.bool)
    self.landed_on_far = torch.zeros(n, device=dev, dtype=torch.bool)
    self.landing_hold_s = torch.zeros(n, device=dev)
    self.completed = torch.zeros(n, device=dev, dtype=torch.bool)
    self.max_progress_x = torch.zeros(n, device=dev)
    self._just_reset = torch.ones(n, device=dev, dtype=torch.bool)
    self._dt_step: float | torch.Tensor = env.step_dt

    self._catalog: JumpCatalog | None = None

    super().__init__(cfg, env)

    self._build_catalog_from_mjmodel()
    self._refresh_env_jump_cache(torch.arange(self.num_envs, device=self.device))

    self.metrics["progress_x"] = torch.zeros(n, device=dev)
    self.metrics["gap_width_m"] = torch.zeros(n, device=dev)
    self.metrics["triggered"] = torch.zeros(n, device=dev)
    self.metrics["landed"] = torch.zeros(n, device=dev)
    self.metrics["completed"] = torch.zeros(n, device=dev)

  def _build_catalog_from_mjmodel(self) -> None:
    terrain = self._env.scene.terrain
    if terrain is None or terrain.terrain_origins is None:
      raise RuntimeError(
        "CommandJumpCommand requires a generated TerrainEntity with terrain_origins."
      )
    self._catalog = parse_jump_catalog_from_mjmodel(
      self._env.sim.mj_model,
      terrain.terrain_origins,
      self.cfg.patch_size,
      spawn_x_m=self.cfg.spawn_x_m,
      device=self.device,
    )

  def _refresh_env_jump_cache(self, env_ids: torch.Tensor) -> None:
    if len(env_ids) == 0 or self._catalog is None:
      return
    terrain = self._env.scene.terrain
    assert terrain is not None and terrain.env_origins is not None
    levels = terrain.terrain_levels[env_ids]
    types = terrain.terrain_types[env_ids]
    origins = terrain.env_origins[env_ids]

    self.gap_start_x_w[env_ids] = origins[:, 0] + self._catalog.gap_start_x_rel[levels, types]
    self.gap_end_x_w[env_ids] = origins[:, 0] + self._catalog.gap_end_x_rel[levels, types]
    self.gap_width_m[env_ids] = self._catalog.gap_width[levels, types]
    self.landing_z_w[env_ids] = origins[:, 2]
    self.landing_end_x_w[env_ids] = (
      origins[:, 0] + self._catalog.landing_end_x_rel[levels, types]
    )
    self.deck_half_y[env_ids] = self._catalog.deck_half_y[levels, types]

  @property
  def command(self) -> torch.Tensor:
    return self._command

  @property
  def foot_pos_w(self) -> torch.Tensor:
    """[B, 4, 3] foot positions ordered ``(FR, FL, RR, RL)``."""
    return self._asset.data.site_pos_w[:, self._foot_site_ids, :]

  @property
  def trigger_active(self) -> torch.Tensor:
    """True while the external discrete jump command pulse is active."""
    return self.triggered & (self.trigger_timer_s > 0.0) & (~self.ever_landed_across)

  def loaded_foot_count(self) -> torch.Tensor:
    sensor: ContactSensor = self._env.scene[self.cfg.foot_sensor_name]
    data = sensor.data
    assert data.found is not None
    return (data.found > 0).reshape(self.num_envs, -1).sum(dim=-1)

  @property
  def airborne_over_gap(self) -> torch.Tensor:
    """True while robot is launched/airborne across the gap prior to landing."""
    loaded = self.loaded_foot_count()
    root_x = self._asset.data.root_link_pos_w[:, 0]
    in_gap_span = (root_x >= self.gap_start_x_w - 0.15) & (root_x <= self.gap_end_x_w + 0.25)
    return self.triggered & (~self.ever_landed_across) & (in_gap_span | (loaded <= 1))

  def compute(
    self, dt: float | torch.Tensor, env_ids: torch.Tensor | None = None
  ) -> None:
    self._dt_step = dt
    super().compute(dt, env_ids)

  def _update_metrics(self) -> None:
    self.metrics["progress_x"][:] = self.max_progress_x
    self.metrics["gap_width_m"][:] = self.gap_width_m
    self.metrics["triggered"][:] = self.triggered.float()
    self.metrics["landed"][:] = self.ever_landed_across.float()
    self.metrics["completed"][:] = self.completed.float()

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    if len(env_ids) == 0:
      return
    self._refresh_env_jump_cache(env_ids)
    self.triggered[env_ids] = False
    self.trigger_timer_s[env_ids] = 0.0
    self.left_launch_edge[env_ids] = False
    self.ever_landed_across[env_ids] = False
    self.landed_on_far[env_ids] = False
    self.landing_hold_s[env_ids] = 0.0
    self.completed[env_ids] = False
    self.max_progress_x[env_ids] = 0.0
    self._just_reset[env_ids] = True

    lo, hi = self.cfg.target_vx_range
    terrain = self._env.scene.terrain
    assert terrain is not None
    level_frac = terrain.terrain_levels[env_ids].float() / max(
      int(terrain.max_terrain_level) - 1, 1
    )
    eff_lo = lo + 0.30 * level_frac * (hi - lo)
    eff_hi = (lo + 0.45 * (hi - lo)) + 0.55 * level_frac * (hi - lo)
    u = torch.rand(len(env_ids), device=self.device)
    self.target_vx[env_ids] = eff_lo + u * (eff_hi - eff_lo)

    if self.cfg.deterministic_trigger:
      self.trigger_lead_m[env_ids] = float(self.cfg.eval_trigger_lead_m)
    else:
      lead_lo, lead_hi = self.cfg.trigger_lead_range_m
      u_lead = torch.rand(len(env_ids), device=self.device)
      self.trigger_lead_m[env_ids] = lead_lo + u_lead * (lead_hi - lead_lo)

  def _update_command_vector(self) -> None:
    _, _, yaw = euler_xyz_from_quat(self._asset.data.root_link_quat_w)
    yaw_err = wrap_to_pi(-yaw)
    yaw_cmd = torch.clamp(
      self.cfg.heading_stiffness * yaw_err,
      -self.cfg.max_yaw_rate_cmd,
      self.cfg.max_yaw_rate_cmd,
    )
    yaw_cmd = torch.where(self.target_vx >= 0.05, yaw_cmd, torch.zeros_like(yaw_cmd))
    self._command[:, 0] = self.target_vx
    self._command[:, 1] = torch.where(
      self.trigger_active, self.gap_width_m, torch.zeros_like(self.gap_width_m)
    )
    self._command[:, 2] = yaw_cmd

  def _update_command(self, env_ids: torch.Tensor | None) -> None:
    terrain = self._env.scene.terrain
    assert terrain is not None and terrain.env_origins is not None

    if env_ids is not None:
      self._refresh_env_jump_cache(env_ids)
      self._just_reset[env_ids] = False
      self._update_command_vector()
      return

    dt = getattr(self, "_dt_step", self._env.step_dt)
    if isinstance(dt, torch.Tensor):
      active_mask = dt > 0.0
      dt_vec = dt
    else:
      active_mask = ~self._just_reset
      dt_vec = torch.full((self.num_envs,), float(dt), device=self.device)

    reset_mask = self._just_reset | (~active_mask)
    if reset_mask.any():
      self._refresh_env_jump_cache(reset_mask.nonzero().flatten())
      self._just_reset[reset_mask] = False

    if active_mask.any():
      root_pos = self._asset.data.root_link_pos_w
      origins = terrain.env_origins
      progress = root_pos[:, 0] - origins[:, 0]
      self.max_progress_x[active_mask] = torch.maximum(
        self.max_progress_x[active_mask], progress[active_mask]
      )

      should_trigger = (
        active_mask
        & (~self.triggered)
        & (root_pos[:, 0] >= (self.gap_start_x_w - self.trigger_lead_m))
      )
      if should_trigger.any():
        self.triggered[should_trigger] = True
        self.trigger_timer_s[should_trigger] = float(self.cfg.trigger_pulse_s)

      decay_mask = active_mask & self.triggered & (self.trigger_timer_s > 0.0)
      if decay_mask.any():
        self.trigger_timer_s[decay_mask] = torch.clamp(
          self.trigger_timer_s[decay_mask] - dt_vec[decay_mask], min=0.0
        )

      self.left_launch_edge |= active_mask & (root_pos[:, 0] >= self.gap_start_x_w + 0.02)

      cos_max_tilt = math.cos(math.radians(self.cfg.max_landing_tilt_deg))
      upright_z = -self._asset.data.projected_gravity_b[:, 2]
      loaded_feet = self.loaded_foot_count()

      landed = (
        active_mask
        & (root_pos[:, 0] >= self.gap_end_x_w + self.cfg.landing_margin_x_m)
        & (torch.abs(root_pos[:, 1] - origins[:, 1]) <= self.deck_half_y)
        & (root_pos[:, 2] >= self.landing_z_w + self.cfg.min_landing_base_z_m)
        & (root_pos[:, 2] <= self.landing_z_w + self.cfg.max_landing_base_z_m)
        & (upright_z >= cos_max_tilt)
        & (loaded_feet >= self.cfg.min_landing_loaded_feet)
      )
      self.landed_on_far[active_mask] = landed[active_mask]
      self.ever_landed_across |= landed

      self.landing_hold_s = torch.where(
        landed,
        self.landing_hold_s + dt_vec,
        torch.where(active_mask, torch.zeros_like(self.landing_hold_s), self.landing_hold_s),
      )

      past_runout = root_pos[:, 0] >= (self.gap_end_x_w + self.cfg.completion_runout_x_m)
      self.completed |= (
        self.ever_landed_across
        & landed
        & ((self.landing_hold_s >= self.cfg.completion_hold_s) | past_runout)
      )

    self._update_command_vector()


def _get_jump_cmd(env: ManagerBasedRlEnv, command_name: str) -> CommandJumpCommand:
  term = env.command_manager.get_term(command_name)
  assert isinstance(term, CommandJumpCommand), (
    f"Expected CommandJumpCommand for '{command_name}', got {type(term).__name__}"
  )
  return term


##
# Privileged Critic Observation (Critic-ONLY — never added to blind Actor)
##


def jump_privileged_state(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Return 4D privileged jump geometry state for Critic ONLY.

  Features:
    0. Signed normalized distance to launch lip ``(gap_start_x - root_x) / 3.0``.
    1. Gap width ``gap_width_m``.
    2. Signed normalized distance to far landing edge ``(gap_end_x - root_x) / 3.0``.
    3. Normalized world vertical velocity ``root_vz / 3.0``.
  """
  cmd = _get_jump_cmd(env, command_name)
  asset: Entity = env.scene[asset_cfg.name]
  root_pos = asset.data.root_link_pos_w
  root_vz = asset.data.root_link_lin_vel_w[:, 2]

  dist_start = torch.clamp((cmd.gap_start_x_w - root_pos[:, 0]) / 3.0, -1.5, 1.5)
  gap_w = torch.clamp(cmd.gap_width_m, 0.0, 1.2)
  dist_end = torch.clamp((cmd.gap_end_x_w - root_pos[:, 0]) / 3.0, -1.5, 1.5)
  vz_norm = torch.clamp(root_vz / 3.0, -1.5, 1.5)
  return torch.stack((dist_start, gap_w, dist_end, vz_norm), dim=-1)


##
# Skill #3 Blind Commanded-Jump Rewards
##


def jump_forward_velocity(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  std: float = 0.35,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Symmetric world-+X velocity tracking to prevent uncontrolled pre-gap sprinting."""
  cmd = _get_jump_cmd(env, command_name)
  asset: Entity = env.scene[asset_cfg.name]
  vx = asset.data.root_link_lin_vel_w[:, 0]
  err = torch.abs(vx - cmd.target_vx)
  return torch.exp(-torch.square(err / max(std, 1e-4)))


def jump_takeoff_impulse(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Reward upward & forward ballistic launch impulse right after ``jump_trigger``."""
  cmd = _get_jump_cmd(env, command_name)
  asset: Entity = env.scene[asset_cfg.name]
  root_x = asset.data.root_link_pos_w[:, 0]
  root_vz = asset.data.root_link_lin_vel_w[:, 2]
  in_launch_zone = (
    cmd.triggered
    & (~cmd.ever_landed_across)
    & (root_x <= cmd.gap_end_x_w)
  )
  vz_score = torch.clamp(root_vz / 1.4, min=0.0, max=1.2)
  return torch.where(in_launch_zone, vz_score, torch.zeros_like(vz_score))


def jump_airborne_clearance(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Reward retracting feet above landing plane & keeping torso level over the pit."""
  cmd = _get_jump_cmd(env, command_name)
  asset: Entity = env.scene[asset_cfg.name]
  min_foot_z = cmd.foot_pos_w[:, :, 2].min(dim=-1).values - cmd.landing_z_w
  proj_g = asset.data.projected_gravity_b
  tilt_sq = torch.square(proj_g[:, 0]) + torch.square(proj_g[:, 1])
  clearance = torch.clamp((min_foot_z + 0.04) / 0.24, min=0.0, max=1.2)
  score = clearance * torch.exp(-4.0 * tilt_sq)
  return torch.where(cmd.airborne_over_gap, score, torch.zeros_like(score))


def jump_gap_cross_progress(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Dense progress reward across approach and gap edge toward far landing slab."""
  cmd = _get_jump_cmd(env, command_name)
  terrain = env.scene.terrain
  assert terrain is not None and terrain.env_origins is not None
  asset: Entity = env.scene[asset_cfg.name]
  span = torch.clamp((cmd.gap_end_x_w - terrain.env_origins[:, 0]) + 0.6, min=0.5)
  prog = torch.clamp((asset.data.root_link_pos_w[:, 0] - terrain.env_origins[:, 0]) / span, 0.0, 1.2)
  return torch.where(cmd.ever_landed_across, torch.ones_like(prog), prog)


def post_jump_landing_hold(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
) -> torch.Tensor:
  """Continuous positive reward while landed upright and supported on the far slab."""
  cmd = _get_jump_cmd(env, command_name)
  return cmd.landed_on_far.float()


def post_jump_soft_rebound(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Reward damped vertical velocity & level posture after touchdown for <=0.2s Skill #0 switch."""
  cmd = _get_jump_cmd(env, command_name)
  asset: Entity = env.scene[asset_cfg.name]
  proj_g = asset.data.projected_gravity_b
  tilt_sq = torch.square(proj_g[:, 0]) + torch.square(proj_g[:, 1])
  vz_sq = torch.square(asset.data.root_link_lin_vel_w[:, 2])
  score = torch.exp(-6.0 * tilt_sq - 1.5 * vz_sq)
  return torch.where(cmd.landed_on_far, score, torch.zeros_like(score))


def lateral_jump_corridor_centering(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Squared lateral deviation penalty from corridor centerline (use negative weight)."""
  terrain = env.scene.terrain
  assert terrain is not None and terrain.env_origins is not None
  asset: Entity = env.scene[asset_cfg.name]
  lat_err = asset.data.root_link_pos_w[:, 1] - terrain.env_origins[:, 1]
  return torch.clamp(torch.square(lat_err), max=4.0)


##
# Terminations & Curriculum
##


def fell_into_gap(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  min_rel_z_m: float = -0.15,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Terminate immediately if base drops into the recessed gap below launch plane."""
  cmd = _get_jump_cmd(env, command_name)
  asset: Entity = env.scene[asset_cfg.name]
  return asset.data.root_link_pos_w[:, 2] < (cmd.landing_z_w + float(min_rel_z_m))


def out_of_jump_corridor(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  margin_y_m: float = 0.25,
  back_escape_m: float = 1.20,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Terminate on lateral exit, backward retreat, or unlanded escape past patch end."""
  cmd = _get_jump_cmd(env, command_name)
  terrain = env.scene.terrain
  assert terrain is not None and terrain.env_origins is not None
  asset: Entity = env.scene[asset_cfg.name]
  pos = asset.data.root_link_pos_w
  origins = terrain.env_origins
  too_far_lat = torch.abs(pos[:, 1] - origins[:, 1]) > (cmd.deck_half_y + margin_y_m)
  too_far_back = pos[:, 0] < (origins[:, 0] - back_escape_m)
  too_far_fwd_unlanded = (~cmd.ever_landed_across) & (pos[:, 0] > (cmd.landing_end_x_w - 0.15))
  return too_far_lat | too_far_back | too_far_fwd_unlanded


def jump_completed_timeout(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  runout_hold_s: float = 1.50,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Gracefully truncate (time_out=True) after crossing & holding stable on far slab."""
  cmd = _get_jump_cmd(env, command_name)
  asset: Entity = env.scene[asset_cfg.name]
  at_end = cmd.ever_landed_across & (asset.data.root_link_pos_w[:, 0] >= (cmd.landing_end_x_w - 0.35))
  return (cmd.completed & (cmd.landing_hold_s >= runout_hold_s)) | at_end


def _resolve_env_ids(
  env: ManagerBasedRlEnv, env_ids: torch.Tensor | slice | None
) -> torch.Tensor:
  all_env_ids = torch.arange(env.num_envs, device=env.device)
  if env_ids is None:
    return all_env_ids
  if isinstance(env_ids, slice):
    return all_env_ids[env_ids]
  return env_ids


def _catalog_mean_gap_width(cmd: CommandJumpCommand, terrain: object) -> torch.Tensor:
  if cmd._catalog is not None and getattr(terrain, "terrain_levels", None) is not None:
    widths = cmd._catalog.gap_width[terrain.terrain_levels, terrain.terrain_types]
    return torch.mean(widths)
  return torch.mean(cmd.gap_width_m)


def jump_terrain_levels(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | slice | None,
  command_name: str = "twist",
  replay_prob: float = 0.15,
  top_stay_prob: float = 0.60,
  demote_margin_x_m: float = 0.25,
) -> dict[str, torch.Tensor]:
  """Frontier-mastery & anti-forgetting curriculum for blind commanded gap widths."""
  terrain = env.scene.terrain
  assert terrain is not None and terrain.terrain_origins is not None
  assert terrain.env_origins is not None
  cmd = _get_jump_cmd(env, command_name)
  resolved_ids = _resolve_env_ids(env, env_ids)

  if env.common_step_counter == 0 or len(resolved_ids) == 0:
    levels = terrain.terrain_levels.float()
    return {
      "mean_level": torch.mean(levels),
      "max_level": torch.max(levels),
      "mean_gap_width_m": _catalog_mean_gap_width(cmd, terrain),
    }

  cur = terrain.terrain_levels[resolved_ids]
  max_lvl = max(int(terrain.max_terrain_level) - 1, 0)
  n = len(resolved_ids)
  device = cur.device

  crossed_or_done = cmd.completed[resolved_ids] | cmd.ever_landed_across[resolved_ids]
  start_x_rel = cmd.gap_start_x_w[resolved_ids] - terrain.env_origins[resolved_ids, 0]
  failed_before_cross = (~crossed_or_done) & (
    cmd.max_progress_x[resolved_ids] < (start_x_rel - demote_margin_x_m + cmd.gap_width_m[resolved_ids])
  )

  u_act = torch.rand(n, device=device)
  u_samp = torch.rand(n, device=device)
  new_levels = cur.clone()

  up_mid = crossed_or_done & (cur < max_lvl)
  replay_mid = up_mid & (u_act < replay_prob)
  advance_mid = up_mid & (~replay_mid)
  replay_mid_lvl = (u_samp * (cur + 1).float()).long()
  new_levels = torch.where(advance_mid, cur + 1, new_levels)
  new_levels = torch.where(replay_mid, replay_mid_lvl, new_levels)

  at_top = crossed_or_done & (cur >= max_lvl)
  stay_top = at_top & (u_act < top_stay_prob)
  replay_top = at_top & (~stay_top)
  replay_top_lvl = (
    (u_samp * float(max_lvl)).long() if max_lvl > 0 else torch.zeros_like(cur)
  )
  new_levels = torch.where(stay_top, torch.full_like(cur, max_lvl), new_levels)
  new_levels = torch.where(replay_top, replay_top_lvl, new_levels)

  do_demote = failed_before_cross & (cur > 0)
  new_levels = torch.where(do_demote, cur - 1, new_levels)

  new_levels = torch.clamp(new_levels, 0, max_lvl)
  terrain.terrain_levels[resolved_ids] = new_levels
  terrain.env_origins[resolved_ids] = terrain.terrain_origins[
    new_levels, terrain.terrain_types[resolved_ids]
  ]

  levels = terrain.terrain_levels.float()
  return {
    "mean_level": torch.mean(levels),
    "max_level": torch.max(levels),
    "mean_gap_width_m": _catalog_mean_gap_width(cmd, terrain),
  }
