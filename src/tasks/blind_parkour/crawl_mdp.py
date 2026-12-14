"""MDP terms for Stage 3A Skill #4: blind pure-proprioceptive low-clearance crawl.

Encodes discrete crawl depth command ``crouch_depth_m = nominal_base_z_m - target_crawl_z_m``
solely inside ``command[:, 1]`` while ``crouch_active`` (approach lead before overhead beam
through tunnel exit tail), returning to ``0.0`` before entry and after exit so the 47D x 24
actor observation and 42D Causal TCN + 16D aux_state backbone remain bit-compatible with
frozen Skill #0.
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

from .crawl_terrains import (
  CrawlCatalog,
  parse_crawl_catalog_from_mjmodel,
)
from .terrains import DEFAULT_PATCH_SIZE, DEFAULT_SPAWN_X_M

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


DEFAULT_FOOT_SITE_NAMES: tuple[str, ...] = ("FR", "FL", "RR", "RL")
_DEFAULT_ROBOT_CFG = SceneEntityCfg("robot")


@dataclass(kw_only=True)
class CommandCrawlCommandCfg(CommandTermCfg):
  """Maintains discrete crawl crouch depth command & tunnel traversal state."""

  entity_name: str = "robot"
  foot_site_names: tuple[str, ...] = DEFAULT_FOOT_SITE_NAMES
  foot_sensor_name: str = "feet_ground_contact"
  patch_size: tuple[float, float] = DEFAULT_PATCH_SIZE
  spawn_x_m: float = DEFAULT_SPAWN_X_M
  target_vx_range: tuple[float, float] = (0.45, 0.75)
  heading_stiffness: float = 0.5
  max_yaw_rate_cmd: float = 0.8
  nominal_base_z_m: float = 0.32
  clearance_margin_m: float = 0.08
  min_target_crawl_z_m: float = 0.175
  max_target_crawl_z_m: float = 0.26
  pre_crouch_lead_range_m: tuple[float, float] = (0.45, 0.70)
  eval_pre_crouch_lead_m: float = 0.55
  post_crouch_tail_m: float = 0.35
  deterministic_trigger: bool = False
  exit_margin_x_m: float = 0.35
  min_standup_base_z_m: float = 0.25
  max_standup_base_z_m: float = 0.40
  max_standup_tilt_deg: float = 20.0
  min_standup_loaded_feet: int = 2
  completion_runout_x_m: float = 1.40
  completion_hold_s: float = 0.75

  def build(self, env: ManagerBasedRlEnv) -> CommandCrawlCommand:
    return CommandCrawlCommand(self, env)


class CommandCrawlCommand(CommandTerm):
  """Issues bounded ``crouch_depth_m`` command in ``command[:, 1]`` and tracks tunnel progress."""

  cfg: CommandCrawlCommandCfg

  def __init__(self, cfg: CommandCrawlCommandCfg, env: ManagerBasedRlEnv) -> None:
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
    self.pre_crouch_lead_m = torch.full((n,), float(cfg.eval_pre_crouch_lead_m), device=dev)
    self._command = torch.zeros(n, 3, device=dev)

    self.tunnel_start_x_w = torch.zeros(n, device=dev)
    self.tunnel_end_x_w = torch.zeros(n, device=dev)
    self.clearance_z_w = torch.zeros(n, device=dev)
    self.deck_z_w = torch.zeros(n, device=dev)
    self.deck_end_x_w = torch.zeros(n, device=dev)
    self.deck_half_y = torch.zeros(n, device=dev)
    self.target_crawl_z_m = torch.full((n,), float(cfg.nominal_base_z_m), device=dev)
    self.crouch_depth_m = torch.zeros(n, device=dev)

    self.crouch_active = torch.zeros(n, device=dev, dtype=torch.bool)
    self.ever_entered_crawl = torch.zeros(n, device=dev, dtype=torch.bool)
    self.ever_exited_tunnel = torch.zeros(n, device=dev, dtype=torch.bool)
    self.stood_up_after_exit = torch.zeros(n, device=dev, dtype=torch.bool)
    self.standup_hold_s = torch.zeros(n, device=dev)
    self.completed = torch.zeros(n, device=dev, dtype=torch.bool)
    self.max_progress_x = torch.zeros(n, device=dev)
    self._just_reset = torch.ones(n, device=dev, dtype=torch.bool)
    self._dt_step: float | torch.Tensor = env.step_dt

    self._catalog: CrawlCatalog | None = None

    super().__init__(cfg, env)

    self._build_catalog_from_mjmodel()
    self._refresh_env_crawl_cache(torch.arange(self.num_envs, device=self.device))

    self.metrics["progress_x"] = torch.zeros(n, device=dev)
    self.metrics["clearance_m"] = torch.zeros(n, device=dev)
    self.metrics["crouched"] = torch.zeros(n, device=dev)
    self.metrics["exited"] = torch.zeros(n, device=dev)
    self.metrics["completed"] = torch.zeros(n, device=dev)

  def _build_catalog_from_mjmodel(self) -> None:
    terrain = self._env.scene.terrain
    if terrain is None or terrain.terrain_origins is None:
      raise RuntimeError(
        "CommandCrawlCommand requires a generated TerrainEntity with terrain_origins."
      )
    self._catalog = parse_crawl_catalog_from_mjmodel(
      self._env.sim.mj_model,
      terrain.terrain_origins,
      self.cfg.patch_size,
      spawn_x_m=self.cfg.spawn_x_m,
      device=self.device,
    )

  def _refresh_env_crawl_cache(self, env_ids: torch.Tensor) -> None:
    if len(env_ids) == 0 or self._catalog is None:
      return
    terrain = self._env.scene.terrain
    assert terrain is not None and terrain.env_origins is not None
    levels = terrain.terrain_levels[env_ids]
    types = terrain.terrain_types[env_ids]
    origins = terrain.env_origins[env_ids]

    self.tunnel_start_x_w[env_ids] = (
      origins[:, 0] + self._catalog.tunnel_start_x_rel[levels, types]
    )
    self.tunnel_end_x_w[env_ids] = (
      origins[:, 0] + self._catalog.tunnel_end_x_rel[levels, types]
    )
    self.deck_z_w[env_ids] = origins[:, 2]
    self.clearance_z_w[env_ids] = (
      origins[:, 2] + self._catalog.clearance_z[levels, types]
    )
    self.deck_end_x_w[env_ids] = (
      origins[:, 0] + self._catalog.deck_end_x_rel[levels, types]
    )
    self.deck_half_y[env_ids] = self._catalog.deck_half_y[levels, types]

    target_rel_z = torch.clamp(
      (self.clearance_z_w[env_ids] - self.deck_z_w[env_ids]) - self.cfg.clearance_margin_m,
      min=self.cfg.min_target_crawl_z_m,
      max=self.cfg.max_target_crawl_z_m,
    )
    self.target_crawl_z_m[env_ids] = target_rel_z
    self.crouch_depth_m[env_ids] = torch.clamp(
      self.cfg.nominal_base_z_m - target_rel_z, min=0.0, max=0.16
    )

  @property
  def command(self) -> torch.Tensor:
    return self._command

  def loaded_foot_count(self) -> torch.Tensor:
    sensor: ContactSensor = self._env.scene[self.cfg.foot_sensor_name]
    data = sensor.data
    assert data.found is not None
    return (data.found > 0).reshape(self.num_envs, -1).sum(dim=-1)

  def compute(
    self, dt: float | torch.Tensor, env_ids: torch.Tensor | None = None
  ) -> None:
    self._dt_step = dt
    super().compute(dt, env_ids)

  def _update_metrics(self) -> None:
    self.metrics["progress_x"][:] = self.max_progress_x
    self.metrics["clearance_m"][:] = self.clearance_z_w - self.deck_z_w
    self.metrics["crouched"][:] = self.ever_entered_crawl.float()
    self.metrics["exited"][:] = self.ever_exited_tunnel.float()
    self.metrics["completed"][:] = self.completed.float()

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    if len(env_ids) == 0:
      return
    self._refresh_env_crawl_cache(env_ids)
    self.crouch_active[env_ids] = False
    self.ever_entered_crawl[env_ids] = False
    self.ever_exited_tunnel[env_ids] = False
    self.stood_up_after_exit[env_ids] = False
    self.standup_hold_s[env_ids] = 0.0
    self.completed[env_ids] = False
    self.max_progress_x[env_ids] = 0.0
    self._just_reset[env_ids] = True

    lo, hi = self.cfg.target_vx_range
    terrain = self._env.scene.terrain
    assert terrain is not None
    level_frac = terrain.terrain_levels[env_ids].float() / max(
      int(terrain.max_terrain_level) - 1, 1
    )
    eff_lo = lo + 0.15 * level_frac * (hi - lo)
    eff_hi = (lo + 0.50 * (hi - lo)) + 0.50 * level_frac * (hi - lo)
    u = torch.rand(len(env_ids), device=self.device)
    self.target_vx[env_ids] = eff_lo + u * (eff_hi - eff_lo)

    if self.cfg.deterministic_trigger:
      self.pre_crouch_lead_m[env_ids] = float(self.cfg.eval_pre_crouch_lead_m)
    else:
      lead_lo, lead_hi = self.cfg.pre_crouch_lead_range_m
      u_lead = torch.rand(len(env_ids), device=self.device)
      self.pre_crouch_lead_m[env_ids] = lead_lo + u_lead * (lead_hi - lead_lo)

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
      self.crouch_active, self.crouch_depth_m, torch.zeros_like(self.crouch_depth_m)
    )
    self._command[:, 2] = yaw_cmd

  def _update_command(self, env_ids: torch.Tensor | None) -> None:
    terrain = self._env.scene.terrain
    assert terrain is not None and terrain.env_origins is not None

    if env_ids is not None:
      self._refresh_env_crawl_cache(env_ids)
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
      self._refresh_env_crawl_cache(reset_mask.nonzero().flatten())
      self._just_reset[reset_mask] = False

    if active_mask.any():
      root_pos = self._asset.data.root_link_pos_w
      origins = terrain.env_origins
      progress = root_pos[:, 0] - origins[:, 0]
      self.max_progress_x[active_mask] = torch.maximum(
        self.max_progress_x[active_mask], progress[active_mask]
      )

      in_crouch_window = (
        active_mask
        & (root_pos[:, 0] >= (self.tunnel_start_x_w - self.pre_crouch_lead_m))
        & (root_pos[:, 0] <= (self.tunnel_end_x_w + self.cfg.post_crouch_tail_m))
      )
      self.crouch_active[active_mask] = in_crouch_window[active_mask]
      self.ever_entered_crawl |= in_crouch_window

      exited = (
        active_mask
        & self.ever_entered_crawl
        & (root_pos[:, 0] >= (self.tunnel_end_x_w + self.cfg.exit_margin_x_m))
        & (torch.abs(root_pos[:, 1] - origins[:, 1]) <= self.deck_half_y)
      )
      self.ever_exited_tunnel |= exited

      cos_max_tilt = math.cos(math.radians(self.cfg.max_standup_tilt_deg))
      upright_z = -self._asset.data.projected_gravity_b[:, 2]
      loaded_feet = self.loaded_foot_count()
      rel_z = root_pos[:, 2] - self.deck_z_w
      stood_up = (
        exited
        & (rel_z >= self.cfg.min_standup_base_z_m)
        & (rel_z <= self.cfg.max_standup_base_z_m)
        & (upright_z >= cos_max_tilt)
        & (loaded_feet >= self.cfg.min_standup_loaded_feet)
      )
      self.stood_up_after_exit[active_mask] = stood_up[active_mask]

      self.standup_hold_s = torch.where(
        stood_up,
        self.standup_hold_s + dt_vec,
        torch.where(active_mask, torch.zeros_like(self.standup_hold_s), self.standup_hold_s),
      )

      past_runout = root_pos[:, 0] >= (self.tunnel_end_x_w + self.cfg.completion_runout_x_m)
      self.completed |= (
        self.ever_exited_tunnel
        & stood_up
        & ((self.standup_hold_s >= self.cfg.completion_hold_s) | past_runout)
      )

    self._update_command_vector()


def _get_crawl_cmd(env: ManagerBasedRlEnv, command_name: str) -> CommandCrawlCommand:
  term = env.command_manager.get_term(command_name)
  assert isinstance(term, CommandCrawlCommand), (
    f"Expected CommandCrawlCommand for '{command_name}', got {type(term).__name__}"
  )
  return term


##
# Privileged Critic Observation (Critic-ONLY — never added to blind Actor)
##


def crawl_privileged_state(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Return 4D privileged tunnel clearance geometry state for Critic ONLY.

  Features:
    0. Signed normalized distance to tunnel entry ``(tunnel_start_x - root_x) / 3.0``.
    1. Overhead clearance ``clearance_z_w - deck_z_w``.
    2. Signed normalized distance to tunnel exit ``(tunnel_end_x - root_x) / 3.0``.
    3. Signed headroom margin ``(clearance_z_w - (root_z + 0.060))``.
  """
  cmd = _get_crawl_cmd(env, command_name)
  asset: Entity = env.scene[asset_cfg.name]
  root_pos = asset.data.root_link_pos_w

  dist_start = torch.clamp((cmd.tunnel_start_x_w - root_pos[:, 0]) / 3.0, -1.5, 1.5)
  clearance = torch.clamp(cmd.clearance_z_w - cmd.deck_z_w, 0.0, 1.0)
  dist_end = torch.clamp((cmd.tunnel_end_x_w - root_pos[:, 0]) / 3.0, -1.5, 1.5)
  headroom = torch.clamp(cmd.clearance_z_w - (root_pos[:, 2] + 0.060), -0.5, 1.0)
  return torch.stack((dist_start, clearance, dist_end, headroom), dim=-1)


##
# Skill #4 Blind Commanded-Crawl Rewards
##


def crawl_forward_velocity(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  std: float = 0.25,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Symmetric world-+X velocity tracking inside and outside the crawl tunnel."""
  cmd = _get_crawl_cmd(env, command_name)
  asset: Entity = env.scene[asset_cfg.name]
  vx = asset.data.root_link_lin_vel_w[:, 0]
  err = torch.abs(vx - cmd.target_vx)
  return torch.exp(-torch.square(err / max(std, 1e-4)))


def crawl_target_height_tracking(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  std: float = 0.045,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Track ``target_crawl_z_m`` while crouching and ``nominal_base_z_m`` outside."""
  cmd = _get_crawl_cmd(env, command_name)
  asset: Entity = env.scene[asset_cfg.name]
  rel_z = asset.data.root_link_pos_w[:, 2] - cmd.deck_z_w
  target_rel_z = torch.where(
    cmd.crouch_active,
    cmd.target_crawl_z_m,
    torch.full_like(cmd.target_crawl_z_m, cmd.cfg.nominal_base_z_m),
  )
  return torch.exp(-torch.square((rel_z - target_rel_z) / max(std, 1e-4)))


def crawl_tunnel_progress(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Dense world-+X progress across approach and overhead tunnel toward open runout."""
  cmd = _get_crawl_cmd(env, command_name)
  terrain = env.scene.terrain
  assert terrain is not None and terrain.env_origins is not None
  asset: Entity = env.scene[asset_cfg.name]
  span = torch.clamp((cmd.tunnel_end_x_w - terrain.env_origins[:, 0]) + 0.6, min=0.5)
  prog = torch.clamp(
    (asset.data.root_link_pos_w[:, 0] - terrain.env_origins[:, 0]) / span, 0.0, 1.2
  )
  return torch.where(cmd.ever_exited_tunnel, torch.ones_like(prog), prog)


def crawl_posture_leveling(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Reward level torso orientation and calm roll/pitch angular velocity during crawl."""
  asset: Entity = env.scene[asset_cfg.name]
  proj_g = asset.data.projected_gravity_b
  tilt_sq = torch.square(proj_g[:, 0]) + torch.square(proj_g[:, 1])
  ang_xy_sq = torch.sum(torch.square(asset.data.root_link_ang_vel_b[:, :2]), dim=-1)
  return torch.exp(-5.0 * tilt_sq - 0.15 * ang_xy_sq)


def crawl_overhead_clearance_margin(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Penalize encroachment near overhead beam bottom ``(base_z + 0.060) > clearance - 0.015``."""
  cmd = _get_crawl_cmd(env, command_name)
  asset: Entity = env.scene[asset_cfg.name]
  pos = asset.data.root_link_pos_w
  in_tunnel = (pos[:, 0] >= cmd.tunnel_start_x_w - 0.15) & (
    pos[:, 0] <= cmd.tunnel_end_x_w + 0.15
  )
  roof_top = pos[:, 2] + 0.060
  safe_ceiling = cmd.clearance_z_w - 0.015
  violation = torch.clamp(roof_top - safe_ceiling, min=0.0)
  pen = torch.clamp(violation / 0.05, max=2.0)
  return torch.where(in_tunnel, pen, torch.zeros_like(pen))


def post_crawl_standup_hold(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
) -> torch.Tensor:
  """Continuous positive reward while stood up and balanced past tunnel exit."""
  cmd = _get_crawl_cmd(env, command_name)
  return cmd.stood_up_after_exit.float()


def lateral_crawl_corridor_centering(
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


def out_of_crawl_corridor(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  margin_y_m: float = 0.25,
  back_escape_m: float = 1.20,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Terminate on lateral corridor exit, backward retreat, or escaping un-crouched."""
  cmd = _get_crawl_cmd(env, command_name)
  terrain = env.scene.terrain
  assert terrain is not None and terrain.env_origins is not None
  asset: Entity = env.scene[asset_cfg.name]
  pos = asset.data.root_link_pos_w
  origins = terrain.env_origins
  too_far_lat = torch.abs(pos[:, 1] - origins[:, 1]) > (cmd.deck_half_y + margin_y_m)
  too_far_back = pos[:, 0] < (origins[:, 0] - back_escape_m)
  too_far_fwd_unexited = (~cmd.ever_exited_tunnel) & (pos[:, 0] > (cmd.deck_end_x_w - 0.15))
  return too_far_lat | too_far_back | too_far_fwd_unexited


def crawl_completed_timeout(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  runout_hold_s: float = 1.50,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Gracefully truncate (time_out=True) after tunnel exit & upright stand-up hold."""
  cmd = _get_crawl_cmd(env, command_name)
  asset: Entity = env.scene[asset_cfg.name]
  at_end = cmd.ever_exited_tunnel & (
    asset.data.root_link_pos_w[:, 0] >= (cmd.deck_end_x_w - 0.35)
  )
  return (cmd.completed & (cmd.standup_hold_s >= runout_hold_s)) | at_end


def _resolve_env_ids(
  env: ManagerBasedRlEnv, env_ids: torch.Tensor | slice | None
) -> torch.Tensor:
  all_env_ids = torch.arange(env.num_envs, device=env.device)
  if env_ids is None:
    return all_env_ids
  if isinstance(env_ids, slice):
    return all_env_ids[env_ids]
  return env_ids


def _catalog_mean_clearance(cmd: CommandCrawlCommand, terrain: object) -> torch.Tensor:
  if cmd._catalog is not None and getattr(terrain, "terrain_levels", None) is not None:
    clearances = cmd._catalog.clearance_z[terrain.terrain_levels, terrain.terrain_types]
    return torch.mean(clearances)
  return torch.mean(cmd.clearance_z_w - cmd.deck_z_w)


def crawl_terrain_levels(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | slice | None,
  command_name: str = "twist",
  replay_prob: float = 0.15,
  top_stay_prob: float = 0.60,
  demote_margin_x_m: float = 0.25,
) -> dict[str, torch.Tensor]:
  """Frontier-mastery & anti-forgetting curriculum for blind overhead crawl clearances."""
  terrain = env.scene.terrain
  assert terrain is not None and terrain.terrain_origins is not None
  assert terrain.env_origins is not None
  cmd = _get_crawl_cmd(env, command_name)
  resolved_ids = _resolve_env_ids(env, env_ids)

  if env.common_step_counter == 0 or len(resolved_ids) == 0:
    levels = terrain.terrain_levels.float()
    return {
      "mean_level": torch.mean(levels),
      "max_level": torch.max(levels),
      "mean_clearance_m": _catalog_mean_clearance(cmd, terrain),
    }

  cur = terrain.terrain_levels[resolved_ids]
  max_lvl = max(int(terrain.max_terrain_level) - 1, 0)
  n = len(resolved_ids)
  device = cur.device

  exited_or_done = cmd.completed[resolved_ids] | cmd.ever_exited_tunnel[resolved_ids]
  end_x_rel = cmd.tunnel_end_x_w[resolved_ids] - terrain.env_origins[resolved_ids, 0]
  failed_before_exit = (~exited_or_done) & (
    cmd.max_progress_x[resolved_ids] < (end_x_rel - demote_margin_x_m)
  )

  u_act = torch.rand(n, device=device)
  u_samp = torch.rand(n, device=device)
  new_levels = cur.clone()

  up_mid = exited_or_done & (cur < max_lvl)
  replay_mid = up_mid & (u_act < replay_prob)
  advance_mid = up_mid & (~replay_mid)
  replay_mid_lvl = (u_samp * (cur + 1).float()).long()
  new_levels = torch.where(advance_mid, cur + 1, new_levels)
  new_levels = torch.where(replay_mid, replay_mid_lvl, new_levels)

  at_top = exited_or_done & (cur >= max_lvl)
  stay_top = at_top & (u_act < top_stay_prob)
  replay_top = at_top & (~stay_top)
  replay_top_lvl = (
    (u_samp * float(max_lvl)).long() if max_lvl > 0 else torch.zeros_like(cur)
  )
  new_levels = torch.where(stay_top, torch.full_like(cur, max_lvl), new_levels)
  new_levels = torch.where(replay_top, replay_top_lvl, new_levels)

  do_demote = failed_before_exit & (cur > 0)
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
    "mean_clearance_m": _catalog_mean_clearance(cmd, terrain),
  }
