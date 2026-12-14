"""MDP terms for Stage 3A Skill #2: blind pure-proprioceptive drop-down recovery.

Contains:
- ``DropRecoveryCommandCfg`` / ``DropRecoveryCommand`` registered under ``"twist"``
  so the 47D x 24 actor interface remains bit-compatible with frozen Skill #0.
- ``drop_privileged_state`` (4D critic-only privileged geometry/vertical state).
- 8 task-specific drop commit, airborne leveling, impact absorption, and landing
  stabilization rewards.
- ``out_of_drop_corridor``, ``drop_completed_timeout``, and
  ``drop_recovery_terrain_levels`` curriculum.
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

from .drop_terrains import (
  DropCatalog,
  parse_drop_catalog_from_mjmodel,
)
from .terrains import DEFAULT_PATCH_SIZE, DEFAULT_SPAWN_X_M

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


DEFAULT_FOOT_SITE_NAMES: tuple[str, ...] = ("FR", "FL", "RR", "RL")
_DEFAULT_ROBOT_CFG = SceneEntityCfg("robot")


@dataclass(kw_only=True)
class DropRecoveryCommandCfg(CommandTermCfg):
  """Tracks approach/drop/landing-recovery progress against compiled geometry."""

  entity_name: str = "robot"
  foot_site_names: tuple[str, ...] = DEFAULT_FOOT_SITE_NAMES
  foot_sensor_name: str = "feet_ground_contact"
  patch_size: tuple[float, float] = DEFAULT_PATCH_SIZE
  spawn_x_m: float = DEFAULT_SPAWN_X_M
  target_vx_range: tuple[float, float] = (0.45, 0.85)
  heading_stiffness: float = 0.5
  max_yaw_rate_cmd: float = 0.8
  landing_margin_x_m: float = 0.25
  min_landing_base_z_m: float = 0.16
  max_landing_base_z_m: float = 0.48
  max_landing_tilt_deg: float = 30.0
  min_landing_loaded_feet: int = 2
  completion_runout_x_m: float = 1.40
  completion_hold_s: float = 0.75

  def build(self, env: ManagerBasedRlEnv) -> DropRecoveryCommand:
    return DropRecoveryCommand(self, env)


class DropRecoveryCommand(CommandTerm):
  """Maintains drop edge geometry and landing state without actor leakage."""

  cfg: DropRecoveryCommandCfg

  def __init__(self, cfg: DropRecoveryCommandCfg, env: ManagerBasedRlEnv) -> None:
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
    self._command = torch.zeros(n, 3, device=dev)

    self.edge_x_w = torch.zeros(n, device=dev)
    self.drop_height_m = torch.zeros(n, device=dev)
    self.landing_z_w = torch.zeros(n, device=dev)
    self.landing_end_x_w = torch.zeros(n, device=dev)
    self.landing_half_y = torch.zeros(n, device=dev)

    self.left_launch_edge = torch.zeros(n, device=dev, dtype=torch.bool)
    self.ever_landed = torch.zeros(n, device=dev, dtype=torch.bool)
    self.landed_on_lower = torch.zeros(n, device=dev, dtype=torch.bool)
    self.landing_hold_s = torch.zeros(n, device=dev)
    self.completed = torch.zeros(n, device=dev, dtype=torch.bool)
    self.max_progress_x = torch.zeros(n, device=dev)
    self._just_reset = torch.ones(n, device=dev, dtype=torch.bool)
    self._dt_step: float | torch.Tensor = env.step_dt

    self._catalog: DropCatalog | None = None

    super().__init__(cfg, env)

    self._build_catalog_from_mjmodel()
    self._refresh_env_drop_cache(torch.arange(self.num_envs, device=self.device))

    self.metrics["progress_x"] = torch.zeros(n, device=dev)
    self.metrics["drop_height_m"] = torch.zeros(n, device=dev)
    self.metrics["landed"] = torch.zeros(n, device=dev)
    self.metrics["completed"] = torch.zeros(n, device=dev)

  def _build_catalog_from_mjmodel(self) -> None:
    terrain = self._env.scene.terrain
    if terrain is None or terrain.terrain_origins is None:
      raise RuntimeError(
        "DropRecoveryCommand requires a generated TerrainEntity with terrain_origins."
      )
    self._catalog = parse_drop_catalog_from_mjmodel(
      self._env.sim.mj_model,
      terrain.terrain_origins,
      self.cfg.patch_size,
      spawn_x_m=self.cfg.spawn_x_m,
      device=self.device,
    )

  def _refresh_env_drop_cache(self, env_ids: torch.Tensor) -> None:
    if len(env_ids) == 0 or self._catalog is None:
      return
    terrain = self._env.scene.terrain
    assert terrain is not None and terrain.env_origins is not None
    levels = terrain.terrain_levels[env_ids]
    types = terrain.terrain_types[env_ids]
    origins = terrain.env_origins[env_ids]

    self.edge_x_w[env_ids] = origins[:, 0] + self._catalog.edge_x_rel[levels, types]
    self.drop_height_m[env_ids] = self._catalog.drop_height[levels, types]
    self.landing_z_w[env_ids] = origins[:, 2] + self._catalog.landing_z_rel[levels, types]
    self.landing_end_x_w[env_ids] = (
      origins[:, 0] + self._catalog.landing_end_x_rel[levels, types]
    )
    self.landing_half_y[env_ids] = self._catalog.landing_half_y[levels, types]

  @property
  def command(self) -> torch.Tensor:
    return self._command

  @property
  def foot_pos_w(self) -> torch.Tensor:
    """[B, 4, 3] foot positions ordered ``(FR, FL, RR, RL)``."""
    return self._asset.data.site_pos_w[:, self._foot_site_ids, :]

  def loaded_foot_count(self) -> torch.Tensor:
    sensor: ContactSensor = self._env.scene[self.cfg.foot_sensor_name]
    data = sensor.data
    assert data.found is not None
    return (data.found > 0).reshape(self.num_envs, -1).sum(dim=-1)

  @property
  def airborne_off_edge(self) -> torch.Tensor:
    """True when robot has crossed cliff edge and is descending prior to recovery."""
    root_pos = self._asset.data.root_link_pos_w
    loaded = self.loaded_foot_count()
    return (
      self.left_launch_edge
      & (~self.ever_landed)
      & ((loaded <= 2) | (root_pos[:, 2] > self.landing_z_w + 0.36))
    )

  def compute(
    self, dt: float | torch.Tensor, env_ids: torch.Tensor | None = None
  ) -> None:
    self._dt_step = dt
    super().compute(dt, env_ids)

  def _update_metrics(self) -> None:
    self.metrics["progress_x"][:] = self.max_progress_x
    self.metrics["drop_height_m"][:] = self.drop_height_m
    self.metrics["landed"][:] = self.ever_landed.float()
    self.metrics["completed"][:] = self.completed.float()

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    if len(env_ids) == 0:
      return
    self._refresh_env_drop_cache(env_ids)
    self.left_launch_edge[env_ids] = False
    self.ever_landed[env_ids] = False
    self.landed_on_lower[env_ids] = False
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
    self._command[:, 1] = 0.0
    self._command[:, 2] = yaw_cmd

  def _update_command(self, env_ids: torch.Tensor | None) -> None:
    self._update_command_vector()
    terrain = self._env.scene.terrain
    assert terrain is not None and terrain.env_origins is not None

    if env_ids is not None:
      self._refresh_env_drop_cache(env_ids)
      self._just_reset[env_ids] = False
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
      self._refresh_env_drop_cache(reset_mask.nonzero().flatten())
      self._just_reset[reset_mask] = False

    if not active_mask.any():
      return

    root_pos = self._asset.data.root_link_pos_w
    origins = terrain.env_origins
    progress = root_pos[:, 0] - origins[:, 0]
    self.max_progress_x[active_mask] = torch.maximum(
      self.max_progress_x[active_mask], progress[active_mask]
    )

    self.left_launch_edge |= active_mask & (root_pos[:, 0] >= self.edge_x_w + 0.05)

    cos_max_tilt = math.cos(math.radians(self.cfg.max_landing_tilt_deg))
    upright_z = -self._asset.data.projected_gravity_b[:, 2]
    loaded_feet = self.loaded_foot_count()

    landed = (
      active_mask
      & (root_pos[:, 0] >= self.edge_x_w + self.cfg.landing_margin_x_m)
      & (torch.abs(root_pos[:, 1] - origins[:, 1]) <= self.landing_half_y)
      & (root_pos[:, 2] >= self.landing_z_w + self.cfg.min_landing_base_z_m)
      & (root_pos[:, 2] <= self.landing_z_w + self.cfg.max_landing_base_z_m)
      & (upright_z >= cos_max_tilt)
      & (loaded_feet >= self.cfg.min_landing_loaded_feet)
    )
    self.landed_on_lower[active_mask] = landed[active_mask]
    self.ever_landed |= landed

    self.landing_hold_s = torch.where(
      landed,
      self.landing_hold_s + dt_vec,
      torch.where(active_mask, torch.zeros_like(self.landing_hold_s), self.landing_hold_s),
    )

    past_runout = root_pos[:, 0] >= (self.edge_x_w + self.cfg.completion_runout_x_m)
    self.completed |= (
      self.ever_landed
      & landed
      & ((self.landing_hold_s >= self.cfg.completion_hold_s) | past_runout)
    )


def _get_drop_cmd(env: ManagerBasedRlEnv, command_name: str) -> DropRecoveryCommand:
  term = env.command_manager.get_term(command_name)
  assert isinstance(term, DropRecoveryCommand), (
    f"Expected DropRecoveryCommand for '{command_name}', got {type(term).__name__}"
  )
  return term


##
# Privileged Critic Observation (Critic-ONLY — never added to blind Actor)
##


def drop_privileged_state(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Return 4D privileged drop geometry state for Critic ONLY.

  Features:
    0. Signed normalized longitudinal distance to drop cliff ``(edge_x - root_x) / 3.0``.
    1. Drop height ``drop_height_m``.
    2. Base elevation above nominal lower landing height ``root_z - (landing_z + 0.30)``.
    3. Normalized world vertical velocity ``root_vz / 3.0``.
  """
  cmd = _get_drop_cmd(env, command_name)
  asset: Entity = env.scene[asset_cfg.name]
  root_pos = asset.data.root_link_pos_w
  root_vz = asset.data.root_link_lin_vel_w[:, 2]

  dist_norm = torch.clamp((cmd.edge_x_w - root_pos[:, 0]) / 3.0, -1.5, 1.5)
  drop_h = torch.clamp(cmd.drop_height_m, 0.0, 1.0)
  rel_z = torch.clamp(root_pos[:, 2] - (cmd.landing_z_w + 0.30), -0.4, 0.8)
  vz_norm = torch.clamp(root_vz / 3.0, -1.5, 1.5)
  return torch.stack((dist_norm, drop_h, rel_z, vz_norm), dim=-1)


##
# Skill #2 Blind Drop-Recovery Rewards
##


def drop_forward_velocity(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  std: float = 0.35,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Track positive world-+X forward run-up and landing runout velocity."""
  cmd = _get_drop_cmd(env, command_name)
  asset: Entity = env.scene[asset_cfg.name]
  vx = asset.data.root_link_lin_vel_w[:, 0]
  target_vx = cmd.target_vx
  err = torch.abs(vx - target_vx)
  return torch.exp(-torch.square(err / max(std, 1e-4)))


def edge_commit_progress(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Dense progress reward across the launch edge so robot commits cleanly to drops."""
  cmd = _get_drop_cmd(env, command_name)
  terrain = env.scene.terrain
  assert terrain is not None and terrain.env_origins is not None
  asset: Entity = env.scene[asset_cfg.name]
  span = torch.clamp((cmd.edge_x_w - terrain.env_origins[:, 0]) + 0.8, min=0.5)
  prog = torch.clamp((asset.data.root_link_pos_w[:, 0] - terrain.env_origins[:, 0]) / span, 0.0, 1.2)
  return torch.where(cmd.ever_landed, torch.ones_like(prog), prog)


def airborne_pitch_leveling(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Reward level torso & damped pitch/roll rate while stepping off and descending."""
  cmd = _get_drop_cmd(env, command_name)
  asset: Entity = env.scene[asset_cfg.name]
  proj_g = asset.data.projected_gravity_b
  ang_xy = asset.data.root_link_ang_vel_b[:, :2]
  tilt_sq = torch.square(proj_g[:, 0]) + torch.square(proj_g[:, 1])
  rate_sq = torch.sum(torch.square(ang_xy), dim=-1)
  score = torch.exp(-6.0 * tilt_sq - 0.35 * rate_sq)
  return torch.where(cmd.airborne_off_edge, score, torch.zeros_like(score))


def proactive_foot_reach_airborne(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  target_drop_reach_m: float = 0.28,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Reward prepared leg extension below CoM during drop descent for compliant landing."""
  cmd = _get_drop_cmd(env, command_name)
  asset: Entity = env.scene[asset_cfg.name]
  root_z = asset.data.root_link_pos_w[:, 2].unsqueeze(-1)
  reach = root_z - cmd.foot_pos_w[:, :, 2]  # [B, 4] positive when foot below base
  err_sq = torch.square(reach - target_drop_reach_m).mean(dim=-1)
  score = torch.exp(-12.0 * err_sq)
  return torch.where(cmd.airborne_off_edge, score, torch.zeros_like(score))


def landing_impact_absorption(
  env: ManagerBasedRlEnv,
  foot_sensor_name: str = "feet_ground_contact",
  nonfoot_sensor_name: str = "nonfoot_ground_touch",
  foot_force_threshold_n: float = 140.0,
  nonfoot_force_threshold_n: float = 5.0,
) -> torch.Tensor:
  """Penalize excessive foot landing spike (>140 N) and non-foot impacts (positive cost)."""
  foot_sensor: ContactSensor = env.scene[foot_sensor_name]
  f_data = foot_sensor.data
  if f_data.force is not None:
    f_mag = torch.norm(f_data.force, dim=-1).reshape(env.num_envs, -1)
    foot_cost = torch.clamp(((f_mag - foot_force_threshold_n) / 120.0).clamp(min=0.0).sum(dim=-1), max=4.0)
  else:
    foot_cost = torch.zeros(env.num_envs, device=env.device)

  nonfoot_sensor: ContactSensor = env.scene[nonfoot_sensor_name]
  nf_data = nonfoot_sensor.data
  if nf_data.force is not None:
    nf_mag = torch.norm(nf_data.force, dim=-1).reshape(env.num_envs, -1)
    nf_cost = torch.clamp(((nf_mag - nonfoot_force_threshold_n) / 80.0).clamp(min=0.0).sum(dim=-1), max=4.0)
  elif nf_data.force_history is not None:
    nf_mag = torch.norm(nf_data.force_history, dim=-1).reshape(env.num_envs, -1)
    nf_cost = torch.clamp(((nf_mag - nonfoot_force_threshold_n) / 80.0).clamp(min=0.0).sum(dim=-1), max=4.0)
  else:
    assert nf_data.found is not None
    nf_cost = nf_data.found.reshape(env.num_envs, -1).float().sum(dim=-1)

  return foot_cost + nf_cost


def post_landing_stabilization_hold(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
) -> torch.Tensor:
  """Continuous positive reward while landed upright and supported on the lower slab."""
  cmd = _get_drop_cmd(env, command_name)
  return cmd.landed_on_lower.float()


def lateral_drop_corridor_centering(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Squared lateral deviation penalty from centerline (use negative weight)."""
  terrain = env.scene.terrain
  assert terrain is not None and terrain.env_origins is not None
  asset: Entity = env.scene[asset_cfg.name]
  lat_err = asset.data.root_link_pos_w[:, 1] - terrain.env_origins[:, 1]
  return torch.clamp(torch.square(lat_err), max=4.0)


def post_landing_soft_rebound(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Reward damped vertical velocity & level posture after touchdown for <=0.2s Skill #0 switch."""
  cmd = _get_drop_cmd(env, command_name)
  asset: Entity = env.scene[asset_cfg.name]
  proj_g = asset.data.projected_gravity_b
  tilt_sq = torch.square(proj_g[:, 0]) + torch.square(proj_g[:, 1])
  vz_sq = torch.square(asset.data.root_link_lin_vel_w[:, 2])
  score = torch.exp(-6.0 * tilt_sq - 1.5 * vz_sq)
  return torch.where(cmd.landed_on_lower, score, torch.zeros_like(score))


##
# Terminations & Curriculum
##


def out_of_drop_corridor(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  margin_y_m: float = 0.25,
  back_escape_m: float = 1.20,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Terminate on lateral exit, backward retreat, or unlanded escape past end of patch."""
  cmd = _get_drop_cmd(env, command_name)
  terrain = env.scene.terrain
  assert terrain is not None and terrain.env_origins is not None
  asset: Entity = env.scene[asset_cfg.name]
  pos = asset.data.root_link_pos_w
  origins = terrain.env_origins
  too_far_lat = torch.abs(pos[:, 1] - origins[:, 1]) > (cmd.landing_half_y + margin_y_m)
  too_far_back = pos[:, 0] < (origins[:, 0] - back_escape_m)
  too_far_fwd_unlanded = (~cmd.ever_landed) & (pos[:, 0] > (cmd.landing_end_x_w - 0.15))
  return too_far_lat | too_far_back | too_far_fwd_unlanded


def drop_completed_timeout(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  runout_hold_s: float = 1.50,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Gracefully truncate (time_out=True) after landing & holding stable or reaching deck end."""
  cmd = _get_drop_cmd(env, command_name)
  asset: Entity = env.scene[asset_cfg.name]
  at_end = cmd.ever_landed & (asset.data.root_link_pos_w[:, 0] >= (cmd.landing_end_x_w - 0.35))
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


def _catalog_mean_drop_height(cmd: DropRecoveryCommand, terrain: object) -> torch.Tensor:
  if cmd._catalog is not None and getattr(terrain, "terrain_levels", None) is not None:
    heights = cmd._catalog.drop_height[terrain.terrain_levels, terrain.terrain_types]
    return torch.mean(heights)
  return torch.mean(cmd.drop_height_m)


def drop_recovery_terrain_levels(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | slice | None,
  command_name: str = "twist",
  replay_prob: float = 0.15,
  top_stay_prob: float = 0.60,
  demote_margin_x_m: float = 0.25,
) -> dict[str, torch.Tensor]:
  """Frontier-mastery & anti-forgetting curriculum for blind drop heights."""
  terrain = env.scene.terrain
  assert terrain is not None and terrain.terrain_origins is not None
  assert terrain.env_origins is not None
  cmd = _get_drop_cmd(env, command_name)
  resolved_ids = _resolve_env_ids(env, env_ids)

  if env.common_step_counter == 0 or len(resolved_ids) == 0:
    levels = terrain.terrain_levels.float()
    return {
      "mean_level": torch.mean(levels),
      "max_level": torch.max(levels),
      "mean_drop_height_m": _catalog_mean_drop_height(cmd, terrain),
    }

  cur = terrain.terrain_levels[resolved_ids]
  max_lvl = max(int(terrain.max_terrain_level) - 1, 0)
  n = len(resolved_ids)
  device = cur.device

  landed_or_done = cmd.completed[resolved_ids] | cmd.ever_landed[resolved_ids]
  edge_x_rel = cmd.edge_x_w[resolved_ids] - terrain.env_origins[resolved_ids, 0]
  stalled_before_edge = (~landed_or_done) & (
    cmd.max_progress_x[resolved_ids] < (edge_x_rel - demote_margin_x_m)
  )

  u_act = torch.rand(n, device=device)
  u_samp = torch.rand(n, device=device)
  new_levels = cur.clone()

  up_mid = landed_or_done & (cur < max_lvl)
  replay_mid = up_mid & (u_act < replay_prob)
  advance_mid = up_mid & (~replay_mid)
  replay_mid_lvl = (u_samp * (cur + 1).float()).long()
  new_levels = torch.where(advance_mid, cur + 1, new_levels)
  new_levels = torch.where(replay_mid, replay_mid_lvl, new_levels)

  at_top = landed_or_done & (cur >= max_lvl)
  stay_top = at_top & (u_act < top_stay_prob)
  replay_top = at_top & (~stay_top)
  replay_top_lvl = (
    (u_samp * float(max_lvl)).long() if max_lvl > 0 else torch.zeros_like(cur)
  )
  new_levels = torch.where(stay_top, torch.full_like(cur, max_lvl), new_levels)
  new_levels = torch.where(replay_top, replay_top_lvl, new_levels)

  do_demote = stalled_before_edge & (cur > 0)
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
    "mean_drop_height_m": _catalog_mean_drop_height(cmd, terrain),
  }
