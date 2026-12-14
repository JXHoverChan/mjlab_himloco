"""MDP terms for Stage 3A Skill #1: blind pure-proprioceptive platform climb.

Contains:
- ``PlatformClimbCommandCfg`` / ``PlatformClimbCommand`` registered under ``"twist"``
  so the 47D x 24 actor observation interface matches frozen Skill #0.
- ``platform_privileged_state`` (4D critic-only privileged observation).
- 8 task-specific platform-climb shaping & contact safety rewards.
- ``out_of_climb_corridor`` and ``climb_completed_timeout`` terminations.
- ``platform_climb_terrain_levels`` frontier-mastery & anti-forgetting curriculum.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import euler_xyz_from_quat, quat_from_euler_xyz, wrap_to_pi

from .terrains import (
  DEFAULT_PATCH_SIZE,
  DEFAULT_SPAWN_X_M,
  PlatformCatalog,
  parse_platform_catalog_from_mjmodel,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


DEFAULT_FOOT_SITE_NAMES: tuple[str, ...] = ("FR", "FL", "RR", "RL")
_DEFAULT_ROBOT_CFG = SceneEntityCfg("robot")


@dataclass(kw_only=True)
class PlatformClimbCommandCfg(CommandTermCfg):
  """Tracks commanded trigger, approach, step-up mount, and rear follow-up against platform geometry."""

  entity_name: str = "robot"
  foot_site_names: tuple[str, ...] = DEFAULT_FOOT_SITE_NAMES
  patch_size: tuple[float, float] = DEFAULT_PATCH_SIZE
  spawn_x_m: float = DEFAULT_SPAWN_X_M
  target_vx_range: tuple[float, float] = (0.45, 0.75)
  heading_stiffness: float = 0.5
  max_yaw_rate_cmd: float = 0.8
  trigger_lead_range_m: tuple[float, float] = (0.25, 0.85)
  eval_trigger_lead_m: float = 0.55
  deterministic_trigger: bool = False
  climb_trigger_value: float = 1.0
  post_mount_release_x_m: float = 0.35
  post_mount_release_s: float = 0.20
  min_mount_rear_foot_offset_m: float = -0.06
  mount_margin_x_m: float = 0.25
  min_mount_base_clearance_z: float = 0.18
  max_mount_tilt_deg: float = 30.0
  completion_runout_x_m: float = 1.20
  completion_hold_s: float = 0.75
  corridor_timeout_margin_m: float = 0.15

  def build(self, env: ManagerBasedRlEnv) -> PlatformClimbCommand:
    return PlatformClimbCommand(self, env)


class PlatformClimbCommand(CommandTerm):
  """Maintains compiled deck geometry, binary climb trigger, and mount state without actor leakage."""

  cfg: PlatformClimbCommandCfg

  def __init__(self, cfg: PlatformClimbCommandCfg, env: ManagerBasedRlEnv) -> None:
    self._asset: Entity = env.scene[cfg.entity_name]
    foot_site_ids, resolved_sites = self._asset.find_sites(
      cfg.foot_site_names, preserve_order=True
    )
    if len(foot_site_ids) != 4:
      raise RuntimeError(
        f"Expected 4 Go2 foot sites {cfg.foot_site_names}, got {resolved_sites}"
      )
    self._foot_site_ids = torch.tensor(foot_site_ids, device=env.device, dtype=torch.long)

    # Buffers allocated before super().__init__ so _check_update_command_signature / reset work cleanly.
    n = env.num_envs
    dev = env.device
    self.target_vx = torch.zeros(n, device=dev)
    self.trigger_lead_m = torch.full((n,), float(cfg.eval_trigger_lead_m), device=dev)
    self._command = torch.zeros(n, 3, device=dev)

    self.step_x_w = torch.zeros(n, device=dev)
    self.platform_top_z_w = torch.zeros(n, device=dev)
    self.deck_end_x_w = torch.zeros(n, device=dev)
    self.deck_half_y = torch.zeros(n, device=dev)
    self.approach_z_w = torch.zeros(n, device=dev)

    self.triggered = torch.zeros(n, device=dev, dtype=torch.bool)
    self.ever_mounted = torch.zeros(n, device=dev, dtype=torch.bool)
    self.on_deck_now = torch.zeros(n, device=dev, dtype=torch.bool)
    self.on_deck_timer_s = torch.zeros(n, device=dev)
    self.completed = torch.zeros(n, device=dev, dtype=torch.bool)
    self.max_progress_x = torch.zeros(n, device=dev)
    self._just_reset = torch.ones(n, device=dev, dtype=torch.bool)
    self._dt_step: float | torch.Tensor = env.step_dt

    self._catalog: PlatformCatalog | None = None

    super().__init__(cfg, env)

    self._build_catalog_from_mjmodel()
    self._refresh_env_platform_cache(torch.arange(self.num_envs, device=self.device))

    self.metrics["progress_x"] = torch.zeros(n, device=dev)
    self.metrics["platform_height_m"] = torch.zeros(n, device=dev)
    self.metrics["triggered"] = torch.zeros(n, device=dev)
    self.metrics["mounted"] = torch.zeros(n, device=dev)
    self.metrics["completed"] = torch.zeros(n, device=dev)

  def _build_catalog_from_mjmodel(self) -> None:
    terrain = self._env.scene.terrain
    if terrain is None or terrain.terrain_origins is None:
      raise RuntimeError(
        "PlatformClimbCommand requires a generated TerrainEntity with terrain_origins."
      )
    self._catalog = parse_platform_catalog_from_mjmodel(
      self._env.sim.mj_model,
      terrain.terrain_origins,
      self.cfg.patch_size,
      spawn_x_m=self.cfg.spawn_x_m,
      device=self.device,
    )

  def _refresh_env_platform_cache(self, env_ids: torch.Tensor) -> None:
    if len(env_ids) == 0 or self._catalog is None:
      return
    terrain = self._env.scene.terrain
    assert terrain is not None and terrain.env_origins is not None
    levels = terrain.terrain_levels[env_ids]
    types = terrain.terrain_types[env_ids]
    origins = terrain.env_origins[env_ids]

    self.step_x_w[env_ids] = origins[:, 0] + self._catalog.step_x_rel[levels, types]
    self.platform_top_z_w[env_ids] = (
      origins[:, 2] + self._catalog.platform_height[levels, types]
    )
    self.deck_end_x_w[env_ids] = (
      origins[:, 0] + self._catalog.deck_end_x_rel[levels, types]
    )
    self.deck_half_y[env_ids] = self._catalog.deck_half_y[levels, types]
    self.approach_z_w[env_ids] = origins[:, 2]

  @property
  def command(self) -> torch.Tensor:
    return self._command

  @property
  def foot_pos_w(self) -> torch.Tensor:
    """[B, 4, 3] foot positions ordered ``(FR, FL, RR, RL)``."""
    return self._asset.data.site_pos_w[:, self._foot_site_ids, :]

  @property
  def platform_height_m(self) -> torch.Tensor:
    """[B] step height relative to local approach floor."""
    return self.platform_top_z_w - self.approach_z_w

  @property
  def climb_trigger_active(self) -> torch.Tensor:
    """Binary climb trigger channel: active from approach lead until rear legs mount & settle."""
    root_x = self._asset.data.root_link_pos_w[:, 0]
    released = self.ever_mounted & (
      (root_x >= self.step_x_w + self.cfg.post_mount_release_x_m)
      | (self.on_deck_timer_s >= self.cfg.post_mount_release_s)
    )
    return self.triggered & (~released)

  def compute(
    self, dt: float | torch.Tensor, env_ids: torch.Tensor | None = None
  ) -> None:
    self._dt_step = dt
    super().compute(dt, env_ids)

  def _update_metrics(self) -> None:
    self.metrics["progress_x"][:] = self.max_progress_x
    self.metrics["platform_height_m"][:] = self.platform_height_m
    self.metrics["triggered"][:] = self.triggered.float()
    self.metrics["mounted"][:] = self.ever_mounted.float()
    self.metrics["completed"][:] = self.completed.float()

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    if len(env_ids) == 0:
      return
    self._refresh_env_platform_cache(env_ids)
    self.triggered[env_ids] = False
    self.ever_mounted[env_ids] = False
    self.on_deck_now[env_ids] = False
    self.on_deck_timer_s[env_ids] = 0.0
    self.completed[env_ids] = False
    self.max_progress_x[env_ids] = 0.0
    self._just_reset[env_ids] = True

    if self.cfg.deterministic_trigger:
      self.trigger_lead_m[env_ids] = float(self.cfg.eval_trigger_lead_m)
    else:
      lead_lo, lead_hi = self.cfg.trigger_lead_range_m
      self.trigger_lead_m[env_ids] = float(lead_lo) + torch.rand(
        len(env_ids), device=self.device
      ) * float(lead_hi - lead_lo)

    lo, hi = self.cfg.target_vx_range
    terrain = self._env.scene.terrain
    assert terrain is not None
    level_frac = terrain.terrain_levels[env_ids].float() / max(
      int(terrain.max_terrain_level) - 1, 1
    )
    eff_lo = lo + 0.15 * level_frac * (hi - lo)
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
    self._command[:, 1] = torch.where(
      self.climb_trigger_active, float(self.cfg.climb_trigger_value), 0.0
    )
    self._command[:, 2] = yaw_cmd

  def _update_command(self, env_ids: torch.Tensor | None) -> None:
    terrain = self._env.scene.terrain
    assert terrain is not None and terrain.env_origins is not None

    if env_ids is not None:
      self._refresh_env_platform_cache(env_ids)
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
      self._refresh_env_platform_cache(reset_mask.nonzero().flatten())
      self._just_reset[reset_mask] = False

    if not active_mask.any():
      self._update_command_vector()
      return

    root_pos = self._asset.data.root_link_pos_w
    origins = terrain.env_origins
    progress = root_pos[:, 0] - origins[:, 0]
    self.max_progress_x[active_mask] = torch.maximum(
      self.max_progress_x[active_mask], progress[active_mask]
    )

    cos_max_tilt = math.cos(math.radians(self.cfg.max_mount_tilt_deg))
    upright_z = -self._asset.data.projected_gravity_b[:, 2]
    rear_min_z = torch.minimum(self.foot_pos_w[:, 2, 2], self.foot_pos_w[:, 3, 2])

    on_deck = (
      active_mask
      & (root_pos[:, 0] >= self.step_x_w + self.cfg.mount_margin_x_m)
      & (torch.abs(root_pos[:, 1] - origins[:, 1]) <= self.deck_half_y)
      & (root_pos[:, 2] >= self.platform_top_z_w + self.cfg.min_mount_base_clearance_z)
      & (rear_min_z >= self.platform_top_z_w + self.cfg.min_mount_rear_foot_offset_m)
      & (upright_z >= cos_max_tilt)
    )
    self.on_deck_now[active_mask] = on_deck[active_mask]
    self.ever_mounted |= on_deck

    self.on_deck_timer_s = torch.where(
      on_deck,
      self.on_deck_timer_s + dt_vec,
      torch.where(active_mask, torch.zeros_like(self.on_deck_timer_s), self.on_deck_timer_s),
    )

    past_runout = root_pos[:, 0] >= (self.step_x_w + self.cfg.completion_runout_x_m)
    self.completed |= (
      self.ever_mounted
      & on_deck
      & ((self.on_deck_timer_s >= self.cfg.completion_hold_s) | past_runout)
    )
    self.triggered |= (
      active_mask
      & (~self.ever_mounted)
      & (root_pos[:, 0] >= (self.step_x_w - self.trigger_lead_m))
    )
    self._update_command_vector()


def _get_climb_cmd(env: ManagerBasedRlEnv, command_name: str) -> PlatformClimbCommand:
  term = env.command_manager.get_term(command_name)
  assert isinstance(term, PlatformClimbCommand), (
    f"Expected PlatformClimbCommand for '{command_name}', got {type(term).__name__}"
  )
  return term


##
# Privileged Critic Observation (Critic-ONLY — never added to blind Actor)
##


def platform_privileged_state(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Return 4D privileged platform geometry state for Critic ONLY.

  Features:
    0. Signed normalized longitudinal distance to step edge ``(step_x - root_x) / 3.0``.
    1. Platform step height ``h_m`` relative to approach floor.
    2. Remaining CoM height deficit to nominal deck standing height ``(top_z + 0.30) - root_z``.
    3. Minimum rear foot clearance relative to deck top ``(min_rear_foot_z - top_z) / 0.35``.
  """
  cmd = _get_climb_cmd(env, command_name)
  asset: Entity = env.scene[asset_cfg.name]
  root_pos = asset.data.root_link_pos_w
  foot_pos = cmd.foot_pos_w  # (B, 4, 3) ordered FR, FL, RR, RL
  rear_min_z = torch.minimum(foot_pos[:, 2, 2], foot_pos[:, 3, 2])

  dist_norm = torch.clamp((cmd.step_x_w - root_pos[:, 0]) / 3.0, -1.0, 1.5)
  height_m = torch.clamp(cmd.platform_height_m, 0.0, 0.6)
  height_deficit = torch.clamp((cmd.platform_top_z_w + 0.30) - root_pos[:, 2], -0.5, 0.6)
  rear_clearance = torch.clamp((rear_min_z - cmd.platform_top_z_w) / 0.35, -1.0, 1.0)
  return torch.stack((dist_norm, height_m, height_deficit, rear_clearance), dim=-1)


##
# Skill #1 Blind Platform Climb Rewards
##


def climb_forward_velocity(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  std: float = 0.35,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Track positive world-+X forward climb velocity along the corridor."""
  cmd = _get_climb_cmd(env, command_name)
  asset: Entity = env.scene[asset_cfg.name]
  vx = asset.data.root_link_lin_vel_w[:, 0]
  target_vx = cmd.target_vx
  err = torch.abs(vx - target_vx)
  return torch.exp(-torch.square(err / max(std, 1e-4)))


def climb_elevation_progress(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  approach_window_m: float = 0.65,
  nominal_base_height_m: float = 0.30,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Reward gaining CoM height smoothly once entering the pre-step climb zone."""
  cmd = _get_climb_cmd(env, command_name)
  asset: Entity = env.scene[asset_cfg.name]
  root_pos = asset.data.root_link_pos_w
  near_or_past = root_pos[:, 0] >= (cmd.step_x_w - approach_window_m)
  h = torch.clamp(cmd.platform_height_m, min=0.04)
  z_gain = torch.clamp(
    (root_pos[:, 2] - (cmd.approach_z_w + nominal_base_height_m * 0.90))
    / torch.clamp(h, min=0.08),
    min=0.0,
    max=1.15,
  )
  return torch.where(near_or_past, z_gain, torch.zeros_like(z_gain))


def front_leg_lift_at_wall(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  pre_step_window_m: float = 0.55,
  post_step_window_m: float = 0.35,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Reward lifting front feet onto platform height in front of or over the riser."""
  cmd = _get_climb_cmd(env, command_name)
  asset: Entity = env.scene[asset_cfg.name]
  root_x = asset.data.root_link_pos_w[:, 0]
  in_window = (
    (root_x >= cmd.step_x_w - pre_step_window_m)
    & (root_x <= cmd.step_x_w + post_step_window_m)
    & (~cmd.ever_mounted)
  )
  foot_z = cmd.foot_pos_w[:, :2, 2]  # FR, FL
  lift_frac = torch.clamp(
    (foot_z - (cmd.approach_z_w.unsqueeze(-1) + 0.04))
    / torch.clamp(cmd.platform_height_m.unsqueeze(-1), min=0.08),
    min=0.0,
    max=1.1,
  ).mean(dim=-1)
  return torch.where(in_window, lift_frac, torch.zeros_like(lift_frac))


def rear_leg_pullup_clearance(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  pre_step_offset_m: float = 0.10,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Reward rear feet clearing the step lip once CoM approaches or passes the edge."""
  cmd = _get_climb_cmd(env, command_name)
  asset: Entity = env.scene[asset_cfg.name]
  root_x = asset.data.root_link_pos_w[:, 0]
  active = root_x >= (cmd.step_x_w - pre_step_offset_m)
  rear_z = cmd.foot_pos_w[:, 2:4, 2]  # RR, RL
  clearance_frac = torch.clamp(
    (rear_z - cmd.approach_z_w.unsqueeze(-1))
    / torch.clamp(cmd.platform_height_m.unsqueeze(-1), min=0.08),
    min=0.0,
    max=1.05,
  ).mean(dim=-1)
  return torch.where(active, clearance_frac, torch.zeros_like(clearance_frac))


def platform_mounted_hold(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
) -> torch.Tensor:
  """Continuous positive reward for remaining upright inside the elevated deck."""
  cmd = _get_climb_cmd(env, command_name)
  return cmd.on_deck_now.float()


def lateral_corridor_centering(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Squared lateral deviation penalty from the lane centerline (use negative weight)."""
  terrain = env.scene.terrain
  assert terrain is not None and terrain.env_origins is not None
  asset: Entity = env.scene[asset_cfg.name]
  lat_err = asset.data.root_link_pos_w[:, 1] - terrain.env_origins[:, 1]
  return torch.clamp(torch.square(lat_err), max=4.0)


def wall_yaw_alignment(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  wall_zone_m: float = 0.80,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Squared yaw misalignment penalty while unmounted near the riser (use negative weight)."""
  cmd = _get_climb_cmd(env, command_name)
  asset: Entity = env.scene[asset_cfg.name]
  root_x = asset.data.root_link_pos_w[:, 0]
  in_wall_zone = (~cmd.ever_mounted) & (root_x >= (cmd.step_x_w - float(wall_zone_m)))
  _, _, yaw = euler_xyz_from_quat(asset.data.root_link_quat_w)
  yaw_sq = torch.clamp(torch.square(wrap_to_pi(yaw)), max=2.5)
  return torch.where(in_wall_zone, yaw_sq, torch.zeros_like(yaw_sq))


def post_mount_flat_recovery(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Reward level orientation & low vertical jitter on deck to prepare Skill #0 handover."""
  cmd = _get_climb_cmd(env, command_name)
  asset: Entity = env.scene[asset_cfg.name]
  proj_g = asset.data.projected_gravity_b
  tilt_sq = torch.square(proj_g[:, 0]) + torch.square(proj_g[:, 1])
  vz_sq = torch.square(asset.data.root_link_lin_vel_w[:, 2])
  score = torch.exp(-6.0 * tilt_sq - 1.5 * vz_sq)
  return torch.where(cmd.on_deck_now, score, torch.zeros_like(score))


def _sensor_max_force_norm(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  *,
  fallback_force_n: float = 100.0,
) -> torch.Tensor:
  sensor: ContactSensor = env.scene[sensor_name]
  data = sensor.data
  if data.force_history is not None:
    return (
      torch.linalg.norm(data.force_history, dim=-1).reshape(env.num_envs, -1).max(dim=-1).values
    )
  if data.force is not None:
    return torch.linalg.norm(data.force, dim=-1).reshape(env.num_envs, -1).max(dim=-1).values
  assert data.found is not None
  return data.found.reshape(env.num_envs, -1).any(dim=-1).float() * float(fallback_force_n)


def _sensor_excess_force_sum(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  *,
  force_deadzone_n: float,
  force_scale_n: float,
) -> torch.Tensor:
  sensor: ContactSensor = env.scene[sensor_name]
  data = sensor.data
  if data.force_history is not None:
    f_mag = torch.linalg.norm(data.force_history, dim=-1).max(dim=-1).values.reshape(
      env.num_envs, -1
    )
    excess = torch.clamp((f_mag - force_deadzone_n) / max(force_scale_n, 1.0), min=0.0)
    return excess.sum(dim=-1)
  if data.force is not None:
    f_mag = torch.linalg.norm(data.force, dim=-1).reshape(env.num_envs, -1)
    excess = torch.clamp((f_mag - force_deadzone_n) / max(force_scale_n, 1.0), min=0.0)
    return excess.sum(dim=-1)
  assert data.found is not None
  return data.found.reshape(env.num_envs, -1).float().sum(dim=-1)


def climb_shell_contact_penalty(
  env: ManagerBasedRlEnv,
  torso_sensor_name: str = "base_torso_touch",
  head_sensor_name: str = "head_lidar_touch",
  force_deadzone_n: float = 10.0,
  force_scale_n: float = 50.0,
  rebound_vx_thresh: float = -0.35,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Penalize chassis/LiDAR contacts and backward rebounds without penalizing leg/thigh support."""
  torso_cost = _sensor_excess_force_sum(
    env, torso_sensor_name, force_deadzone_n=force_deadzone_n, force_scale_n=force_scale_n
  )
  head_cost = _sensor_excess_force_sum(
    env, head_sensor_name, force_deadzone_n=force_deadzone_n, force_scale_n=force_scale_n
  )
  impact_cost = torch.clamp(torso_cost + head_cost, max=4.0)
  asset: Entity = env.scene[asset_cfg.name]
  vx = asset.data.root_link_lin_vel_w[:, 0]
  rebound_cost = torch.clamp(rebound_vx_thresh - vx, min=0.0) * 2.0
  return impact_cost + rebound_cost


def ruthless_wall_impact_penalty(
  env: ManagerBasedRlEnv,
  sensor_name: str = "nonfoot_ground_touch",
  force_deadzone_n: float = 5.0,
  force_scale_n: float = 100.0,
  rebound_vx_thresh: float = -0.15,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Penalize heavy non-foot body/limb impacts and backward rebounds against the riser."""
  impact_cost = torch.clamp(
    _sensor_excess_force_sum(
      env, sensor_name, force_deadzone_n=force_deadzone_n, force_scale_n=force_scale_n
    ),
    max=4.0,
  )
  asset: Entity = env.scene[asset_cfg.name]
  vx = asset.data.root_link_lin_vel_w[:, 0]
  rebound_cost = torch.clamp(rebound_vx_thresh - vx, min=0.0) * 2.0
  return impact_cost + rebound_cost


##
# Terminations & Curriculum
##


def out_of_climb_corridor(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  margin_y_m: float = 0.25,
  back_escape_m: float = 1.20,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Terminate if robot leaves the climb corridor laterally or retreats behind spawn."""
  cmd = _get_climb_cmd(env, command_name)
  terrain = env.scene.terrain
  assert terrain is not None and terrain.env_origins is not None
  asset: Entity = env.scene[asset_cfg.name]
  pos = asset.data.root_link_pos_w
  origins = terrain.env_origins
  max_abs_y = cmd.deck_half_y + margin_y_m
  too_far_lat = torch.abs(pos[:, 1] - origins[:, 1]) > max_abs_y
  too_far_back = pos[:, 0] < (origins[:, 0] - back_escape_m)
  too_far_fwd_unmounted = (~cmd.ever_mounted) & (pos[:, 0] > (cmd.deck_end_x_w - 0.15))
  return too_far_lat | too_far_back | too_far_fwd_unmounted


def climb_completed_timeout(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  runout_hold_s: float = 1.50,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Gracefully truncate (time_out=True) after mounting & holding stable on deck."""
  cmd = _get_climb_cmd(env, command_name)
  asset: Entity = env.scene[asset_cfg.name]
  at_deck_end = cmd.ever_mounted & (asset.data.root_link_pos_w[:, 0] >= (cmd.deck_end_x_w - 0.35))
  return (cmd.completed & (cmd.on_deck_timer_s >= runout_hold_s)) | at_deck_end


def _resolve_env_ids(
  env: ManagerBasedRlEnv, env_ids: torch.Tensor | slice | None
) -> torch.Tensor:
  all_env_ids = torch.arange(env.num_envs, device=env.device)
  if env_ids is None:
    return all_env_ids
  if isinstance(env_ids, slice):
    return all_env_ids[env_ids]
  return env_ids


def _catalog_mean_height(cmd: PlatformClimbCommand, terrain: object) -> torch.Tensor:
  if cmd._catalog is not None and getattr(terrain, "terrain_levels", None) is not None:
    heights = cmd._catalog.platform_height[terrain.terrain_levels, terrain.terrain_types]
    return torch.mean(heights)
  return torch.mean(cmd.platform_height_m)


def platform_climb_terrain_levels(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | slice | None,
  command_name: str = "twist",
  replay_prob: float = 0.15,
  top_stay_prob: float = 0.60,
  demote_margin_x_m: float = 0.20,
) -> dict[str, torch.Tensor]:
  """Frontier-mastery & anti-forgetting curriculum for blind platform heights."""
  terrain = env.scene.terrain
  assert terrain is not None and terrain.terrain_origins is not None
  assert terrain.env_origins is not None
  cmd = _get_climb_cmd(env, command_name)
  resolved_ids = _resolve_env_ids(env, env_ids)

  if env.common_step_counter == 0 or len(resolved_ids) == 0:
    levels = terrain.terrain_levels.float()
    return {
      "mean_level": torch.mean(levels),
      "max_level": torch.max(levels),
      "mean_platform_height_m": _catalog_mean_height(cmd, terrain),
    }

  cur = terrain.terrain_levels[resolved_ids]
  max_lvl = max(int(terrain.max_terrain_level) - 1, 0)
  n = len(resolved_ids)
  device = cur.device

  mounted_or_done = cmd.completed[resolved_ids] | cmd.ever_mounted[resolved_ids]
  step_x_rel = cmd.step_x_w[resolved_ids] - terrain.env_origins[resolved_ids, 0]
  stalled_before_step = (~mounted_or_done) & (
    cmd.max_progress_x[resolved_ids] < (step_x_rel - demote_margin_x_m)
  )

  u_act = torch.rand(n, device=device)
  u_samp = torch.rand(n, device=device)
  new_levels = cur.clone()

  up_mid = mounted_or_done & (cur < max_lvl)
  replay_mid = up_mid & (u_act < replay_prob)
  advance_mid = up_mid & (~replay_mid)
  replay_mid_lvl = (u_samp * (cur + 1).float()).long()
  new_levels = torch.where(advance_mid, cur + 1, new_levels)
  new_levels = torch.where(replay_mid, replay_mid_lvl, new_levels)

  at_top = mounted_or_done & (cur >= max_lvl)
  stay_top = at_top & (u_act < top_stay_prob)
  replay_top = at_top & (~stay_top)
  replay_top_lvl = (
    (u_samp * float(max_lvl)).long() if max_lvl > 0 else torch.zeros_like(cur)
  )
  new_levels = torch.where(stay_top, torch.full_like(cur, max_lvl), new_levels)
  new_levels = torch.where(replay_top, replay_top_lvl, new_levels)

  do_demote = stalled_before_step & (cur > 0)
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
    "mean_platform_height_m": _catalog_mean_height(cmd, terrain),
  }


def reset_platform_approach_pose(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | slice | None,
  *,
  command_name: str = "twist",
  close_wall_prob: float = 0.30,
  close_dist_range: tuple[float, float] = (0.45, 0.90),
  far_x_offset_range: tuple[float, float] = (-0.30, 1.00),
  y_range: tuple[float, float] = (-0.25, 0.25),
  yaw_range: tuple[float, float] = (-0.12, 0.12),
  vx_range: tuple[float, float] = (0.0, 0.65),
  zero_vx_close_prob: float = 0.40,
  pose_range: dict[str, tuple[float, float]] | None = None,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> None:
  """Spawn Go2 across approach distances and steady-trot forward velocities for commanded climbing."""
  del pose_range
  resolved = _resolve_env_ids(env, env_ids).to(device=env.device, dtype=torch.long)
  n = len(resolved)
  if n == 0:
    return

  terrain = env.scene.terrain
  assert terrain is not None and terrain.env_origins is not None
  cmd = _get_climb_cmd(env, command_name)
  assert cmd._catalog is not None

  levels = terrain.terrain_levels[resolved]
  types = terrain.terrain_types[resolved]
  origins = terrain.env_origins[resolved]
  step_x_w = origins[:, 0] + cmd._catalog.step_x_rel[levels, types]
  asset: Entity = env.scene[asset_cfg.name]
  assert asset.data.default_root_state is not None
  dev = env.device

  close_mask = torch.rand(n, device=dev) < float(close_wall_prob)
  d_close = close_dist_range[0] + torch.rand(n, device=dev) * (
    close_dist_range[1] - close_dist_range[0]
  )
  off_far = far_x_offset_range[0] + torch.rand(n, device=dev) * (
    far_x_offset_range[1] - far_x_offset_range[0]
  )
  max_spawn_x = step_x_w - 0.45
  x_close = torch.clamp(step_x_w - d_close, min=origins[:, 0] - 0.30, max=max_spawn_x)
  x_far = torch.clamp(origins[:, 0] + off_far, min=origins[:, 0] - 0.30, max=max_spawn_x)
  x = torch.where(close_mask, x_close, x_far)

  y = origins[:, 1] + (y_range[0] + torch.rand(n, device=dev) * (y_range[1] - y_range[0]))
  z = origins[:, 2] + asset.data.default_root_state[resolved, 2]

  yaw = yaw_range[0] + torch.rand(n, device=dev) * (yaw_range[1] - yaw_range[0])
  zeros = torch.zeros(n, device=dev, dtype=torch.float32)
  quat = quat_from_euler_xyz(zeros, zeros, yaw)
  pose = torch.cat([torch.stack([x, y, z], dim=-1), quat], dim=-1)
  asset.write_root_link_pose_to_sim(pose, env_ids=resolved)

  vx = vx_range[0] + torch.rand(n, device=dev) * (vx_range[1] - vx_range[0])
  zero_vx_mask = close_mask & (torch.rand(n, device=dev) < float(zero_vx_close_prob))
  vx = torch.where(zero_vx_mask, torch.zeros_like(vx), vx)
  vel = torch.zeros((n, 6), device=dev, dtype=torch.float32)
  vel[:, 0] = vx
  asset.write_root_link_velocity_to_sim(vel, env_ids=resolved)


def illegal_climb_base_contact(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  base_sensor_name: str = "base_ground_touch",
  torso_sensor_name: str = "base_torso_touch",
  head_sensor_name: str = "head_lidar_touch",
  force_threshold: float = 2.0,
  climb_torso_force_threshold: float = 80.0,
  climb_head_force_threshold: float = 40.0,
  wall_zone_m: float = 0.80,
  min_standing_z_m: float = 0.16,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Terminate on collapses/post-mount base hits, allowing light-to-moderate climb wall brushes."""
  cmd = _get_climb_cmd(env, command_name)
  asset: Entity = env.scene[asset_cfg.name]
  pos = asset.data.root_link_pos_w
  in_wall_climb_zone = (
    (~cmd.ever_mounted)
    & (pos[:, 0] >= (cmd.step_x_w - float(wall_zone_m)))
    & (pos[:, 2] >= (cmd.approach_z_w + float(min_standing_z_m)))
  )

  base_hit = (
    _sensor_max_force_norm(
      env, base_sensor_name, fallback_force_n=float(force_threshold) + 1.0
    )
    > float(force_threshold)
  )
  heavy_torso = (
    _sensor_max_force_norm(
      env, torso_sensor_name, fallback_force_n=float(climb_torso_force_threshold) + 1.0
    )
    > float(climb_torso_force_threshold)
  )
  heavy_head = (
    _sensor_max_force_norm(
      env, head_sensor_name, fallback_force_n=float(climb_head_force_threshold) + 1.0
    )
    > float(climb_head_force_threshold)
  )
  return torch.where(in_wall_climb_zone, heavy_torso | heavy_head, base_hit)


def illegal_climb_post_mount_contact(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  sensor_name: str = "thigh_ground_touch",
  force_threshold: float = 1.0,
) -> torch.Tensor:
  """Allow leg/thigh support while climbing, and enforce strict contact guard once mounted."""
  cmd = _get_climb_cmd(env, command_name)
  hit = (
    _sensor_max_force_norm(
      env, sensor_name, fallback_force_n=float(force_threshold) + 1.0
    )
    > float(force_threshold)
  )
  return cmd.ever_mounted & hit
