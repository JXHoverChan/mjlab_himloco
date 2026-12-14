"""MDP terms for Stage II-A compiled 6-skill chained blind parkour gauntlet."""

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

from .gauntlet_terrains import (
  DEFAULT_GAUNTLET_PATCH_SIZE,
  DEFAULT_GAUNTLET_SPAWN_X_M,
  GauntletCatalog,
  GauntletCourseSpec,
  parse_gauntlet_catalog_from_mjmodel,
  resolve_gauntlet_courses,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ROBOT_CFG = SceneEntityCfg("robot")


def _resolve_env_ids(
  env: ManagerBasedRlEnv, env_ids: torch.Tensor | slice | None
) -> torch.Tensor:
  all_env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
  if env_ids is None:
    return all_env_ids
  if isinstance(env_ids, slice):
    return all_env_ids[env_ids]
  return env_ids.to(device=env.device, dtype=torch.long)


def reset_gauntlet_fallen_pose(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | slice | None,
  *,
  courses: tuple[str, ...] = ("easy", "hard"),
  spawn_z_m: float = 0.30,
  pose_range: dict[str, tuple[float, float]] | None = None,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> None:
  """Spawn Go2 in the course's initial fallen roll angle (`90 deg` / `180 deg`) at gauntlet start."""
  del pose_range
  resolved = _resolve_env_ids(env, env_ids)
  n = len(resolved)
  if n == 0:
    return

  specs = resolve_gauntlet_courses(courses)
  terrain = env.scene.terrain
  assert terrain is not None and terrain.env_origins is not None
  types = terrain.terrain_types[resolved]
  origins = terrain.env_origins[resolved]
  asset: Entity = env.scene[asset_cfg.name]
  dev = env.device

  roll_table = torch.tensor(
    [float(s.init_roll_deg) for s in specs], device=dev, dtype=torch.float32
  )
  roll_deg = roll_table[types % len(specs)]
  zeros = torch.zeros(n, device=dev, dtype=torch.float32)
  quat = quat_from_euler_xyz(torch.deg2rad(roll_deg), zeros, zeros)
  pos = torch.stack(
    [origins[:, 0], origins[:, 1], origins[:, 2] + float(spawn_z_m)], dim=-1
  )
  pose = torch.cat([pos, quat], dim=-1)
  asset.write_root_link_pose_to_sim(pose, env_ids=resolved)
  asset.write_root_link_velocity_to_sim(torch.zeros((n, 6), device=dev), env_ids=resolved)
  asset.write_joint_state_to_sim(
    asset.data.default_joint_pos[resolved].clone(),
    asset.data.default_joint_vel[resolved].clone(),
    env_ids=resolved,
  )


@dataclass(kw_only=True)
class GauntletCommandCfg(CommandTermCfg):
  """Maintains mission velocity + discrete Skill #3/#4 cues along the 26m gauntlet."""

  entity_name: str = "robot"
  foot_sensor_name: str = "feet_ground_contact"
  patch_size: tuple[float, float] = DEFAULT_GAUNTLET_PATCH_SIZE
  spawn_x_m: float = DEFAULT_GAUNTLET_SPAWN_X_M
  courses: tuple[GauntletCourseSpec, ...] = field(
    default_factory=lambda: resolve_gauntlet_courses(("easy", "hard"))
  )
  nominal_vx_mps: float = 0.55
  jump_approach_vx_mps: float = 0.95
  crawl_vx_mps: float = 0.55
  heading_stiffness: float = 0.5
  max_yaw_rate_cmd: float = 0.8
  lane_centering_gain: float = 0.30
  max_lane_steer_rad: float = 0.35

  jump_approach_m: float = 1.50
  jump_lead_m: float = 0.32
  jump_runout_m: float = 0.35
  jump_pulse_s: float = 0.35

  crawl_lead_m: float = 0.55
  crawl_tail_m: float = 0.35
  nominal_base_z_m: float = 0.32
  clearance_margin_m: float = 0.08
  min_target_crawl_z_m: float = 0.16
  max_target_crawl_z_m: float = 0.28

  fallen_max_upright_z: float = 0.70
  min_standup_base_z_m: float = 0.24
  max_standup_base_z_m: float = 0.44
  max_standup_tilt_deg: float = 22.0
  min_standup_loaded_feet: int = 2
  exit_margin_x_m: float = 0.35
  runout_done_s: float = 4.0

  def build(self, env: ManagerBasedRlEnv) -> GauntletCommand:
    return GauntletCommand(self, env)


class GauntletCommand(CommandTerm):
  """Tracks compiled 6-skill course state while exposing only mission speed & Skill #3/#4 triggers."""

  cfg: GauntletCommandCfg

  def __init__(self, cfg: GauntletCommandCfg, env: ManagerBasedRlEnv) -> None:
    self._asset: Entity = env.scene[cfg.entity_name]
    n = env.num_envs
    dev = env.device

    self._command = torch.zeros(n, 3, device=dev)
    self.course_idx = torch.zeros(n, device=dev, dtype=torch.long)
    self.init_roll_deg = torch.zeros(n, device=dev)
    self.plat_x_w = torch.zeros(n, device=dev)
    self.plat_z_w = torch.zeros(n, device=dev)
    self.drop_x_w = torch.zeros(n, device=dev)
    self.lower_z_w = torch.zeros(n, device=dev)
    self.gap_start_x_w = torch.zeros(n, device=dev)
    self.gap_end_x_w = torch.zeros(n, device=dev)
    self.tunnel_start_x_w = torch.zeros(n, device=dev)
    self.tunnel_end_x_w = torch.zeros(n, device=dev)
    self.clearance_m = torch.zeros(n, device=dev)
    self.deck_start_x_w = torch.zeros(n, device=dev)
    self.land_end_x_w = torch.zeros(n, device=dev)
    self.corridor_half_y = torch.zeros(n, device=dev)
    self.jump_gap_width_m = torch.zeros(n, device=dev)
    self.crawl_crouch_depth_m = torch.zeros(n, device=dev)

    self.ever_fallen = torch.zeros(n, device=dev, dtype=torch.bool)
    self.ever_stood_up = torch.zeros(n, device=dev, dtype=torch.bool)
    self.jump_triggered = torch.zeros(n, device=dev, dtype=torch.bool)
    self.jump_trigger_timer_s = torch.zeros(n, device=dev)
    self.ever_cleared_gap = torch.zeros(n, device=dev, dtype=torch.bool)
    self.crawl_trigger_active = torch.zeros(n, device=dev, dtype=torch.bool)
    self.ever_exited_tunnel = torch.zeros(n, device=dev, dtype=torch.bool)
    self.tunnel_exit_hold_s = torch.zeros(n, device=dev)
    self.completed = torch.zeros(n, device=dev, dtype=torch.bool)
    self._dt_step: float | torch.Tensor = env.step_dt

    self._catalog: GauntletCatalog | None = None
    super().__init__(cfg, env)

    self._build_catalog_from_mjmodel()
    all_ids = torch.arange(n, device=dev, dtype=torch.long)
    self._refresh_env_gauntlet_cache(all_ids)
    self._capture_initial_state(all_ids)

    self.metrics["progress_x"] = torch.zeros(n, device=dev)
    self.metrics["completed"] = torch.zeros(n, device=dev)

  def _build_catalog_from_mjmodel(self) -> None:
    terrain = self._env.scene.terrain
    if terrain is None or terrain.terrain_origins is None:
      raise RuntimeError("GauntletCommand requires a generated TerrainEntity.")
    self._catalog = parse_gauntlet_catalog_from_mjmodel(
      self._env.sim.mj_model,
      terrain.terrain_origins,
      self.cfg.patch_size,
      spawn_x_m=self.cfg.spawn_x_m,
      device=self.device,
    )

  def _refresh_env_gauntlet_cache(self, env_ids: torch.Tensor) -> None:
    if len(env_ids) == 0 or self._catalog is None:
      return
    terrain = self._env.scene.terrain
    assert terrain is not None and terrain.env_origins is not None
    levels = terrain.terrain_levels[env_ids]
    types = terrain.terrain_types[env_ids]
    origins = terrain.env_origins[env_ids]

    self.course_idx[env_ids] = types % len(self.cfg.courses)
    roll_table = torch.tensor(
      [float(s.init_roll_deg) for s in self.cfg.courses],
      device=self.device,
      dtype=torch.float32,
    )
    self.init_roll_deg[env_ids] = roll_table[self.course_idx[env_ids]]

    self.plat_x_w[env_ids] = origins[:, 0] + self._catalog.plat_x_rel[levels, types]
    self.plat_z_w[env_ids] = origins[:, 2] + self._catalog.plat_z_rel[levels, types]
    self.drop_x_w[env_ids] = origins[:, 0] + self._catalog.drop_x_rel[levels, types]
    self.lower_z_w[env_ids] = origins[:, 2] + self._catalog.lower_z_rel[levels, types]
    self.gap_start_x_w[env_ids] = origins[:, 0] + self._catalog.gap_start_x_rel[levels, types]
    self.gap_end_x_w[env_ids] = origins[:, 0] + self._catalog.gap_end_x_rel[levels, types]
    self.tunnel_start_x_w[env_ids] = origins[:, 0] + self._catalog.tunnel_start_x_rel[levels, types]
    self.tunnel_end_x_w[env_ids] = origins[:, 0] + self._catalog.tunnel_end_x_rel[levels, types]
    self.clearance_m[env_ids] = self._catalog.clearance_m[levels, types]
    self.deck_start_x_w[env_ids] = origins[:, 0] + self._catalog.deck_start_x_rel[levels, types]
    self.land_end_x_w[env_ids] = origins[:, 0] + self._catalog.land_end_x_rel[levels, types]
    self.corridor_half_y[env_ids] = self._catalog.corridor_half_y[levels, types]

    self.jump_gap_width_m[env_ids] = self.gap_end_x_w[env_ids] - self.gap_start_x_w[env_ids]
    target_crawl_z = torch.clamp(
      self.clearance_m[env_ids] - self.cfg.clearance_margin_m,
      min=self.cfg.min_target_crawl_z_m,
      max=self.cfg.max_target_crawl_z_m,
    )
    self.crawl_crouch_depth_m[env_ids] = torch.clamp(
      self.cfg.nominal_base_z_m - target_crawl_z, min=0.0, max=0.16
    )

  def _capture_initial_state(self, env_ids: torch.Tensor) -> None:
    if len(env_ids) == 0:
      return
    quat = self._asset.data.root_link_quat_w[env_ids]
    upright_z = torch.clamp(1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2), -1.0, 1.0)
    self.ever_fallen[env_ids] = upright_z <= self.cfg.fallen_max_upright_z

  @property
  def command(self) -> torch.Tensor:
    return self._command

  @property
  def jump_trigger_active(self) -> torch.Tensor:
    return self.jump_triggered & (self.jump_trigger_timer_s > 0.0) & (~self.ever_cleared_gap)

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
    terrain = self._env.scene.terrain
    assert terrain is not None and terrain.env_origins is not None
    self.metrics["progress_x"][:] = self._asset.data.root_link_pos_w[:, 0] - terrain.env_origins[:, 0]
    self.metrics["completed"][:] = self.completed.float()

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    if len(env_ids) == 0:
      return
    self._refresh_env_gauntlet_cache(env_ids)
    self.ever_fallen[env_ids] = False
    self.ever_stood_up[env_ids] = False
    self.jump_triggered[env_ids] = False
    self.jump_trigger_timer_s[env_ids] = 0.0
    self.ever_cleared_gap[env_ids] = False
    self.crawl_trigger_active[env_ids] = False
    self.ever_exited_tunnel[env_ids] = False
    self.tunnel_exit_hold_s[env_ids] = 0.0
    self.completed[env_ids] = False
    self._capture_initial_state(env_ids)
    self._update_command_vector()

  def _update_command_vector(self) -> None:
    root_x = self._asset.data.root_link_pos_w[:, 0]
    terrain = self._env.scene.terrain
    assert terrain is not None and terrain.env_origins is not None
    y_err = self._asset.data.root_link_pos_w[:, 1] - terrain.env_origins[:, 1]
    des_yaw = torch.clamp(
      -float(self.cfg.lane_centering_gain) * y_err,
      -float(self.cfg.max_lane_steer_rad),
      float(self.cfg.max_lane_steer_rad),
    )
    _, _, yaw = euler_xyz_from_quat(self._asset.data.root_link_quat_w)
    yaw_err = wrap_to_pi(des_yaw - yaw)
    yaw_cmd = torch.clamp(
      self.cfg.heading_stiffness * yaw_err,
      -self.cfg.max_yaw_rate_cmd,
      self.cfg.max_yaw_rate_cmd,
    )

    in_jump_runup = (
      (root_x >= (self.gap_start_x_w - self.cfg.jump_approach_m))
      & (root_x <= (self.gap_end_x_w + self.cfg.jump_runout_m))
      & (~self.ever_cleared_gap)
    )
    vx = torch.where(
      in_jump_runup,
      torch.full_like(root_x, float(self.cfg.jump_approach_vx_mps)),
      torch.where(
        self.crawl_trigger_active,
        torch.full_like(root_x, float(self.cfg.crawl_vx_mps)),
        torch.full_like(root_x, float(self.cfg.nominal_vx_mps)),
      ),
    )
    active = self.ever_stood_up
    self._command[:, 0] = torch.where(active, vx, torch.zeros_like(vx))
    self._command[:, 1] = 0.0
    self._command[:, 2] = torch.where(active, yaw_cmd, torch.zeros_like(yaw_cmd))

  def _update_command(self, env_ids: torch.Tensor | None) -> None:
    if env_ids is not None:
      self._refresh_env_gauntlet_cache(env_ids)
      self._capture_initial_state(env_ids)
      self._update_command_vector()
      return

    dt = getattr(self, "_dt_step", self._env.step_dt)
    if isinstance(dt, torch.Tensor):
      dt_vec = dt
      active_mask = dt > 0.0
      just_reset_ids = (~active_mask).nonzero(as_tuple=False).squeeze(-1)
    else:
      dt_vec = torch.full((self.num_envs,), float(dt), device=self.device)
      active_mask = torch.ones(self.num_envs, device=self.device, dtype=torch.bool)
      just_reset_ids = torch.empty(0, device=self.device, dtype=torch.long)

    if len(just_reset_ids) > 0:
      self._refresh_env_gauntlet_cache(just_reset_ids)
      self._capture_initial_state(just_reset_ids)

    if active_mask.any():
      root_pos = self._asset.data.root_link_pos_w
      root_x = root_pos[:, 0]
      upright_z = -self._asset.data.projected_gravity_b[:, 2]
      self.ever_fallen |= active_mask & (upright_z <= self.cfg.fallen_max_upright_z)

      terrain = self._env.scene.terrain
      assert terrain is not None and terrain.env_origins is not None
      oz = terrain.env_origins[:, 2]
      rel_z = root_pos[:, 2] - oz
      cos_stand = math.cos(math.radians(self.cfg.max_standup_tilt_deg))
      stood = (
        active_mask
        & self.ever_fallen
        & (root_x < self.plat_x_w)
        & (rel_z >= self.cfg.min_standup_base_z_m)
        & (rel_z <= self.cfg.max_standup_base_z_m)
        & (upright_z >= cos_stand)
        & (self.loaded_foot_count() >= self.cfg.min_standup_loaded_feet)
      )
      self.ever_stood_up |= stood

      should_jump = (
        active_mask
        & self.ever_stood_up
        & (~self.jump_triggered)
        & (root_x >= (self.gap_start_x_w - self.cfg.jump_lead_m))
        & (root_x <= (self.gap_start_x_w + 0.10))
      )
      if should_jump.any():
        self.jump_triggered[should_jump] = True
        self.jump_trigger_timer_s[should_jump] = float(self.cfg.jump_pulse_s)

      decay = active_mask & self.jump_triggered & (self.jump_trigger_timer_s > 0.0)
      if decay.any():
        self.jump_trigger_timer_s[decay] = torch.clamp(
          self.jump_trigger_timer_s[decay] - dt_vec[decay], min=0.0
        )

      cleared = (
        active_mask
        & self.jump_triggered
        & (root_x >= (self.gap_end_x_w + self.cfg.exit_margin_x_m))
        & (root_pos[:, 2] >= (self.lower_z_w + 0.18))
      )
      self.ever_cleared_gap |= cleared

      in_crawl = (
        active_mask
        & self.ever_stood_up
        & (root_x >= (self.tunnel_start_x_w - self.cfg.crawl_lead_m))
        & (root_x <= (self.tunnel_end_x_w + self.cfg.crawl_tail_m))
      )
      self.crawl_trigger_active[active_mask] = in_crawl[active_mask]

      exited = (
        active_mask
        & (root_x >= (self.tunnel_end_x_w + self.cfg.exit_margin_x_m))
        & (root_pos[:, 2] >= (self.lower_z_w + 0.22))
      )
      self.ever_exited_tunnel |= exited
      self.tunnel_exit_hold_s = torch.where(
        active_mask & self.ever_exited_tunnel,
        self.tunnel_exit_hold_s + dt_vec,
        self.tunnel_exit_hold_s,
      )
      self.completed |= self.ever_exited_tunnel & (
        self.tunnel_exit_hold_s >= self.cfg.runout_done_s
      )

    self._update_command_vector()


def _get_gauntlet_cmd(env: ManagerBasedRlEnv, command_name: str) -> GauntletCommand:
  term = env.command_manager.get_term(command_name)
  assert isinstance(term, GauntletCommand), (
    f"Expected GauntletCommand for '{command_name}', got {type(term).__name__}"
  )
  return term


def gauntlet_privileged_state(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Return 4D privileged gauntlet progress state for Critic ONLY."""
  cmd = _get_gauntlet_cmd(env, command_name)
  terrain = env.scene.terrain
  assert terrain is not None and terrain.env_origins is not None
  asset: Entity = env.scene[asset_cfg.name]
  pos = asset.data.root_link_pos_w
  x_rel = torch.clamp((pos[:, 0] - terrain.env_origins[:, 0]) / 25.0, -0.2, 1.5)
  z_rel = torch.clamp((pos[:, 2] - cmd.lower_z_w) / 0.8, -1.0, 2.0)
  stage_frac = (
    cmd.ever_stood_up.float()
    + (pos[:, 0] >= cmd.plat_x_w).float()
    + (pos[:, 0] >= cmd.drop_x_w).float()
    + cmd.ever_cleared_gap.float()
    + cmd.ever_exited_tunnel.float()
  ) / 5.0
  loaded_frac = cmd.loaded_foot_count().float() / 4.0
  return torch.stack((x_rel, z_rel, stage_frac, loaded_frac), dim=-1)


def out_of_gauntlet_corridor(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  edge_margin_m: float = 0.15,
  min_below_lower_m: float = 0.65,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Terminate if Go2 exits corridor laterally, falls in the gap, or leaves deck x-bounds."""
  cmd = _get_gauntlet_cmd(env, command_name)
  terrain = env.scene.terrain
  assert terrain is not None and terrain.env_origins is not None
  asset: Entity = env.scene[asset_cfg.name]
  pos = asset.data.root_link_pos_w
  oy = terrain.env_origins[:, 1]
  too_low_x = pos[:, 0] < (cmd.deck_start_x_w + edge_margin_m)
  too_high_x = pos[:, 0] > (cmd.land_end_x_w - edge_margin_m)
  too_wide_y = torch.abs(pos[:, 1] - oy) > torch.clamp(
    cmd.corridor_half_y - edge_margin_m, min=0.5
  )
  fell_below = pos[:, 2] < (cmd.lower_z_w - float(min_below_lower_m))
  return too_low_x | too_high_x | too_wide_y | fell_below


def gauntlet_completed_timeout(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  runout_hold_s: float = 4.0,
) -> torch.Tensor:
  """Gracefully truncate (time_out=True) after tunnel exit and sustained final runout."""
  cmd = _get_gauntlet_cmd(env, command_name)
  return cmd.completed & (cmd.tunnel_exit_hold_s >= float(runout_hold_s))
