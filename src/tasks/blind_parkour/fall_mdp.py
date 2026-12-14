"""MDP terms for Stage 3A Skill #5: blind pure-proprioceptive fall recovery (self-righting).

Initializes Go2 in near-ground resting rolled/pitched/supine poses on flat ground
and trains a 100% pure-proprioceptive ``47D x 24`` recovery expert (reusing frozen
``Skill #0`` TCN weights via ``load_warm_start(..., load_critic=False)``). Hard
torso/thigh/self ground-contact terminations are disabled; instead upper-body ground
contact uses a deadzone-free smooth quadratic force penalty so resting/rolling
through side and belly support is gentle while high-force shell slams are avoided.
Once stood upright, ``command[:, 0]`` switches from ``0.0`` to ``target_vx`` to
bridge seamlessly into frozen ``Skill #0``.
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
from mjlab.utils.lab_api.math import (
  euler_xyz_from_quat,
  quat_from_euler_xyz,
  wrap_to_pi,
)

from .fall_terrains import (
  DEFAULT_FALL_PATCH_SIZE,
  DEFAULT_FALL_SPAWN_X_M,
  FallRecoveryCatalog,
  parse_fall_catalog_from_mjmodel,
  roll_deg_for_difficulty,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ROBOT_CFG = SceneEntityCfg("robot")

_CANONICAL_GO2_JOINT_NAMES = (
  "FL_hip_joint",
  "FL_thigh_joint",
  "FL_calf_joint",
  "FR_hip_joint",
  "FR_thigh_joint",
  "FR_calf_joint",
  "RL_hip_joint",
  "RL_thigh_joint",
  "RL_calf_joint",
  "RR_hip_joint",
  "RR_thigh_joint",
  "RR_calf_joint",
)


def _resolve_env_ids(
  env: ManagerBasedRlEnv, env_ids: torch.Tensor | slice | None
) -> torch.Tensor:
  all_env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
  if env_ids is None:
    return all_env_ids
  if isinstance(env_ids, slice):
    return all_env_ids[env_ids]
  return env_ids.to(device=env.device, dtype=torch.long)


def _sensor_max_force_n(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  sensor: ContactSensor = env.scene[sensor_name]
  data = sensor.data
  if data.force is not None:
    return torch.linalg.norm(data.force, dim=-1).reshape(env.num_envs, -1).max(dim=-1).values
  if data.force_history is not None:
    return (
      torch.linalg.norm(data.force_history, dim=-1)
      .reshape(env.num_envs, -1)
      .max(dim=-1)
      .values
    )
  assert data.found is not None
  return data.found.reshape(env.num_envs, -1).any(dim=-1).float() * 100.0


def _compute_go2_resting_root_z(
  asset: Entity,
  quat_wxyz: torch.Tensor,
  q_joints: torch.Tensor,
) -> torch.Tensor:
  """Compute exact analytical resting root height above flat ground across all 23 Go2 collision geoms."""
  joint_ids = getattr(asset, "_go2_resting_joint_ids", None)
  if joint_ids is None or joint_ids.device != q_joints.device:
    resolved_ids, resolved_names = asset.find_joints(
      _CANONICAL_GO2_JOINT_NAMES, preserve_order=True
    )
    if len(resolved_ids) != len(_CANONICAL_GO2_JOINT_NAMES):
      raise RuntimeError(
        f"Expected {_CANONICAL_GO2_JOINT_NAMES}, got {resolved_names}"
      )
    joint_ids = torch.tensor(resolved_ids, device=q_joints.device, dtype=torch.long)
    setattr(asset, "_go2_resting_joint_ids", joint_ids)

  q12 = q_joints[:, joint_ids]
  w, x, y, z = quat_wxyz.unbind(-1)
  # World +z unit vector expressed in base frame (3rd row of R_wb):
  uz_x = 2.0 * (x * z - w * y)
  uz_y = 2.0 * (y * z + w * x)
  uz_z = 1.0 - 2.0 * (x * x + y * y)

  # Trunk geoms: base1 box (0.1881, 0.04675, 0.057), base2 cyl (pos=(0.285,0,0.01), r=0.05, h=0.045), base3 sphere (pos=(0.293,0,-0.06), r=0.047)
  z_base1 = -(0.1881 * uz_x.abs() + 0.04675 * uz_y.abs() + 0.057 * uz_z.abs())
  z_base2 = (0.285 * uz_x + 0.01 * uz_z) - (
    0.045 * uz_z.abs() + 0.05 * torch.sqrt((1.0 - uz_z * uz_z).clamp_min(0.0))
  )
  z_base3 = (0.293 * uz_x - 0.06 * uz_z) - 0.047
  min_z = torch.minimum(torch.minimum(z_base1, z_base2), z_base3)

  leg_specs = (
    (0, 0.1934, 0.0465, 1.0),
    (3, 0.1934, -0.0465, -1.0),
    (6, -0.1934, 0.0465, 1.0),
    (9, -0.1934, -0.0465, -1.0),
  )
  for idx0, hx, hy, s_y in leg_specs:
    q_hip = q12[:, idx0]
    q_th = q12[:, idx0 + 1]
    q_ca = q12[:, idx0 + 2]
    ch, sh = torch.cos(q_hip), torch.sin(q_hip)
    uh_x = uz_x
    uh_y = ch * uz_y + sh * uz_z
    uh_z = -sh * uz_y + ch * uz_z
    p_hip_z = hx * uz_x + hy * uz_y

    z_hip_cyl = (
      p_hip_z
      + (s_y * 0.08) * uh_y
      - (0.02 * uh_y.abs() + 0.046 * torch.sqrt((1.0 - uh_y * uh_y).clamp_min(0.0)))
    )
    min_z = torch.minimum(min_z, z_hip_cyl)

    p_th_z = p_hip_z + (s_y * 0.0955) * uh_y
    ct, st = torch.cos(q_th), torch.sin(q_th)
    ut_x = ct * uh_x - st * uh_z
    ut_y = uh_y
    ut_z = st * uh_x + ct * uh_z
    z_thigh = (
      p_th_z
      - 0.1065 * ut_z
      - (0.017 * ut_x.abs() + 0.01225 * ut_y.abs() + 0.1065 * ut_z.abs())
    )
    min_z = torch.minimum(min_z, z_thigh)

    q_tc = q_th + q_ca
    ctc, stc = torch.cos(q_tc), torch.sin(q_tc)
    uc_x = ctc * uh_x - stc * uh_z
    uc_z = stc * uh_x + ctc * uh_z
    p_ca_z = p_th_z - 0.213 * ut_z
    z_calf1 = p_ca_z + 0.01 * uc_x - 0.06 * uc_z - (0.06 * uc_z.abs() + 0.014)
    z_calf2 = p_ca_z + 0.02 * uc_x - 0.148 * uc_z - (0.0325 * uc_z.abs() + 0.012)
    z_foot = p_ca_z - 0.213 * uc_z - 0.022
    min_z = torch.minimum(min_z, torch.minimum(z_foot, torch.minimum(z_calf1, z_calf2)))

  return (-min_z).clamp_min(0.045)


def reset_fallen_pose(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | slice | None,
  *,
  min_roll_deg: float = 55.0,
  max_roll_deg: float = 180.0,
  target_band_start: float = 0.65,
  target_band_low_deg: float = 135.0,
  eval_roll_deg: tuple[float, ...] | None = None,
  max_pitch_deg: float = 30.0,
  joint_pos_noise: float = 0.25,
  supine_focus_prob: float = 0.35,
  spawn_clearance_m: float = 0.008,
  spawn_z_m: float | None = None,
  deterministic: bool = False,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> None:
  """Reset selected envs into curriculum-scaled rolled/pitched/supine poses."""
  resolved = _resolve_env_ids(env, env_ids)
  n = len(resolved)
  if n == 0:
    return

  terrain = env.scene.terrain
  assert terrain is not None and terrain.env_origins is not None
  levels = terrain.terrain_levels[resolved]
  types = terrain.terrain_types[resolved]
  origins = terrain.env_origins[resolved]
  asset: Entity = env.scene[asset_cfg.name]
  dev = env.device

  default_q = asset.data.default_joint_pos[resolved].clone()
  default_dq = asset.data.default_joint_vel[resolved].clone()
  limits = asset.data.soft_joint_pos_limits[resolved]

  max_lvl = max(int(terrain.max_terrain_level) - 1, 1)
  row_rolls = torch.tensor(
    [
      roll_deg_for_difficulty(
        r / float(max_lvl),
        min_roll_deg=min_roll_deg,
        max_roll_deg=max_roll_deg,
        target_band_start=target_band_start,
        target_band_low_deg=target_band_low_deg,
      )
      for r in range(int(terrain.max_terrain_level))
    ],
    device=dev,
    dtype=torch.float32,
  )

  if eval_roll_deg is not None:
    roll_table = torch.tensor([float(x) for x in eval_roll_deg], device=dev, dtype=torch.float32)
    roll_deg = roll_table[types % len(eval_roll_deg)]
    pitch_deg = torch.where(
      torch.abs(torch.abs(roll_deg) - 135.0) < 1e-3,
      torch.full_like(roll_deg, 25.0),
      torch.zeros_like(roll_deg),
    )
    yaw_rad = torch.zeros(n, device=dev, dtype=torch.float32)
    pos_x = origins[:, 0]
    pos_y = origins[:, 1]
    root_vel = torch.zeros((n, 6), device=dev, dtype=torch.float32)
    q = default_q
    dq = default_dq
  elif deterministic:
    roll_deg = row_rolls[torch.clamp(levels, 0, len(row_rolls) - 1)]
    pitch_deg = torch.zeros(n, device=dev, dtype=torch.float32)
    yaw_rad = torch.zeros(n, device=dev, dtype=torch.float32)
    pos_x = origins[:, 0]
    pos_y = origins[:, 1]
    root_vel = torch.zeros((n, 6), device=dev, dtype=torch.float32)
    q = default_q
    dq = default_dq
  else:
    lvl_roll = row_rolls[torch.clamp(levels, 0, len(row_rolls) - 1)]
    lo_roll = torch.clamp(lvl_roll - 25.0, min=35.0)
    roll_mag = lo_roll + torch.rand(n, device=dev) * torch.clamp(lvl_roll - lo_roll, min=0.0)
    roll_sign = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0)
    roll_deg = roll_mag * roll_sign

    d_frac = levels.float() / float(max_lvl)
    p_bound = float(max_pitch_deg) * d_frac
    pitch_deg = (2.0 * torch.rand(n, device=dev) - 1.0) * p_bound
    yaw_rad = (2.0 * torch.rand(n, device=dev) - 1.0) * math.pi

    pos_x = origins[:, 0] + 3.0 + (2.0 * torch.rand(n, device=dev) - 1.0) * 0.30
    pos_y = origins[:, 1] + (2.0 * torch.rand(n, device=dev) - 1.0) * 0.30

    root_vel = torch.zeros((n, 6), device=dev, dtype=torch.float32)
    root_vel[:, 3:6] = (2.0 * torch.rand((n, 3), device=dev) - 1.0) * 0.15

    q = (default_q + (2.0 * torch.rand_like(default_q) - 1.0) * float(joint_pos_noise)).clamp(
      limits[..., 0], limits[..., 1]
    )
    dq = default_dq

    near_supine = (levels >= max(max_lvl - 1, 0)) & (
      torch.rand(n, device=dev) < float(supine_focus_prob)
    )
    roll_mag = torch.where(
      near_supine, 175.0 + torch.rand(n, device=dev) * 5.0, roll_mag
    )
    roll_deg = roll_mag * roll_sign
    pitch_deg = torch.where(
      near_supine, (2.0 * torch.rand(n, device=dev) - 1.0) * 6.0, pitch_deg
    )
    root_vel[:, 3:6] = torch.where(
      near_supine.unsqueeze(-1),
      (2.0 * torch.rand((n, 3), device=dev) - 1.0) * 0.05,
      root_vel[:, 3:6],
    )
    q_near = (
      default_q
      + (2.0 * torch.rand_like(default_q) - 1.0) * (0.4 * float(joint_pos_noise))
    ).clamp(limits[..., 0], limits[..., 1])
    q = torch.where(near_supine.unsqueeze(-1), q_near, q)

  quat = quat_from_euler_xyz(
    torch.deg2rad(roll_deg),
    torch.deg2rad(pitch_deg),
    yaw_rad,
  )
  if spawn_z_m is not None:
    pos_z = origins[:, 2] + float(spawn_z_m)
  else:
    touch_z = _compute_go2_resting_root_z(asset, quat, q)
    if eval_roll_deg is not None or deterministic:
      pos_z = origins[:, 2] + touch_z + float(spawn_clearance_m)
    else:
      pos_z = origins[:, 2] + touch_z + (0.006 + torch.rand(n, device=dev) * 0.014)

  pose = torch.cat([torch.stack([pos_x, pos_y, pos_z], dim=-1), quat], dim=-1)
  asset.write_root_link_pose_to_sim(pose, env_ids=resolved)
  asset.write_root_link_velocity_to_sim(root_vel, env_ids=resolved)
  asset.write_joint_state_to_sim(q, dq, env_ids=resolved)


@dataclass(kw_only=True)
class FallRecoveryCommandCfg(CommandTermCfg):
  """Maintains fall-recovery standup state and transitions ``command[:, 0]`` post-recovery."""

  entity_name: str = "robot"
  foot_sensor_name: str = "feet_ground_contact"
  patch_size: tuple[float, float] = DEFAULT_FALL_PATCH_SIZE
  spawn_x_m: float = DEFAULT_FALL_SPAWN_X_M
  target_vx_range: tuple[float, float] = (0.45, 0.70)
  eval_target_vx: float = 0.55
  heading_stiffness: float = 0.5
  max_yaw_rate_cmd: float = 0.8
  eval_roll_deg: tuple[float, ...] | None = None
  deterministic_command: bool = False
  fallen_max_upright_z: float = 0.70
  min_standup_base_z_m: float = 0.24
  max_standup_base_z_m: float = 0.44
  max_standup_tilt_deg: float = 20.0
  min_standup_loaded_feet: int = 2
  completion_hold_s: float = 0.75

  def build(self, env: ManagerBasedRlEnv) -> FallRecoveryCommand:
    return FallRecoveryCommand(self, env)


class FallRecoveryCommand(CommandTerm):
  """Tracks self-righting completion and activates forward velocity command once stood."""

  cfg: FallRecoveryCommandCfg

  def __init__(self, cfg: FallRecoveryCommandCfg, env: ManagerBasedRlEnv) -> None:
    self._asset: Entity = env.scene[cfg.entity_name]
    n = env.num_envs
    dev = env.device

    self.target_vx = torch.full((n,), float(cfg.eval_target_vx), device=dev)
    self._command = torch.zeros(n, 3, device=dev)

    self.init_roll_deg = torch.zeros(n, device=dev)
    self.init_yaw = torch.zeros(n, device=dev)
    self.deck_min_x_w = torch.zeros(n, device=dev)
    self.deck_max_x_w = torch.zeros(n, device=dev)
    self.deck_half_y = torch.zeros(n, device=dev)
    self.deck_z_w = torch.zeros(n, device=dev)

    self.ever_fallen = torch.zeros(n, device=dev, dtype=torch.bool)
    self.max_upright_z = torch.full((n,), -1.0, device=dev)
    self.stood_up = torch.zeros(n, device=dev, dtype=torch.bool)
    self.ever_stood_up = torch.zeros(n, device=dev, dtype=torch.bool)
    self.standup_hold_s = torch.zeros(n, device=dev)
    self.completed = torch.zeros(n, device=dev, dtype=torch.bool)
    self._dt_step: float | torch.Tensor = env.step_dt

    self._catalog: FallRecoveryCatalog | None = None
    super().__init__(cfg, env)

    self._build_catalog_from_mjmodel()
    self._refresh_env_fall_cache(torch.arange(self.num_envs, device=self.device))

    self.metrics["upright_z"] = torch.zeros(n, device=dev)
    self.metrics["stood_up"] = torch.zeros(n, device=dev)
    self.metrics["completed"] = torch.zeros(n, device=dev)
    self.metrics["init_roll_deg"] = torch.zeros(n, device=dev)

  def _build_catalog_from_mjmodel(self) -> None:
    terrain = self._env.scene.terrain
    if terrain is None or terrain.terrain_origins is None:
      raise RuntimeError(
        "FallRecoveryCommand requires a generated TerrainEntity with terrain_origins."
      )
    self._catalog = parse_fall_catalog_from_mjmodel(
      self._env.sim.mj_model,
      terrain.terrain_origins,
      self.cfg.patch_size,
      spawn_x_m=self.cfg.spawn_x_m,
      device=self.device,
    )

  def _refresh_env_fall_cache(self, env_ids: torch.Tensor) -> None:
    if len(env_ids) == 0 or self._catalog is None:
      return
    terrain = self._env.scene.terrain
    assert terrain is not None and terrain.env_origins is not None
    levels = terrain.terrain_levels[env_ids]
    types = terrain.terrain_types[env_ids]
    origins = terrain.env_origins[env_ids]

    self.deck_min_x_w[env_ids] = origins[:, 0] + self._catalog.deck_min_x_rel[levels, types]
    self.deck_max_x_w[env_ids] = origins[:, 0] + self._catalog.deck_max_x_rel[levels, types]
    self.deck_half_y[env_ids] = self._catalog.deck_half_y[levels, types]
    self.deck_z_w[env_ids] = origins[:, 2] + self._catalog.deck_z_rel[levels, types]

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
    self.metrics["upright_z"][:] = -self._asset.data.projected_gravity_b[:, 2]
    self.metrics["stood_up"][:] = self.stood_up.float()
    self.metrics["completed"][:] = self.completed.float()
    self.metrics["init_roll_deg"][:] = self.init_roll_deg

  def _capture_initial_fall_state(self, env_ids: torch.Tensor) -> None:
    if len(env_ids) == 0:
      return
    terrain = self._env.scene.terrain
    assert terrain is not None and terrain.terrain_types is not None
    quat = self._asset.data.root_link_quat_w[env_ids]
    _, _, yaw = euler_xyz_from_quat(quat)
    upright_z = torch.clamp(
      1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2), -1.0, 1.0
    )
    if self.cfg.eval_roll_deg is not None:
      roll_table = torch.tensor(
        [abs(float(x)) for x in self.cfg.eval_roll_deg],
        device=self.device,
        dtype=torch.float32,
      )
      types = terrain.terrain_types[env_ids]
      self.init_roll_deg[env_ids] = roll_table[types % len(self.cfg.eval_roll_deg)]
      self.init_yaw[env_ids] = 0.0
    else:
      self.init_roll_deg[env_ids] = torch.rad2deg(torch.acos(upright_z))
      self.init_yaw[env_ids] = yaw

    self.ever_fallen[env_ids] = upright_z <= self.cfg.fallen_max_upright_z
    self.max_upright_z[env_ids] = upright_z

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    if len(env_ids) == 0:
      return
    self._refresh_env_fall_cache(env_ids)
    self.ever_fallen[env_ids] = False
    self.max_upright_z[env_ids] = -1.0
    self.stood_up[env_ids] = False
    self.ever_stood_up[env_ids] = False
    self.standup_hold_s[env_ids] = 0.0
    self.completed[env_ids] = False

    if self.cfg.deterministic_command:
      self.target_vx[env_ids] = float(self.cfg.eval_target_vx)
    else:
      lo, hi = self.cfg.target_vx_range
      u = torch.rand(len(env_ids), device=self.device)
      self.target_vx[env_ids] = lo + u * (hi - lo)

    self._capture_initial_fall_state(env_ids)
    self._update_command_vector()

  def _update_command_vector(self) -> None:
    _, _, yaw = euler_xyz_from_quat(self._asset.data.root_link_quat_w)
    target_yaw = (
      torch.zeros_like(yaw) if self.cfg.eval_roll_deg is not None else self.init_yaw
    )
    yaw_err = wrap_to_pi(target_yaw - yaw)
    yaw_cmd = torch.clamp(
      self.cfg.heading_stiffness * yaw_err,
      -self.cfg.max_yaw_rate_cmd,
      self.cfg.max_yaw_rate_cmd,
    )
    active = self.ever_stood_up
    self._command[:, 0] = torch.where(active, self.target_vx, torch.zeros_like(self.target_vx))
    self._command[:, 1] = 0.0
    self._command[:, 2] = torch.where(active, yaw_cmd, torch.zeros_like(yaw_cmd))

  def _update_command(self, env_ids: torch.Tensor | None) -> None:
    terrain = self._env.scene.terrain
    assert terrain is not None and terrain.env_origins is not None

    if env_ids is not None:
      self._refresh_env_fall_cache(env_ids)
      self._capture_initial_fall_state(env_ids)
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
      self._refresh_env_fall_cache(just_reset_ids)
      self._capture_initial_fall_state(just_reset_ids)
      self.metrics["init_roll_deg"][just_reset_ids] = self.init_roll_deg[just_reset_ids]

    if active_mask.any():
      root_pos = self._asset.data.root_link_pos_w
      upright_z = -self._asset.data.projected_gravity_b[:, 2]
      self.ever_fallen |= active_mask & (upright_z <= self.cfg.fallen_max_upright_z)
      self.max_upright_z = torch.where(
        active_mask,
        torch.maximum(self.max_upright_z, upright_z),
        self.max_upright_z,
      )

      loaded_feet = self.loaded_foot_count()
      rel_z = root_pos[:, 2] - self.deck_z_w
      cos_max_tilt = math.cos(math.radians(self.cfg.max_standup_tilt_deg))
      upright_ok = (
        active_mask
        & self.ever_fallen
        & (rel_z >= self.cfg.min_standup_base_z_m)
        & (rel_z <= self.cfg.max_standup_base_z_m)
        & (upright_z >= cos_max_tilt)
      )
      stood = upright_ok & (loaded_feet >= self.cfg.min_standup_loaded_feet)
      self.stood_up[active_mask] = stood[active_mask]
      self.ever_stood_up |= stood

      next_hold = torch.where(
        stood,
        self.standup_hold_s + dt_vec,
        self.standup_hold_s,
      )
      self.standup_hold_s = torch.where(
        active_mask & (~upright_ok),
        torch.zeros_like(self.standup_hold_s),
        next_hold,
      )
      self.completed |= (
        self.ever_stood_up
        & upright_ok
        & (self.standup_hold_s >= self.cfg.completion_hold_s)
      )

    self._update_command_vector()


def _get_fall_cmd(env: ManagerBasedRlEnv, command_name: str) -> FallRecoveryCommand:
  term = env.command_manager.get_term(command_name)
  assert isinstance(term, FallRecoveryCommand), (
    f"Expected FallRecoveryCommand for '{command_name}', got {type(term).__name__}"
  )
  return term


##
# Privileged Critic Observation (Critic-ONLY — never added to blind Actor)
##


def fall_recovery_privileged_state(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Return 4D privileged self-righting state for Critic ONLY."""
  cmd = _get_fall_cmd(env, command_name)
  asset: Entity = env.scene[asset_cfg.name]
  upright_z = torch.clamp(-asset.data.projected_gravity_b[:, 2], -1.0, 1.0)
  rel_z = torch.clamp((asset.data.root_link_pos_w[:, 2] - cmd.deck_z_w) / 0.5, -1.0, 2.0)
  loaded_frac = cmd.loaded_foot_count().float() / 4.0
  hold_frac = torch.clamp(
    cmd.standup_hold_s / max(float(cmd.cfg.completion_hold_s), 1e-4), 0.0, 1.0
  )
  return torch.stack((upright_z, rel_z, loaded_frac, hold_frac), dim=-1)


##
# Skill #5 Blind Fall Recovery Rewards
##


def recovery_upright_orientation(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Smooth upright reward with non-zero gradient from supine (180 deg) to standing (0 deg)."""
  asset: Entity = env.scene[asset_cfg.name]
  upright_z = torch.clamp(-asset.data.projected_gravity_b[:, 2], -1.0 + 1e-5, 1.0 - 1e-5)
  tilt_frac = 1.0 - torch.acos(upright_z) / math.pi
  return tilt_frac + torch.exp(-torch.clamp(1.0 - upright_z, min=0.0) / 0.15)


def recovery_base_height(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  target_height_m: float = 0.32,
  std: float = 0.06,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Gated nominal base-height tracking as Go2 approaches upright orientation."""
  cmd = _get_fall_cmd(env, command_name)
  asset: Entity = env.scene[asset_cfg.name]
  upright_z = -asset.data.projected_gravity_b[:, 2]
  upright_gate = torch.clamp((upright_z - 0.35) / 0.65, 0.0, 1.0)
  rel_z = asset.data.root_link_pos_w[:, 2] - cmd.deck_z_w
  return torch.exp(-torch.square((rel_z - target_height_m) / max(std, 1e-4))) * upright_gate


def recovery_foot_support(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Encourage four-foot support weighted by upright alignment."""
  cmd = _get_fall_cmd(env, command_name)
  asset: Entity = env.scene[asset_cfg.name]
  upright_z = -asset.data.projected_gravity_b[:, 2]
  upright_gate = torch.clamp((upright_z - 0.35) / 0.65, 0.0, 1.0)
  return (cmd.loaded_foot_count().float() / 4.0) * upright_gate


def recovery_stand_nominal_pose(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Pull joints smoothly back to nominal standing posture as upright alignment improves."""
  asset: Entity = env.scene[asset_cfg.name]
  upright_z = -asset.data.projected_gravity_b[:, 2]
  upright_gate = torch.clamp((upright_z - 0.35) / 0.65, 0.0, 1.0)
  err_sq = torch.sum(torch.square(asset.data.joint_pos - asset.data.default_joint_pos), dim=-1)
  return torch.exp(-err_sq / 1.5) * upright_gate


def recovery_post_stand_velocity(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  std: float = 0.25,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Track body-frame forward velocity once Go2 has stood up for seamless Skill #0 bridge."""
  cmd = _get_fall_cmd(env, command_name)
  asset: Entity = env.scene[asset_cfg.name]
  upright_z = -asset.data.projected_gravity_b[:, 2]
  vx_b = asset.data.root_link_lin_vel_b[:, 0]
  gate = (cmd.ever_stood_up & (upright_z >= 0.85)).float()
  return torch.exp(-torch.square((vx_b - cmd.target_vx) / max(std, 1e-4))) * gate


def recovery_upper_contact_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
  nominal_weight_n: float = 150.0,
) -> torch.Tensor:
  """Smooth deadzone-free quadratic shell and thigh ground-contact force cost.

  Allows gentle static belly/side weight support (~150 N -> cost ~1.0) during
  progressive rolling and leg folding while heavily penalizing high-force shell
  slams (e.g. 750-986 N -> cost 25-43), and vanishes (0.0) once standing on feet.
  """
  del asset_cfg
  scale = max(float(nominal_weight_n), 1.0)
  base_f = _sensor_max_force_n(env, "base_ground_touch")
  thigh_f = _sensor_max_force_n(env, "thigh_ground_touch")
  log_dict = env.extras.setdefault("log", {})
  log_dict["Metrics/base_shell_force_max"] = base_f.max()
  log_dict["Metrics/thigh_force_max"] = thigh_f.max()
  return torch.square(base_f / scale) + 0.5 * torch.square(thigh_f / scale)


def recovery_leg_self_collision_penalty(
  env: ManagerBasedRlEnv,
  sensor_name: str = "leg_self_contact",
) -> torch.Tensor:
  """Soft penalty for inter-leg self-collision (replaces hard termination during rolls)."""
  sensor: ContactSensor = env.scene[sensor_name]
  data = sensor.data
  if data.found is not None:
    return (data.found > 0).reshape(env.num_envs, -1).any(dim=-1).float()
  assert data.force_history is not None
  return (
    torch.linalg.norm(data.force_history, dim=-1).reshape(env.num_envs, -1).max(dim=-1).values
    > 0.0
  ).float()


##
# Terminations & Curriculum
##


def out_of_recovery_arena(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  edge_margin_m: float = 0.25,
  min_rel_z_m: float = -0.50,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Terminate only if Go2 slides off the compiled recovery pad or falls below it."""
  cmd = _get_fall_cmd(env, command_name)
  terrain = env.scene.terrain
  assert terrain is not None and terrain.env_origins is not None
  asset: Entity = env.scene[asset_cfg.name]
  pos = asset.data.root_link_pos_w
  origin_y = terrain.env_origins[:, 1]
  too_low_x = pos[:, 0] < (cmd.deck_min_x_w + edge_margin_m)
  too_high_x = pos[:, 0] > (cmd.deck_max_x_w - edge_margin_m)
  too_wide_y = torch.abs(pos[:, 1] - origin_y) > torch.clamp(
    cmd.deck_half_y - edge_margin_m, min=0.5
  )
  fell_below = (pos[:, 2] - cmd.deck_z_w) < min_rel_z_m
  return too_low_x | too_high_x | too_wide_y | fell_below


def fall_recovery_completed_timeout(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  runout_hold_s: float = 1.50,
) -> torch.Tensor:
  """Gracefully truncate (time_out=True) after sustained upright recovery & runout."""
  cmd = _get_fall_cmd(env, command_name)
  return cmd.completed & (cmd.standup_hold_s >= runout_hold_s)


def _mean_curriculum_roll_deg(terrain: object) -> torch.Tensor:
  max_lvl = max(int(getattr(terrain, "max_terrain_level", 1)) - 1, 1)
  levels = getattr(terrain, "terrain_levels", None)
  if levels is None:
    return torch.tensor(180.0)
  row_rolls = torch.tensor(
    [roll_deg_for_difficulty(r / float(max_lvl)) for r in range(max_lvl + 1)],
    device=levels.device,
    dtype=torch.float32,
  )
  return torch.mean(row_rolls[torch.clamp(levels, 0, max_lvl)])


def fall_recovery_terrain_levels(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | slice | None,
  command_name: str = "twist",
  replay_prob: float = 0.10,
  top_stay_prob: float = 0.70,
) -> dict[str, torch.Tensor]:
  """Slice-safe frontier curriculum ramping initial fall roll from 55 deg -> 180 deg."""
  terrain = env.scene.terrain
  assert terrain is not None and terrain.terrain_origins is not None
  assert terrain.env_origins is not None
  cmd = _get_fall_cmd(env, command_name)
  resolved_ids = _resolve_env_ids(env, env_ids)

  if env.common_step_counter == 0 or len(resolved_ids) == 0:
    levels = terrain.terrain_levels.float()
    return {
      "mean_level": torch.mean(levels),
      "max_level": torch.max(levels),
      "mean_roll_deg": _mean_curriculum_roll_deg(terrain),
    }

  cur = terrain.terrain_levels[resolved_ids]
  max_lvl = max(int(terrain.max_terrain_level) - 1, 0)
  n = len(resolved_ids)
  device = cur.device

  succeeded = cmd.completed[resolved_ids] | cmd.ever_stood_up[resolved_ids]
  failed_roll = (~cmd.ever_stood_up[resolved_ids]) & (cmd.max_upright_z[resolved_ids] < 0.55)

  u_act = torch.rand(n, device=device)
  u_samp = torch.rand(n, device=device)
  new_levels = cur.clone()

  up_mid = succeeded & (cur < max_lvl)
  replay_mid = up_mid & (u_act < replay_prob)
  advance_mid = up_mid & (~replay_mid)
  replay_mid_lvl = (u_samp * (cur + 1).float()).long()
  new_levels = torch.where(advance_mid, cur + 1, new_levels)
  new_levels = torch.where(replay_mid, replay_mid_lvl, new_levels)

  at_top = succeeded & (cur >= max_lvl)
  stay_top = at_top & (u_act < top_stay_prob)
  replay_top = at_top & (~stay_top)
  replay_top_lvl = (
    (u_samp * float(max_lvl)).long() if max_lvl > 0 else torch.zeros_like(cur)
  )
  new_levels = torch.where(stay_top, torch.full_like(cur, max_lvl), new_levels)
  new_levels = torch.where(replay_top, replay_top_lvl, new_levels)

  do_demote = failed_roll & (cur > 0)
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
    "mean_roll_deg": _mean_curriculum_roll_deg(terrain),
  }
