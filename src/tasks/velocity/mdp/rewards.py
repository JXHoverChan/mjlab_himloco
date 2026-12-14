from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import BuiltinSensor, ContactSensor
from mjlab.sensor.terrain_height_sensor import TerrainHeightSensor
from mjlab.utils.lab_api.math import quat_apply_inverse
from mjlab.utils.lab_api.string import (
  resolve_matching_names_values,
)

from .command_utils import is_standing_command

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def track_linear_velocity(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward for tracking the commanded base linear velocity.

  The commanded z velocity is assumed to be zero.
  """
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  actual = asset.data.root_link_lin_vel_b
  xy_error = torch.sum(torch.square(command[:, :2] - actual[:, :2]), dim=1)
  z_error = torch.square(actual[:, 2])
  lin_vel_error = xy_error + (2 * z_error)
  return torch.exp(-lin_vel_error / std**2)


def track_angular_velocity(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward heading error for heading-controlled envs, angular velocity for others.

  The commanded xy angular velocities are assumed to be zero.
  """
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  actual = asset.data.root_link_ang_vel_b
  z_error = torch.square(command[:, 2] - actual[:, 2])
  xy_error = torch.sum(torch.square(actual[:, :2]), dim=1)
  ang_vel_error = z_error + (0.05 * xy_error)
  return torch.exp(-ang_vel_error / std**2)


def track_planar_velocity(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Track body-frame XY commands independently of vertical motion."""
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None
  error = torch.sum((command[:, :2] - asset.data.root_link_lin_vel_b[:, :2]) ** 2, dim=1)
  return torch.exp(-error / std**2)


def track_planar_velocity_reciprocal(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Bounded XY tracking reward with a polynomial, rather than exponential, tail.

  For the normalized squared error x, 1/(1+x) and exp(-x) both have
  maximum 1 and the same quadratic curvature in velocity error at zero.
  The slower decay isolates a test of reward sensitivity at large errors.
  """
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None
  error = torch.sum((command[:, :2] - asset.data.root_link_lin_vel_b[:, :2]) ** 2, dim=1)
  return torch.reciprocal(1.0 + error / std**2)


def track_planar_velocity_anisotropic(
  env: ManagerBasedRlEnv,
  std_x: float,
  std_y: float,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Track body-frame XY velocity with independent forward/lateral error scales.

  These are exponential-kernel scales, not hard error limits. An error equal
  to one axis's scale, with zero error on the other axis, yields exp(-1).
  """
  if not all(math.isfinite(std) and std > 0 for std in (std_x, std_y)):
    raise ValueError("Velocity tracking scales must be finite and positive.")
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None
  error = command[:, :2] - asset.data.root_link_lin_vel_b[:, :2]
  scaled_error = (error[:, 0] / std_x).square() + (error[:, 1] / std_y).square()
  return torch.exp(-scaled_error)


def track_yaw_velocity(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Track body-frame yaw commands independently of roll/pitch motion."""
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None
  error = (command[:, 2] - asset.data.root_link_ang_vel_b[:, 2]) ** 2
  return torch.exp(-error / std**2)


def track_planar_velocity_laplace(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Bounded reward exp(-||v_command-v_body||_2 / std), without a squared norm.

  The scale has units of m/s.  This changes the training objective, not the
  action interface or the failure-inclusive benchmark.  No vertical velocity,
  command-dependent threshold, or privileged policy observation is introduced.
  """
  if not math.isfinite(std) or std <= 0:
    raise ValueError("Velocity tracking scale must be finite and positive.")
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None
  error = torch.linalg.vector_norm(command[:, :2] - asset.data.root_link_lin_vel_b[:, :2], dim=1)
  return torch.exp(-error / std)


def track_planar_velocity_multiscale(
  env: ManagerBasedRlEnv,
  fine_std: float,
  coarse_std: float,
  fine_weight: float,
  command_name: str,
  mid_std: float = 0.0,
  mid_weight: float = 0.0,
  linear_weight: float = 0.0,
  linear_max_err: float = 2.5,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Bounded mixture of a sharp Laplace core, optional mid-scale exponential, linear hinge, and heavy tail.

  Preserves sharp local gradients near zero error while preventing gradient
  vanishing during mid/large-error climbing or launch transients on steep slopes and stairs.
  """
  if not math.isfinite(fine_std) or fine_std <= 0:
    raise ValueError("fine_std must be finite and positive.")
  if not math.isfinite(coarse_std) or coarse_std <= 0:
    raise ValueError("coarse_std must be finite and positive.")
  if not math.isfinite(fine_weight) or not 0.0 <= fine_weight <= 1.0:
    raise ValueError("fine_weight must lie in [0, 1].")
  if not math.isfinite(mid_weight) or mid_weight < 0.0:
    raise ValueError("mid_weight must be finite and non-negative.")
  if not math.isfinite(linear_weight) or linear_weight < 0.0:
    raise ValueError("linear_weight must be finite and non-negative.")
  if fine_weight + mid_weight + linear_weight > 1.0 + 1.0e-12:
    raise ValueError("fine_weight + mid_weight + linear_weight must not exceed 1.0.")
  if mid_weight > 0.0 and (not math.isfinite(mid_std) or mid_std <= 0.0):
    raise ValueError("mid_std must be finite and positive when mid_weight > 0.")
  if linear_weight > 0.0 and (not math.isfinite(linear_max_err) or linear_max_err <= 0.0):
    raise ValueError("linear_max_err must be finite and positive when linear_weight > 0.")
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None
  error = torch.linalg.vector_norm(command[:, :2] - asset.data.root_link_lin_vel_b[:, :2], dim=1)
  fine = torch.exp(-error / fine_std)
  coarse = torch.reciprocal(1.0 + error / coarse_std)
  coarse_weight = max(0.0, 1.0 - fine_weight - mid_weight - linear_weight)
  result = fine_weight * fine + coarse_weight * coarse
  if mid_weight > 0.0:
    result = result + mid_weight * torch.exp(-error / mid_std)
  if linear_weight > 0.0:
    result = result + linear_weight * (1.0 - error / linear_max_err).clamp_min(0.0)
  return result


def track_yaw_velocity_laplace(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Bounded yaw reward exp(-|yaw_command-yaw_body| / std), scale in rad/s."""
  if not math.isfinite(std) or std <= 0:
    raise ValueError("Yaw tracking scale must be finite and positive.")
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None
  error = (command[:, 2] - asset.data.root_link_ang_vel_b[:, 2]).abs()
  return torch.exp(-error / std)


def track_yaw_velocity_motion_gated(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  gate_min_speed: float = 0.30,
  gate_full_speed: float = 0.70,
  stall_yaw_floor: float = 0.25,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Track yaw velocity while gating free-rider yaw rewards when stalling under high planar commands."""
  if not math.isfinite(std) or std <= 0.0:
    raise ValueError("Yaw tracking scale must be finite and positive.")
  if not (
    math.isfinite(gate_min_speed)
    and math.isfinite(gate_full_speed)
    and 0.0 <= gate_min_speed < gate_full_speed
  ):
    raise ValueError("gate_min_speed and gate_full_speed must satisfy 0 <= min < full.")
  if not math.isfinite(stall_yaw_floor) or not 0.0 <= stall_yaw_floor <= 1.0:
    raise ValueError("stall_yaw_floor must lie in [0, 1].")
  base_yaw = track_yaw_velocity_laplace(
    env, std=std, command_name=command_name, asset_cfg=asset_cfg,
  )
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None
  cmd_xy = command[:, :2]
  cmd_speed = torch.linalg.vector_norm(cmd_xy, dim=1)
  vel_xy = asset.data.root_link_lin_vel_b[:, :2]
  along_speed = (vel_xy * cmd_xy).sum(dim=1) / cmd_speed.clamp_min(1.0e-6)
  fulfill = (along_speed / cmd_speed.clamp_min(1.0e-6)).clamp(0.0, 1.0)
  active_gate = stall_yaw_floor + (1.0 - stall_yaw_floor) * fulfill
  alpha = ((cmd_speed - gate_min_speed) / (gate_full_speed - gate_min_speed)).clamp(0.0, 1.0)
  return base_yaw * ((1.0 - alpha) + alpha * active_gate)


def _body_yaw_from_quat(quat: torch.Tensor) -> torch.Tensor:
  w, x, y, z = quat.unbind(-1)
  return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _yaw_rate_gate(
  command: torch.Tensor,
  actual_ang_vel_b: torch.Tensor,
  *,
  yaw_err_deadzone: float | torch.Tensor,
  yaw_err_scale: float,
  min_yaw_gate: float,
) -> torch.Tensor:
  yaw_err = (command[:, 2] - actual_ang_vel_b[:, 2]).abs()
  excess = (yaw_err - yaw_err_deadzone).clamp_min(0.0) / yaw_err_scale
  return min_yaw_gate + (1.0 - min_yaw_gate) * torch.exp(-excess.square())


def _effective_yaw_err_deadzone(
  cmd_yaw_abs: torch.Tensor,
  *,
  yaw_err_deadzone: float,
  zero_yaw_rate_deadzone: float | None,
  yaw_cmd_threshold: float,
  yaw_cmd_rate_gain: float = 0.0,
) -> float | torch.Tensor:
  """Select passive yaw-bump tolerance at zero yaw command and command-scaled deadzone during turns."""
  active_deadzone = yaw_err_deadzone + yaw_cmd_rate_gain * cmd_yaw_abs
  if zero_yaw_rate_deadzone is None:
    return active_deadzone if yaw_cmd_rate_gain != 0.0 else yaw_err_deadzone
  return torch.where(
    cmd_yaw_abs < yaw_cmd_threshold,
    torch.full_like(cmd_yaw_abs, zero_yaw_rate_deadzone),
    active_deadzone,
  )


def _heading_rotated_command_xy(
  command_xy: torch.Tensor,
  cmd_yaw_abs: torch.Tensor,
  delta_psi: torch.Tensor,
  *,
  yaw_cmd_threshold: float,
  heading_deadzone: float,
) -> torch.Tensor:
  excess = torch.where(
    cmd_yaw_abs < yaw_cmd_threshold,
    delta_psi.sign() * (delta_psi.abs() - heading_deadzone).clamp_min(0.0),
    torch.zeros_like(delta_psi),
  )
  cos_e = torch.cos(excess)
  sin_e = torch.sin(excess)
  cx, cy = command_xy[:, 0], command_xy[:, 1]
  return torch.stack((cx * cos_e + cy * sin_e, -cx * sin_e + cy * cos_e), dim=-1)


def _uturn_suppression_gate(
  cmd_yaw_abs: torch.Tensor,
  delta_psi: torch.Tensor,
  *,
  yaw_cmd_threshold: float,
  uturn_start_rad: float | None,
  uturn_full_rad: float | None,
) -> float | torch.Tensor:
  """Smoothstep C^1 suppression of large launch-heading reversals on straight commands."""
  if uturn_start_rad is None and uturn_full_rad is None:
    return 1.0
  if (
    uturn_start_rad is None
    or uturn_full_rad is None
    or not math.isfinite(uturn_start_rad)
    or not math.isfinite(uturn_full_rad)
    or not 0.0 < uturn_start_rad < uturn_full_rad <= math.pi
  ):
    raise ValueError("uturn_start_rad and uturn_full_rad must both be None or satisfy 0 < start < full <= pi.")
  t = ((delta_psi.abs() - uturn_start_rad) / (uturn_full_rad - uturn_start_rad)).clamp(0.0, 1.0)
  mult = 1.0 - t * t * (3.0 - 2.0 * t)
  return torch.where(cmd_yaw_abs < yaw_cmd_threshold, mult, torch.ones_like(mult))


class _HeadingAnchorMixin:
  """Stateful base class tracking per-episode launch heading relative to reset orientation."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    self.asset_cfg = cfg.params.get("asset_cfg", _DEFAULT_ASSET_CFG)
    self.asset: Entity = env.scene[self.asset_cfg.name]
    quat = self.asset.data.root_link_quat_w
    num_envs = int(getattr(env, "num_envs", quat.shape[0]))
    device = getattr(env, "device", quat.device)
    self.anchor_yaw = torch.zeros(num_envs, dtype=quat.dtype, device=device)
    self.anchor_initialized = torch.zeros(num_envs, dtype=torch.bool, device=device)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self.anchor_initialized[env_ids] = False

  def _update_heading_delta(
    self,
    env: ManagerBasedRlEnv,
    command_name: str,
    command_threshold: float,
    yaw_cmd_threshold: float,
    asset_cfg: SceneEntityCfg,
  ) -> tuple[Entity, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if asset_cfg.name != self.asset_cfg.name:
      raise ValueError("Heading-anchor reward term asset changed after initialization")
    if not math.isfinite(command_threshold) or command_threshold < 0.0:
      raise ValueError("command_threshold must be finite and non-negative.")
    if not math.isfinite(yaw_cmd_threshold) or yaw_cmd_threshold <= 0.0:
      raise ValueError("yaw_cmd_threshold must be finite and positive.")
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    assert command is not None, f"Command '{command_name}' not found."
    psi = _body_yaw_from_quat(asset.data.root_link_quat_w)
    cmd_speed = torch.linalg.vector_norm(command[:, :2], dim=1)
    cmd_yaw_abs = command[:, 2].abs()
    refresh = (~self.anchor_initialized) | (
      (cmd_speed <= command_threshold) & (cmd_yaw_abs <= yaw_cmd_threshold)
    )
    self.anchor_yaw = torch.where(refresh, psi, self.anchor_yaw)
    self.anchor_initialized.fill_(True)
    diff = psi - self.anchor_yaw
    delta_psi = torch.atan2(torch.sin(diff), torch.cos(diff))
    return asset, command, psi, cmd_speed, cmd_yaw_abs, delta_psi


class track_yaw_velocity_anchor_gated(_HeadingAnchorMixin):
  """Track yaw velocity while gating free-rider yaw rewards on anchor-aligned stalling or 180-deg turnarounds."""

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    std: float,
    command_name: str,
    gate_min_speed: float = 0.30,
    gate_full_speed: float = 0.70,
    gate_speed_frac: float = 0.75,
    stall_yaw_floor: float = 0.25,
    yaw_cmd_threshold: float = 0.05,
    heading_deadzone: float = 0.45,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    gate_ramp_speed: float | None = None,
    uturn_start_rad: float | None = None,
    uturn_full_rad: float | None = None,
  ) -> torch.Tensor:
    if not math.isfinite(std) or std <= 0.0:
      raise ValueError("std must be finite and positive.")
    if not (
      math.isfinite(gate_min_speed)
      and math.isfinite(gate_full_speed)
      and 0.0 <= gate_min_speed < gate_full_speed
    ):
      raise ValueError("gate_min_speed and gate_full_speed must satisfy 0 <= min < full.")
    ramp_speed = gate_full_speed if gate_ramp_speed is None else gate_ramp_speed
    if not (math.isfinite(ramp_speed) and gate_min_speed < ramp_speed):
      raise ValueError("gate_ramp_speed must be finite and greater than gate_min_speed.")
    if not math.isfinite(gate_speed_frac) or not 0.0 < gate_speed_frac <= 1.0:
      raise ValueError("gate_speed_frac must lie in (0, 1].")
    if not math.isfinite(stall_yaw_floor) or not 0.0 <= stall_yaw_floor <= 1.0:
      raise ValueError("stall_yaw_floor must lie in [0, 1].")
    if not math.isfinite(heading_deadzone) or heading_deadzone < 0.0:
      raise ValueError("heading_deadzone must be finite and non-negative.")
    base = track_yaw_velocity_laplace(env, std=std, command_name=command_name, asset_cfg=asset_cfg)
    asset, command, _, cmd_speed, cmd_yaw_abs, delta_psi = self._update_heading_delta(
      env, command_name, gate_min_speed, yaw_cmd_threshold, asset_cfg,
    )
    cmd_eff = _heading_rotated_command_xy(
      command[:, :2],
      cmd_yaw_abs,
      delta_psi,
      yaw_cmd_threshold=yaw_cmd_threshold,
      heading_deadzone=heading_deadzone,
    )
    along_speed = (asset.data.root_link_lin_vel_b[:, :2] * cmd_eff).sum(dim=1) / cmd_speed.clamp_min(1.0e-6)
    v_ref = torch.minimum(
      torch.full_like(cmd_speed, gate_full_speed),
      gate_speed_frac * cmd_speed,
    ).clamp_min(1.0e-6)
    fulfill = (along_speed / v_ref).clamp(0.0, 1.0)
    alpha = ((cmd_speed - gate_min_speed) / (ramp_speed - gate_min_speed)).clamp(0.0, 1.0)
    gate = 1.0 - alpha * (1.0 - stall_yaw_floor) * (1.0 - fulfill)
    g_uturn = _uturn_suppression_gate(
      cmd_yaw_abs,
      delta_psi,
      yaw_cmd_threshold=yaw_cmd_threshold,
      uturn_start_rad=uturn_start_rad,
      uturn_full_rad=uturn_full_rad,
    )
    if isinstance(g_uturn, torch.Tensor):
      gate = gate * torch.where(cmd_speed > gate_min_speed, g_uturn, torch.ones_like(g_uturn))
    return base * gate


class track_planar_velocity_heading_coupled(_HeadingAnchorMixin):
  """Multiscale planar velocity reward gated by yaw-rate fidelity and launch heading retention."""

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    fine_std: float,
    coarse_std: float,
    fine_weight: float,
    command_name: str,
    mid_std: float = 0.0,
    mid_weight: float = 0.0,
    linear_weight: float = 0.0,
    linear_max_err: float = 2.5,
    command_threshold: float = 0.10,
    yaw_cmd_threshold: float = 0.05,
    yaw_err_deadzone: float = 0.20,
    zero_yaw_rate_deadzone: float | None = None,
    yaw_cmd_rate_gain: float = 0.0,
    yaw_err_scale: float = 0.45,
    min_yaw_gate: float = 0.15,
    heading_deadzone: float = 0.55,
    heading_scale: float = 0.50,
    min_heading_gate: float = 0.10,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    uturn_start_rad: float | None = None,
    uturn_full_rad: float | None = None,
  ) -> torch.Tensor:
    for name, val in (
      ("yaw_err_scale", yaw_err_scale),
      ("heading_scale", heading_scale),
    ):
      if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and positive.")
    for name, val in (("yaw_err_deadzone", yaw_err_deadzone), ("heading_deadzone", heading_deadzone)):
      if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be finite and non-negative.")
    if zero_yaw_rate_deadzone is not None and (not math.isfinite(zero_yaw_rate_deadzone) or zero_yaw_rate_deadzone < 0.0):
      raise ValueError("zero_yaw_rate_deadzone must be finite and non-negative.")
    if not math.isfinite(yaw_cmd_rate_gain) or yaw_cmd_rate_gain < 0.0:
      raise ValueError("yaw_cmd_rate_gain must be finite and non-negative.")
    for name, val in (("min_yaw_gate", min_yaw_gate), ("min_heading_gate", min_heading_gate)):
      if not math.isfinite(val) or not 0.0 <= val <= 1.0:
        raise ValueError(f"{name} must lie in [0, 1].")
    base = track_planar_velocity_multiscale(
      env,
      fine_std=fine_std,
      coarse_std=coarse_std,
      fine_weight=fine_weight,
      command_name=command_name,
      mid_std=mid_std,
      mid_weight=mid_weight,
      linear_weight=linear_weight,
      linear_max_err=linear_max_err,
      asset_cfg=asset_cfg,
    )
    asset, command, _, cmd_speed, cmd_yaw_abs, delta_psi = self._update_heading_delta(
      env, command_name, command_threshold, yaw_cmd_threshold, asset_cfg,
    )
    eff_deadzone = _effective_yaw_err_deadzone(
      cmd_yaw_abs,
      yaw_err_deadzone=yaw_err_deadzone,
      zero_yaw_rate_deadzone=zero_yaw_rate_deadzone,
      yaw_cmd_threshold=yaw_cmd_threshold,
      yaw_cmd_rate_gain=yaw_cmd_rate_gain,
    )
    g_yaw = _yaw_rate_gate(
      command,
      asset.data.root_link_ang_vel_b,
      yaw_err_deadzone=eff_deadzone,
      yaw_err_scale=yaw_err_scale,
      min_yaw_gate=min_yaw_gate,
    )
    head_excess = (delta_psi.abs() - heading_deadzone).clamp_min(0.0) / heading_scale
    g_head_raw = min_heading_gate + (1.0 - min_heading_gate) * torch.exp(-head_excess.square())
    g_head = torch.where(cmd_yaw_abs < yaw_cmd_threshold, g_head_raw, torch.ones_like(g_head_raw))
    g_uturn = _uturn_suppression_gate(
      cmd_yaw_abs,
      delta_psi,
      yaw_cmd_threshold=yaw_cmd_threshold,
      uturn_start_rad=uturn_start_rad,
      uturn_full_rad=uturn_full_rad,
    )
    gate = torch.where(cmd_speed > command_threshold, g_yaw * g_head * g_uturn, torch.ones_like(g_yaw))
    return base * gate


class heading_locked_terrain_progress(_HeadingAnchorMixin):
  """Positive planar progress along anchor-preserved command direction, gated by yaw tracking."""

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    command_name: str,
    command_threshold: float = 0.10,
    yaw_cmd_threshold: float = 0.05,
    yaw_err_deadzone: float = 0.20,
    zero_yaw_rate_deadzone: float | None = None,
    yaw_cmd_rate_gain: float = 0.0,
    yaw_err_scale: float = 0.45,
    min_yaw_gate: float = 0.15,
    heading_deadzone: float = 0.45,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  ) -> torch.Tensor:
    if not math.isfinite(yaw_err_scale) or yaw_err_scale <= 0.0:
      raise ValueError("yaw_err_scale must be finite and positive.")
    if not math.isfinite(yaw_err_deadzone) or yaw_err_deadzone < 0.0:
      raise ValueError("yaw_err_deadzone must be finite and non-negative.")
    if zero_yaw_rate_deadzone is not None and (not math.isfinite(zero_yaw_rate_deadzone) or zero_yaw_rate_deadzone < 0.0):
      raise ValueError("zero_yaw_rate_deadzone must be finite and non-negative.")
    if not math.isfinite(yaw_cmd_rate_gain) or yaw_cmd_rate_gain < 0.0:
      raise ValueError("yaw_cmd_rate_gain must be finite and non-negative.")
    if not math.isfinite(heading_deadzone) or heading_deadzone < 0.0:
      raise ValueError("heading_deadzone must be finite and non-negative.")
    if not math.isfinite(min_yaw_gate) or not 0.0 <= min_yaw_gate <= 1.0:
      raise ValueError("min_yaw_gate must lie in [0, 1].")
    asset, command, _, cmd_speed, cmd_yaw_abs, delta_psi = self._update_heading_delta(
      env, command_name, command_threshold, yaw_cmd_threshold, asset_cfg,
    )
    cmd_eff = _heading_rotated_command_xy(
      command[:, :2],
      cmd_yaw_abs,
      delta_psi,
      yaw_cmd_threshold=yaw_cmd_threshold,
      heading_deadzone=heading_deadzone,
    )
    projected_speed = (asset.data.root_link_lin_vel_b[:, :2] * cmd_eff).sum(dim=1) / cmd_speed.clamp_min(1.0e-6)
    progress = torch.minimum(projected_speed.clamp_min(0.0), cmd_speed)
    eff_deadzone = _effective_yaw_err_deadzone(
      cmd_yaw_abs,
      yaw_err_deadzone=yaw_err_deadzone,
      zero_yaw_rate_deadzone=zero_yaw_rate_deadzone,
      yaw_cmd_threshold=yaw_cmd_threshold,
      yaw_cmd_rate_gain=yaw_cmd_rate_gain,
    )
    g_yaw = _yaw_rate_gate(
      command,
      asset.data.root_link_ang_vel_b,
      yaw_err_deadzone=eff_deadzone,
      yaw_err_scale=yaw_err_scale,
      min_yaw_gate=min_yaw_gate,
    )
    active = cmd_speed > command_threshold
    return torch.where(active, progress * g_yaw, torch.zeros_like(progress))


class planar_stall_penalty(_HeadingAnchorMixin):
  """Squared velocity fulfillment shortfall penalty against high-speed stalling and 180-deg turnarounds."""

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    command_name: str,
    min_cmd_speed: float = 0.35,
    full_cmd_speed: float = 0.75,
    target_speed_cap: float = 0.45,
    target_speed_frac: float = 0.50,
    yaw_cmd_threshold: float = 0.05,
    heading_deadzone: float = 0.45,
    reverse_penalty_gain: float = 0.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  ) -> torch.Tensor:
    if not (
      math.isfinite(min_cmd_speed)
      and math.isfinite(full_cmd_speed)
      and 0.0 <= min_cmd_speed < full_cmd_speed
    ):
      raise ValueError("min_cmd_speed and full_cmd_speed must satisfy 0 <= min < full.")
    if not math.isfinite(target_speed_cap) or target_speed_cap <= 0.0:
      raise ValueError("target_speed_cap must be finite and positive.")
    if not math.isfinite(target_speed_frac) or not 0.0 < target_speed_frac <= 1.0:
      raise ValueError("target_speed_frac must lie in (0, 1].")
    if not math.isfinite(heading_deadzone) or heading_deadzone < 0.0:
      raise ValueError("heading_deadzone must be finite and non-negative.")
    if not math.isfinite(reverse_penalty_gain) or reverse_penalty_gain < 0.0:
      raise ValueError("reverse_penalty_gain must be finite and non-negative.")
    asset, command, _, cmd_speed, cmd_yaw_abs, delta_psi = self._update_heading_delta(
      env, command_name, min_cmd_speed, yaw_cmd_threshold, asset_cfg,
    )
    cmd_eff = _heading_rotated_command_xy(
      command[:, :2],
      cmd_yaw_abs,
      delta_psi,
      yaw_cmd_threshold=yaw_cmd_threshold,
      heading_deadzone=heading_deadzone,
    )
    along_speed = (asset.data.root_link_lin_vel_b[:, :2] * cmd_eff).sum(dim=1) / cmd_speed.clamp_min(1.0e-6)
    v_gate = torch.minimum(
      torch.full_like(cmd_speed, target_speed_cap),
      target_speed_frac * cmd_speed,
    ).clamp_min(1.0e-6)
    shortfall = (1.0 - (along_speed / v_gate).clamp(0.0, 1.0)).square()
    if reverse_penalty_gain > 0.0:
      reverse_escape = (-along_speed / v_gate).clamp(0.0, 1.0)
      shortfall = shortfall + reverse_penalty_gain * reverse_escape
    alpha = ((cmd_speed - min_cmd_speed) / (full_cmd_speed - min_cmd_speed)).clamp(0.0, 1.0)
    return alpha * shortfall


class heading_drift_penalty(_HeadingAnchorMixin):
  """C^1 bounded penalty on pure heading drift without kink distortion near along_speed=0."""

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    command_name: str,
    command_threshold: float = 0.10,
    yaw_cmd_threshold: float = 0.05,
    heading_deadzone: float = 0.40,
    heading_scale: float = 0.70,
    max_excess: float = 2.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  ) -> torch.Tensor:
    if not math.isfinite(heading_deadzone) or heading_deadzone < 0.0:
      raise ValueError("heading_deadzone must be finite and non-negative.")
    for name, val in (("heading_scale", heading_scale), ("max_excess", max_excess)):
      if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and positive.")
    _, _, _, cmd_speed, cmd_yaw_abs, delta_psi = self._update_heading_delta(
      env, command_name, command_threshold, yaw_cmd_threshold, asset_cfg,
    )
    excess = ((delta_psi.abs() - heading_deadzone).clamp_min(0.0) / heading_scale).clamp_max(max_excess)
    active = (cmd_speed > command_threshold) & (cmd_yaw_abs < yaw_cmd_threshold)
    return torch.where(active, excess.square(), torch.zeros_like(excess))


def vertical_velocity_l2(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Measure body-frame vertical motion as an independent regularizer."""
  asset: Entity = env.scene[asset_cfg.name]
  return asset.data.root_link_lin_vel_b[:, 2] ** 2


def roll_pitch_velocity_l2(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Measure body-frame roll/pitch motion without penalizing commanded yaw."""
  asset: Entity = env.scene[asset_cfg.name]
  return torch.sum(asset.data.root_link_ang_vel_b[:, :2] ** 2, dim=1)


class him_joint_acceleration_l2:
  """Squared joint acceleration estimated over one policy-control interval."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    self.asset_cfg = cfg.params.get("asset_cfg", _DEFAULT_ASSET_CFG)
    self.asset: Entity = env.scene[self.asset_cfg.name]
    self.previous_velocity = self.asset.data.joint_vel[:, self.asset_cfg.joint_ids].clone()

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  ) -> torch.Tensor:
    if asset_cfg.name != self.asset_cfg.name:
      raise ValueError("Joint acceleration term asset changed after initialization")
    velocity = self.asset.data.joint_vel[:, asset_cfg.joint_ids]
    acceleration = (velocity - self.previous_velocity) / env.step_dt
    self.previous_velocity.copy_(velocity)
    return acceleration.square().sum(dim=1)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    velocity = self.asset.data.joint_vel[:, self.asset_cfg.joint_ids]
    self.previous_velocity[env_ids] = velocity[env_ids]


def joint_power_l1(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Sum absolute mechanical joint power using actuator forces in joint space."""
  asset: Entity = env.scene[asset_cfg.name]
  torque = asset.data.qfrc_actuator[:, asset_cfg.joint_ids]
  velocity = asset.data.joint_vel[:, asset_cfg.joint_ids]
  return (torque.abs() * velocity.abs()).sum(dim=1)


def base_height_above_terrain_l2(
  env: ManagerBasedRlEnv,
  target_height: float,
  sensor_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """HIM body-height error against the mean ground height beneath the base.

  The sensor is a downward yaw-aligned ray grid covering the base footprint.
  Heights are vertical distances to actual terrain hits, not world-Z targets.
  """
  asset: Entity = env.scene[asset_cfg.name]
  ground_z = env.scene[sensor_name].data.hit_pos_w[..., 2].mean(dim=1)
  height = asset.data.root_link_pos_w[:, 2] - ground_z
  return (height - target_height).square()


def _fit_ray_plane(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  *,
  max_slope: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
  """Fit a clamped least-squares plane ``z - z0 = sx * dx + sy * dy`` to ray hits."""
  if not math.isfinite(max_slope) or max_slope <= 0.0:
    raise ValueError("max_slope must be finite and positive.")
  hits = env.scene[sensor_name].data.hit_pos_w
  center_w = hits.mean(dim=1)
  rel = hits - center_w[:, None, :]
  dx, dy, dz = rel[..., 0], rel[..., 1], rel[..., 2]
  s_xx = (dx * dx).sum(dim=1)
  s_yy = (dy * dy).sum(dim=1)
  s_xy = (dx * dy).sum(dim=1)
  s_xz = (dx * dz).sum(dim=1)
  s_yz = (dy * dz).sum(dim=1)
  det = (s_xx * s_yy - s_xy * s_xy).clamp_min(1.0e-6)
  slope_x = ((s_yy * s_xz - s_xy * s_yz) / det).clamp(-max_slope, max_slope)
  slope_y = ((s_xx * s_yz - s_xy * s_xz) / det).clamp(-max_slope, max_slope)
  return center_w, dx, dy, dz, slope_x, slope_y


def _local_terrain_plane(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  max_slope: float = 0.85,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Fit a clamped least-squares plane to downward ray hits under the base.

  Returns ``(center_w, normal_w)`` each of shape ``[B, 3]``, where ``normal_w``
  is the unit upward surface normal. On horizontal ground ``normal_w = (0, 0, 1)``.
  """
  center_w, _, _, _, slope_x, slope_y = _fit_ray_plane(env, sensor_name, max_slope=max_slope)
  raw_normal = torch.stack((-slope_x, -slope_y, torch.ones_like(slope_x)), dim=-1)
  normal_w = raw_normal / torch.linalg.vector_norm(raw_normal, dim=-1, keepdim=True).clamp_min(1.0e-6)
  return center_w, normal_w


def _selected_body_quat(asset: Entity, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  if not isinstance(asset_cfg.body_ids, slice) and asset_cfg.body_ids:
    return asset.data.body_link_quat_w[:, asset_cfg.body_ids, :].squeeze(1)
  return asset.data.root_link_quat_w


def base_normal_height_above_terrain_l2(
  env: ManagerBasedRlEnv,
  target_height: float,
  sensor_name: str,
  max_slope: float = 0.85,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Squared error of perpendicular base-to-terrain-plane distance.

  Cancels the ``1 / cos(theta)`` secant distortion of vertical raycasts on steep
  slopes while reducing identically to ``base_height_above_terrain_l2`` on flat ground.
  """
  asset: Entity = env.scene[asset_cfg.name]
  center_w, normal_w = _local_terrain_plane(env, sensor_name, max_slope=max_slope)
  normal_height = ((asset.data.root_link_pos_w - center_w) * normal_w).sum(dim=-1)
  return (normal_height - target_height).square()


def terrain_orientation_l2(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  max_slope: float = 0.85,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Squared XY projection of the negative local terrain normal in the body frame.

  Reduces identically to ``body_orientation_l2`` on flat ground, while allowing
  the trunk to pitch and roll parallel to steep slopes and staircases without penalty.
  """
  asset: Entity = env.scene[asset_cfg.name]
  _, normal_w = _local_terrain_plane(env, sensor_name, max_slope=max_slope)
  body_quat_w = _selected_body_quat(asset, asset_cfg)
  down_b = quat_apply_inverse(body_quat_w, -normal_w)
  return torch.sum(torch.square(down_b[:, :2]), dim=1)


def _step_protected_terrain_frame(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  *,
  max_pitch_slope: float = 0.75,
  max_roll_slope: float = 0.22,
  roughness_roll_scale: float = 0.035,
  step_deadzone: float = 0.015,
  step_boost_gain: float = 1.0,
  step_max_boost: float = 0.075,
  step_quantile: float = 0.85,
  use_true_plane_protrusion: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Fit a yaw-anisotropic terrain frame with step-edge height boost.

  Allows full pitch alignment along the sagittal axis on steep slopes/stairs,
  damps and tightens lateral roll alignment when stepping sideways across sharp
  risers or rough terrain, and raises the effective base clearance target when
  upper-quantile ray projections above the fitted plane detect a step riser.
  """
  for name, val in (
    ("max_pitch_slope", max_pitch_slope),
    ("max_roll_slope", max_roll_slope),
    ("roughness_roll_scale", roughness_roll_scale),
    ("step_boost_gain", step_boost_gain),
  ):
    if not math.isfinite(val) or val <= 0.0:
      raise ValueError(f"{name} must be finite and positive.")
  for name, val in (("step_deadzone", step_deadzone), ("step_max_boost", step_max_boost)):
    if not math.isfinite(val) or val < 0.0:
      raise ValueError(f"{name} must be finite and nonnegative.")
  if not math.isfinite(step_quantile) or not 0.5 <= step_quantile < 1.0:
    raise ValueError("step_quantile must lie in [0.5, 1.0).")

  center_w, dx, dy, dz, raw_sx, raw_sy = _fit_ray_plane(env, sensor_name, max_slope=1.2)
  res = dz - (raw_sx[:, None] * dx + raw_sy[:, None] * dy)
  res_rms = torch.sqrt((res * res).mean(dim=1))

  asset: Entity = env.scene[asset_cfg.name]
  w, x, y, z = asset.data.root_link_quat_w.unbind(-1)
  fx = 1.0 - 2.0 * (y * y + z * z)
  fy = 2.0 * (x * y + w * z)
  fnorm = torch.hypot(fx, fy).clamp_min(1.0e-6)
  cos_psi = fx / fnorm
  sin_psi = fy / fnorm

  s_fwd = (raw_sx * cos_psi + raw_sy * sin_psi).clamp(-max_pitch_slope, max_pitch_slope)
  roll_damp = 1.0 / (1.0 + (res_rms / roughness_roll_scale).square())
  s_lat = ((-raw_sx * sin_psi + raw_sy * cos_psi) * roll_damp).clamp(-max_roll_slope, max_roll_slope)

  sx_eff = s_fwd * cos_psi - s_lat * sin_psi
  sy_eff = s_fwd * sin_psi + s_lat * cos_psi
  raw_normal = torch.stack((-sx_eff, -sy_eff, torch.ones_like(sx_eff)), dim=-1)
  normal_w = raw_normal / torch.linalg.vector_norm(raw_normal, dim=-1, keepdim=True).clamp_min(1.0e-6)

  if use_true_plane_protrusion:
    cos_true = torch.rsqrt(1.0 + raw_sx * raw_sx + raw_sy * raw_sy)
    normal_protrusion = res * cos_true[:, None]
  else:
    rel = torch.stack((dx, dy, dz), dim=-1)
    normal_protrusion = (rel * normal_w[:, None, :]).sum(dim=-1)
  q_val = torch.quantile(normal_protrusion, step_quantile, dim=1)
  step_boost = (step_boost_gain * (q_val - step_deadzone)).clamp(min=0.0, max=step_max_boost)
  return center_w, normal_w, step_boost


def base_step_protected_height_l2(
  env: ManagerBasedRlEnv,
  target_height: float,
  sensor_name: str,
  max_pitch_slope: float = 0.75,
  max_roll_slope: float = 0.22,
  roughness_roll_scale: float = 0.035,
  step_deadzone: float = 0.015,
  step_boost_gain: float = 1.0,
  step_max_boost: float = 0.075,
  step_quantile: float = 0.85,
  use_true_plane_protrusion: bool = False,
  step_upper_scale: float = 1.0,
  step_lower_scale: float = 1.0,
  step_scale_ref: float = 0.020,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Perpendicular base-to-terrain height relative to step-boosted clearance target.

  Reduces identically to ``base_normal_height_above_terrain_l2`` on flat ground
  and smooth slopes, while raising hip clearance over discrete step risers.
  """
  if not math.isfinite(step_upper_scale) or step_upper_scale < 0.0:
    raise ValueError("step_upper_scale must be finite and non-negative.")
  if not math.isfinite(step_lower_scale) or step_lower_scale < 0.0:
    raise ValueError("step_lower_scale must be finite and non-negative.")
  if not math.isfinite(step_scale_ref) or step_scale_ref <= 0.0:
    raise ValueError("step_scale_ref must be finite and positive.")
  asset: Entity = env.scene[asset_cfg.name]
  center_w, normal_w, step_boost = _step_protected_terrain_frame(
    env,
    sensor_name,
    asset_cfg,
    max_pitch_slope=max_pitch_slope,
    max_roll_slope=max_roll_slope,
    roughness_roll_scale=roughness_roll_scale,
    step_deadzone=step_deadzone,
    step_boost_gain=step_boost_gain,
    step_max_boost=step_max_boost,
    step_quantile=step_quantile,
    use_true_plane_protrusion=use_true_plane_protrusion,
  )
  normal_height = ((asset.data.root_link_pos_w - center_w) * normal_w).sum(dim=-1)
  dh = normal_height - (target_height + step_boost)
  sq = dh.square()
  if step_upper_scale == 1.0 and step_lower_scale == 1.0:
    return sq
  step_alpha = (step_boost / step_scale_ref).clamp(0.0, 1.0)
  upper_weight = 1.0 + step_alpha * (step_upper_scale - 1.0)
  lower_weight = 1.0 + step_alpha * (step_lower_scale - 1.0)
  return sq * torch.where(dh >= 0.0, upper_weight, lower_weight)


def anisotropic_terrain_orientation_l2(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  max_pitch_slope: float = 0.75,
  max_roll_slope: float = 0.22,
  roughness_roll_scale: float = 0.035,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Yaw-anisotropic trunk alignment against the step-protected terrain normal."""
  asset: Entity = env.scene[asset_cfg.name]
  _, normal_w, _ = _step_protected_terrain_frame(
    env,
    sensor_name,
    asset_cfg,
    max_pitch_slope=max_pitch_slope,
    max_roll_slope=max_roll_slope,
    roughness_roll_scale=roughness_roll_scale,
  )
  body_quat_w = _selected_body_quat(asset, asset_cfg)
  down_b = quat_apply_inverse(body_quat_w, -normal_w)
  return torch.sum(torch.square(down_b[:, :2]), dim=1)


def step_protected_vertical_velocity_l2(
  env: ManagerBasedRlEnv,
  sensor_name: str = "him_base_height_scan",
  max_pitch_slope: float = 0.80,
  max_roll_slope: float = 0.58,
  roughness_roll_scale: float = 0.095,
  step_deadzone: float = 0.016,
  step_boost_gain: float = 1.35,
  step_max_boost: float = 0.105,
  step_quantile: float = 0.90,
  use_true_plane_protrusion: bool = True,
  step_upward_scale: float = 0.15,
  step_scale_ref: float = 0.020,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Body-frame vertical velocity squared, relaxing upward climb heave over detected step risers."""
  if not math.isfinite(step_upward_scale) or not 0.0 <= step_upward_scale <= 1.0:
    raise ValueError("step_upward_scale must lie in [0, 1].")
  if not math.isfinite(step_scale_ref) or step_scale_ref <= 0.0:
    raise ValueError("step_scale_ref must be finite and positive.")
  asset: Entity = env.scene[asset_cfg.name]
  _, _, step_boost = _step_protected_terrain_frame(
    env,
    sensor_name,
    asset_cfg,
    max_pitch_slope=max_pitch_slope,
    max_roll_slope=max_roll_slope,
    roughness_roll_scale=roughness_roll_scale,
    step_deadzone=step_deadzone,
    step_boost_gain=step_boost_gain,
    step_max_boost=step_max_boost,
    step_quantile=step_quantile,
    use_true_plane_protrusion=use_true_plane_protrusion,
  )
  vz = asset.data.root_link_lin_vel_b[:, 2]
  step_alpha = (step_boost / step_scale_ref).clamp(0.0, 1.0)
  upward_weight = 1.0 - step_alpha * (1.0 - step_upward_scale)
  scale = torch.where(vz > 0.0, upward_weight, torch.ones_like(vz))
  return scale * vz.square()


def feet_clearance_body_frame(
  env: ManagerBasedRlEnv,
  target_height: float,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """Original HIM foot-height error squared, weighted by relative XY speed.

  Match the authors' translated and rotated foot coordinates and velocities:
  subtract the base position/linear velocity and rotate into the base frame.
  The velocity convention does not subtract an angular-velocity cross term.
  """
  asset: Entity = env.scene[asset_cfg.name]
  foot_position = asset.data.site_pos_w[:, asset_cfg.site_ids] - asset.data.root_link_pos_w[:, None]
  foot_velocity = asset.data.site_lin_vel_w[:, asset_cfg.site_ids] - asset.data.root_link_lin_vel_w[:, None]
  orientation = asset.data.root_link_quat_w[:, None].expand(-1, foot_position.shape[1], -1)
  position_b = quat_apply_inverse(orientation, foot_position)
  velocity_b = quat_apply_inverse(orientation, foot_velocity)
  height_error = (position_b[..., 2] - target_height).square()
  horizontal_speed = torch.linalg.vector_norm(velocity_b[..., :2], dim=-1)
  return (height_error * horizontal_speed).sum(dim=1)


def terrain_progress(
  env: ManagerBasedRlEnv,
  command_name: str,
  command_threshold: float = 0.1,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward positive planar progress along the commanded direction.

  Commands and root-link linear velocity are both expressed in the body
  frame. The reward is the positive projection of the actual velocity onto
  the planar command direction, capped by the commanded speed. Since the
  reward manager scales reward rates by ``dt``, the episode sum represents
  command-aligned displacement rather than endpoint distance.
  """
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."

  command_xy = command[:, :2]
  command_speed = torch.norm(command_xy, dim=1)
  actual_velocity_xy = asset.data.root_link_lin_vel_b[:, :2]
  projected_speed = torch.sum(actual_velocity_xy * command_xy, dim=1) / command_speed.clamp_min(
    1e-6
  )

  progress = torch.clamp(projected_speed, min=0.0)
  progress = torch.minimum(progress, command_speed)
  active = command_speed > command_threshold
  return torch.where(active, progress, torch.zeros_like(progress))


def body_orientation_l2(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward flat base orientation (robot being upright).

  If asset_cfg has body_ids specified, computes the projected gravity
  for that specific body. Otherwise, uses the root link projected gravity.
  """
  asset: Entity = env.scene[asset_cfg.name]

  # If body_ids are specified, compute projected gravity for that body.
  if asset_cfg.body_ids:
    body_quat_w = asset.data.body_link_quat_w[:, asset_cfg.body_ids, :]  # [B, N, 4]
    body_quat_w = body_quat_w.squeeze(1)  # [B, 4]
    gravity_w = asset.data.gravity_vec_w  # [3]
    projected_gravity_b = quat_apply_inverse(body_quat_w, gravity_w)  # [B, 3]
    xy_squared = torch.sum(torch.square(projected_gravity_b[:, :2]), dim=1)
  else:
    # Use root link projected gravity.
    xy_squared = torch.sum(torch.square(asset.data.projected_gravity_b[:, :2]), dim=1)
  return xy_squared


def self_collision_cost(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  force_threshold: float = 10.0,
) -> torch.Tensor:
  """Penalize self-collisions.

  When the sensor provides force history (from ``history_length > 0``),
  counts substeps where any contact force exceeds *force_threshold*.
  Falls back to the instantaneous ``found`` count otherwise.
  """
  sensor: ContactSensor = env.scene[sensor_name]
  data = sensor.data
  if data.force_history is not None:
    # force_history: [B, N, H, 3]
    force_mag = torch.norm(data.force_history, dim=-1)  # [B, N, H]
    hit = (force_mag > force_threshold).any(dim=1)  # [B, H]
    return hit.sum(dim=-1).float()  # [B]
  assert data.found is not None
  return data.found.squeeze(-1)


def nonfoot_terrain_touch_cost(
  env: ManagerBasedRlEnv,
  sensor_name: str = "nonfoot_ground_touch",
  force_threshold: float = 1.0,
  force_scale: float = 15.0,
) -> torch.Tensor:
  """Bounded non-foot (calf/hip/thigh/base) terrain scrape cost across physics substeps."""
  if not math.isfinite(force_threshold) or force_threshold < 0.0:
    raise ValueError("force_threshold must be finite and non-negative.")
  if not math.isfinite(force_scale) or force_scale <= 0.0:
    raise ValueError("force_scale must be finite and positive.")
  sensor: ContactSensor = env.scene[sensor_name]
  data = sensor.data
  if data.force_history is not None:
    force_mag = torch.linalg.vector_norm(data.force_history, dim=-1)
    excess = (force_mag - force_threshold).clamp_min(0.0)
    return torch.tanh(excess / force_scale).mean(dim=-1).sum(dim=-1)
  if data.force is not None:
    force_mag = torch.linalg.vector_norm(data.force, dim=-1)
    excess = (force_mag - force_threshold).clamp_min(0.0)
    return torch.tanh(excess / force_scale).sum(dim=-1)
  assert data.found is not None
  return (data.found > 0).float().sum(dim=-1)


def body_angular_velocity_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize excessive body angular velocities."""
  asset: Entity = env.scene[asset_cfg.name]
  ang_vel = asset.data.body_link_ang_vel_w[:, asset_cfg.body_ids, :]
  ang_vel = ang_vel.squeeze(1)
  ang_vel_xy = ang_vel[:, :2]  # Don't penalize z-angular velocity.
  return torch.sum(torch.square(ang_vel_xy), dim=1)


def angular_momentum_penalty(
  env: ManagerBasedRlEnv,
  sensor_name: str,
) -> torch.Tensor:
  """Penalize whole-body angular momentum to encourage natural arm swing."""
  angmom_sensor: BuiltinSensor = env.scene[sensor_name]
  angmom = angmom_sensor.data
  angmom_magnitude_sq = torch.sum(torch.square(angmom), dim=-1)
  angmom_magnitude = torch.sqrt(angmom_magnitude_sq)
  env.extras["log"]["Metrics/angular_momentum_mean"] = torch.mean(angmom_magnitude)
  return angmom_magnitude_sq



def excess_feet_air_time(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  max_air_time: float = 1.0,
  max_violation: float | None = None,
) -> torch.Tensor:
  """Squared violation of a declared maximum continuous foot swing duration.

  Every foot uses the same constraint. Ordinary alternating swings and standing
  both incur zero cost; no joint reference, desired phase, action modification or
  additional actor input is introduced. Sensor contact/reset owns the clock.
  Optional ``max_violation`` bounds extreme stuck-leg return variance without
  altering ordinary gait violations when left ``None``.
  """
  if not math.isfinite(max_air_time) or max_air_time <= 0:
    raise ValueError("Maximum air time must be finite and positive")
  if max_violation is not None and (not math.isfinite(max_violation) or max_violation <= 0):
    raise ValueError("Maximum violation must be finite and positive")
  sensor: ContactSensor = env.scene[sensor_name]
  air_time = sensor.data.current_air_time
  if air_time is None:
    raise ValueError("Swing duration requires a sensor with track_air_time=True")
  violation = torch.relu(air_time / max_air_time - 1.0)
  if max_violation is not None:
    violation = torch.clamp(violation, max=max_violation)
  return violation.square().sum(dim=1)


def feet_air_time(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  threshold: float = 0.4,
  command_name: str | None = None,
  command_threshold: float = 0.1,
) -> torch.Tensor:
  """Reward feet air time."""
  sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = sensor.data
  air_time = sensor_data.current_air_time
  contact_time = sensor_data.current_contact_time
  in_contact = contact_time > 0.0
  in_mode_time = torch.where(in_contact, contact_time, air_time)
  single_stance = torch.mean(in_contact.float(), dim=1) == 0.5
  mode_time = torch.min(torch.where(single_stance.unsqueeze(-1), in_mode_time, 0.0), dim=1)[0]
  error = torch.abs(mode_time - threshold)
  reward = torch.clamp(threshold - error, min=0.0)
  if command_name is not None:
    command = env.command_manager.get_command(command_name)
    if command is not None:
      linear_norm = torch.norm(command[:, :2], dim=1)
      angular_norm = torch.abs(command[:, 2])
      total_command = linear_norm + angular_norm
      scale = (total_command > command_threshold).float()
      reward *= scale
  return reward


def feet_clearance(
  env: ManagerBasedRlEnv,
  target_height: float,
  command_name: str | None = None,
  command_threshold: float = 0.1,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize deviation from target clearance height, weighted by foot velocity."""
  asset: Entity = env.scene[asset_cfg.name]
  foot_z = asset.data.site_pos_w[:, asset_cfg.site_ids, 2]  # [B, N]
  foot_vel_xy = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2]  # [B, N, 2]
  vel_norm = torch.norm(foot_vel_xy, dim=-1)  # [B, N]
  delta = torch.abs(foot_z - target_height)  # [B, N]
  cost = torch.sum(delta * vel_norm, dim=1)  # [B]
  if command_name is not None:
    command = env.command_manager.get_command(command_name)
    if command is not None:
      linear_norm = torch.norm(command[:, :2], dim=1)
      angular_norm = torch.abs(command[:, 2])
      total_command = linear_norm + angular_norm
      active = (total_command > command_threshold).float()
      cost = cost * active
  return cost


def _feet_terrain_clearance_cost(
  env: ManagerBasedRlEnv,
  target_height: float | torch.Tensor,
  height_sensor_name: str,
  command_name: str | None,
  command_threshold: float,
  asset_cfg: SceneEntityCfg,
  *,
  lower_bound_only: bool,
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  height_sensor = env.scene[height_sensor_name]
  if not isinstance(height_sensor, TerrainHeightSensor):
    name = "feet_min_terrain_clearance" if lower_bound_only else "feet_terrain_clearance"
    raise TypeError(f"{name} requires a TerrainHeightSensor, got {type(height_sensor).__name__}")

  foot_clearance = height_sensor.data.heights  # [B, N]
  foot_vel_xy = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2]  # [B, N, 2]
  vel_norm = torch.norm(foot_vel_xy, dim=-1)  # [B, N]
  effective_target = target_height[:, None] if isinstance(target_height, torch.Tensor) else target_height
  deviation = torch.relu(effective_target - foot_clearance) if lower_bound_only else torch.abs(foot_clearance - effective_target)
  cost = torch.sum(deviation * vel_norm, dim=1)  # [B]

  if command_name is not None:
    command = env.command_manager.get_command(command_name)
    if command is not None:
      linear_norm = torch.norm(command[:, :2], dim=1)
      angular_norm = torch.abs(command[:, 2])
      active = (linear_norm + angular_norm > command_threshold).float()
      cost = cost * active
  return cost


def feet_terrain_clearance(
  env: ManagerBasedRlEnv,
  target_height: float,
  height_sensor_name: str,
  command_name: str | None = None,
  command_threshold: float = 0.1,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize deviation from foot-to-terrain clearance while the feet move.

  Unlike :func:`feet_clearance`, this term uses a terrain-height sensor, so
  ``target_height`` is measured relative to the local terrain under each foot
  instead of the world frame.
  """
  return _feet_terrain_clearance_cost(
    env, target_height, height_sensor_name, command_name, command_threshold, asset_cfg, lower_bound_only=False,
  )


def feet_min_terrain_clearance(
  env: ManagerBasedRlEnv,
  target_height: float,
  height_sensor_name: str,
  command_name: str | None = None,
  command_threshold: float = 0.1,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize only foot-to-terrain clearance shortfalls below ``target_height`` while moving.

  Unlike :func:`feet_terrain_clearance`, lifting feet higher than ``target_height``
  (e.g., stepping up stairs) incurs zero penalty.
  """
  return _feet_terrain_clearance_cost(
    env, target_height, height_sensor_name, command_name, command_threshold, asset_cfg, lower_bound_only=True,
  )


def feet_step_adaptive_min_clearance(
  env: ManagerBasedRlEnv,
  target_height: float,
  height_sensor_name: str,
  step_sensor_name: str = "him_base_height_scan",
  step_clearance_gain: float = 0.80,
  max_pitch_slope: float = 0.80,
  max_roll_slope: float = 0.58,
  roughness_roll_scale: float = 0.065,
  step_deadzone: float = 0.016,
  step_boost_gain: float = 1.0,
  step_max_boost: float = 0.105,
  step_quantile: float = 0.90,
  use_true_plane_protrusion: bool = True,
  command_name: str | None = None,
  command_threshold: float = 0.1,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize foot clearance shortfalls below step-riser-boosted local terrain height."""
  if not math.isfinite(step_clearance_gain) or step_clearance_gain < 0.0:
    raise ValueError("step_clearance_gain must be finite and non-negative.")
  _, _, step_boost = _step_protected_terrain_frame(
    env,
    step_sensor_name,
    _DEFAULT_ASSET_CFG,
    max_pitch_slope=max_pitch_slope,
    max_roll_slope=max_roll_slope,
    roughness_roll_scale=roughness_roll_scale,
    step_deadzone=step_deadzone,
    step_boost_gain=step_boost_gain,
    step_max_boost=step_max_boost,
    step_quantile=step_quantile,
    use_true_plane_protrusion=use_true_plane_protrusion,
  )
  eff_target = target_height + step_clearance_gain * step_boost
  return _feet_terrain_clearance_cost(
    env, eff_target, height_sensor_name, command_name, command_threshold, asset_cfg, lower_bound_only=True,
  )


def feet_gait(
        env: ManagerBasedRlEnv,
        period: float,
        offset: list[float],
        threshold: float,
        command_threshold: float,
        command_name: str,
        sensor_name: str,
) -> torch.Tensor:
    sensor: ContactSensor = env.scene[sensor_name]
    is_contact = sensor.data.current_contact_time > 0
    global_phase = ((env.episode_length_buf * env.step_dt) / period).unsqueeze(1)
    offsets = torch.as_tensor(offset, device=env.device, dtype=global_phase.dtype).view(1, -1)
    leg_phase = (global_phase + offsets) % 1.0
    is_stance = (leg_phase < threshold)
    reward = (is_stance == is_contact).float().mean(dim=1)
    if command_name is not None:
        command = env.command_manager.get_command(command_name)
        if command is not None:
            linear_norm = torch.norm(command[:, :2], dim=1)
            angular_norm = torch.abs(command[:, 2])
            total_command = linear_norm + angular_norm
            scale = (total_command > command_threshold).float()
            reward *= scale
    return reward
class feet_swing_height:
  """Penalize deviation from target swing height, evaluated at landing."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    self.sensor_name = cfg.params["sensor_name"]
    self.site_names = cfg.params["asset_cfg"].site_names
    self.peak_heights = torch.zeros(
      (env.num_envs, len(self.site_names)), device=env.device, dtype=torch.float32
    )
    self.step_dt = env.step_dt

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str,
    target_height: float,
    command_name: str,
    command_threshold: float,
    asset_cfg: SceneEntityCfg,
  ) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene[sensor_name]
    command = env.command_manager.get_command(command_name)
    assert command is not None
    foot_heights = asset.data.site_pos_w[:, asset_cfg.site_ids, 2]
    in_air = contact_sensor.data.found == 0
    self.peak_heights = torch.where(
      in_air,
      torch.maximum(self.peak_heights, foot_heights),
      self.peak_heights,
    )
    first_contact = contact_sensor.compute_first_contact(dt=self.step_dt)
    linear_norm = torch.norm(command[:, :2], dim=1)
    angular_norm = torch.abs(command[:, 2])
    total_command = linear_norm + angular_norm
    active = (total_command > command_threshold).float()
    error = self.peak_heights / target_height - 1.0
    cost = torch.sum(torch.square(error) * first_contact.float(), dim=1) * active
    num_landings = torch.sum(first_contact.float())
    peak_heights_at_landing = self.peak_heights * first_contact.float()
    mean_peak_height = torch.sum(peak_heights_at_landing) / torch.clamp(
      num_landings, min=1
    )
    env.extras["log"]["Metrics/peak_height_mean"] = mean_peak_height
    self.peak_heights = torch.where(
      first_contact,
      torch.zeros_like(self.peak_heights),
      self.peak_heights,
    )
    return cost


def feet_slip(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str,
  command_threshold: float = 0.01,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize foot sliding (xy velocity while in contact)."""
  asset: Entity = env.scene[asset_cfg.name]
  contact_sensor: ContactSensor = env.scene[sensor_name]
  command = env.command_manager.get_command(command_name)
  assert command is not None
  linear_norm = torch.norm(command[:, :2], dim=1)
  angular_norm = torch.abs(command[:, 2])
  total_command = linear_norm + angular_norm
  active = (total_command > command_threshold).float()
  assert contact_sensor.data.found is not None
  in_contact = (contact_sensor.data.found > 0).float()  # [B, N]
  foot_vel_xy = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2]  # [B, N, 2]
  vel_xy_norm = torch.norm(foot_vel_xy, dim=-1)  # [B, N]
  vel_xy_norm_sq = torch.square(vel_xy_norm)  # [B, N]
  cost = torch.sum(vel_xy_norm_sq * in_contact, dim=1) * active
  num_in_contact = torch.sum(in_contact)
  mean_slip_vel = torch.sum(vel_xy_norm * in_contact) / torch.clamp(
    num_in_contact, min=1
  )
  env.extras["log"]["Metrics/slip_velocity_mean"] = mean_slip_vel
  return cost


def soft_landing(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str | None = None,
  command_threshold: float = 0.05,
) -> torch.Tensor:
  """Penalize high impact forces at landing to encourage soft footfalls."""
  contact_sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = contact_sensor.data
  assert sensor_data.force is not None
  forces = sensor_data.force  # [B, N, 3]
  force_magnitude = torch.norm(forces, dim=-1)  # [B, N]
  first_contact = contact_sensor.compute_first_contact(dt=env.step_dt)  # [B, N]
  landing_impact = force_magnitude * first_contact.float()  # [B, N]
  cost = torch.sum(landing_impact, dim=1)  # [B]
  num_landings = torch.sum(first_contact.float())
  mean_landing_force = torch.sum(landing_impact) / torch.clamp(num_landings, min=1)
  env.extras["log"]["Metrics/landing_force_mean"] = mean_landing_force
  if command_name is not None:
    command = env.command_manager.get_command(command_name)
    if command is not None:
      linear_norm = torch.norm(command[:, :2], dim=1)
      angular_norm = torch.abs(command[:, 2])
      total_command = linear_norm + angular_norm
      active = (total_command > command_threshold).float()
      cost = cost * active
  return cost


class variable_posture:
  """Penalize deviation from default pose with speed-dependent tolerance.

  Uses per-joint standard deviations to control how much each joint can deviate
  from default pose. Smaller std = stricter (less deviation allowed), larger
  std = more forgiving. The reward is: exp(-mean(error² / std²))

  Three speed regimes (based on linear + angular command velocity):
    - std_standing (speed < walking_threshold): Tight tolerance for holding pose.
    - std_walking (walking_threshold <= speed < running_threshold): Moderate.
    - std_running (speed >= running_threshold): Loose tolerance for large motion.

  Tune std values per joint based on how much motion that joint needs at each
  speed. Map joint name patterns to std values, e.g. {".*knee.*": 0.35}.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    asset: Entity = env.scene[cfg.params["asset_cfg"].name]
    default_joint_pos = asset.data.default_joint_pos
    assert default_joint_pos is not None
    self.default_joint_pos = default_joint_pos

    _, joint_names = asset.find_joints(cfg.params["asset_cfg"].joint_names)

    _, _, std_standing = resolve_matching_names_values(
      data=cfg.params["std_standing"],
      list_of_strings=joint_names,
    )
    self.std_standing = torch.tensor(
      std_standing, device=env.device, dtype=torch.float32
    )

    _, _, std_walking = resolve_matching_names_values(
      data=cfg.params["std_walking"],
      list_of_strings=joint_names,
    )
    self.std_walking = torch.tensor(std_walking, device=env.device, dtype=torch.float32)

    _, _, std_running = resolve_matching_names_values(
      data=cfg.params["std_running"],
      list_of_strings=joint_names,
    )
    self.std_running = torch.tensor(std_running, device=env.device, dtype=torch.float32)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    std_standing,
    std_walking,
    std_running,
    asset_cfg: SceneEntityCfg,
    command_name: str,
    walking_threshold: float = 0.5,
    running_threshold: float = 1.5,
  ) -> torch.Tensor:
    del std_standing, std_walking, std_running  # Unused.

    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    assert command is not None

    linear_speed = torch.norm(command[:, :2], dim=1)
    angular_speed = torch.abs(command[:, 2])
    total_speed = linear_speed + angular_speed

    standing_mask = (total_speed < walking_threshold).float()
    walking_mask = (
      (total_speed >= walking_threshold) & (total_speed < running_threshold)
    ).float()
    running_mask = (total_speed >= running_threshold).float()

    std = (
      self.std_standing * standing_mask.unsqueeze(1)
      + self.std_walking * walking_mask.unsqueeze(1)
      + self.std_running * running_mask.unsqueeze(1)
    )

    current_joint_pos = asset.data.joint_pos[:, asset_cfg.joint_ids]
    desired_joint_pos = self.default_joint_pos[:, asset_cfg.joint_ids]
    error_squared = torch.square(current_joint_pos - desired_joint_pos)

    return torch.exp(-torch.mean(error_squared / (std**2), dim=1))


class standing_posture(variable_posture):
  """Reward the default joint posture only when commanded to stand still."""

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    std_standing,
    std_walking,
    std_running,
    asset_cfg: SceneEntityCfg,
    command_name: str,
    walking_threshold: float = 0.1,
    running_threshold: float = 1.5,
  ) -> torch.Tensor:
    posture = super().__call__(
      env, std_standing, std_walking, std_running, asset_cfg,
      command_name, walking_threshold, running_threshold,
    )
    command = env.command_manager.get_command(command_name)
    assert command is not None
    at_rest = torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2]) < walking_threshold
    return posture * at_rest.float()


class commanded_standing_posture(variable_posture):
  """Reward the default pose only for an explicit all-zero standing command."""

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    std_standing,
    std_walking,
    std_running,
    asset_cfg: SceneEntityCfg,
    command_name: str,
    walking_threshold: float = 0.1,
    running_threshold: float = 1.5,
  ) -> torch.Tensor:
    posture = super().__call__(
      env, std_standing, std_walking, std_running, asset_cfg,
      command_name, walking_threshold, running_threshold,
    )
    command = env.command_manager.get_command(command_name)
    assert command is not None
    return posture * is_standing_command(command).float()


def stand_still_on_zero_command(
  env: ManagerBasedRlEnv,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize joint displacement at rest, never during commanded motion."""
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None
  error = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
  return torch.sum(error.square(), dim=1) * is_standing_command(command).float()


def stand_still_damped_contact_on_zero_command(
  env: ManagerBasedRlEnv,
  command_name: str,
  contact_sensor_name: str = "feet_ground_contact",
  vel_weight: float = 0.08,
  air_weight: float = 0.80,
  min_episode_time: float = 0.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize joint offset, joint velocity oscillation, and foot unweighting strictly on all-zero commands."""
  if not math.isfinite(vel_weight) or vel_weight < 0.0:
    raise ValueError("vel_weight must be finite and non-negative.")
  if not math.isfinite(air_weight) or air_weight < 0.0:
    raise ValueError("air_weight must be finite and non-negative.")
  if not math.isfinite(min_episode_time) or min_episode_time < 0.0:
    raise ValueError("min_episode_time must be finite and non-negative.")
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None
  pos_err = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
  vel = asset.data.joint_vel[:, asset_cfg.joint_ids]
  pos_cost = torch.sum(pos_err.square(), dim=1)
  damped_contact = vel_weight * torch.sum(vel.square(), dim=1)
  if air_weight > 0.0:
    sensor: ContactSensor = env.scene[contact_sensor_name]
    if sensor.data.current_contact_time is not None:
      in_contact = (sensor.data.current_contact_time > 0.0).float()
    else:
      assert sensor.data.found is not None
      in_contact = (sensor.data.found > 0).float()
    damped_contact = damped_contact + air_weight * torch.sum(1.0 - in_contact, dim=1)
  if min_episode_time > 0.0:
    settled = (env.episode_length_buf.float() * env.step_dt >= min_episode_time).float()
    cost = pos_cost + settled * damped_contact
  else:
    cost = pos_cost + damped_contact
  return cost * is_standing_command(command).float()


def stand_still(
        env: ManagerBasedRlEnv,
        command_name: str,
        command_threshold: float = 0.1,
        asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    diff_angle = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    reward = torch.sum(torch.square(diff_angle), dim=1)
    if command_name is not None:
        command = env.command_manager.get_command(command_name)
        if command is not None:
            linear_norm = torch.norm(command[:, :2], dim=1)
            angular_norm = torch.abs(command[:, 2])
            total_command = linear_norm + angular_norm
            scale = (total_command <= command_threshold).float()
            reward *= scale
    return reward


def _diagonal_foot_pairs(sensor: ContactSensor) -> tuple[tuple[int, int], tuple[int, int]]:
    """Resolve diagonal quadruped foot index pairs ((FR, RL), (FL, RR)) from sensor names."""
    raw_names = getattr(sensor, "primary_names", None)
    if raw_names is not None and len(raw_names) == 4:
        index_by_leg: dict[str, int] = {}
        for idx, name in enumerate(raw_names):
            token = str(name).split("/")[-1].upper()
            for leg in ("FR", "FL", "RR", "RL"):
                if token == leg or token.startswith(f"{leg}_"):
                    index_by_leg[leg] = idx
                    break
        if len(index_by_leg) == 4:
            return (index_by_leg["FR"], index_by_leg["RL"]), (index_by_leg["FL"], index_by_leg["RR"])
    return (0, 3), (1, 2)


def grounded_support_penalty(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    command_name: str | None = "twist",
    command_threshold: float = 0.1,
    single_foot_weight: float = 0.35,
    non_diagonal_pair_weight: float = 0.15,
) -> torch.Tensor:
    """Penalize airborne flight, single-foot hops, and non-diagonal bounds without fixing phase."""
    if not math.isfinite(command_threshold) or command_threshold < 0.0:
        raise ValueError("command_threshold must be finite and non-negative.")
    if not math.isfinite(single_foot_weight) or single_foot_weight < 0.0:
        raise ValueError("single_foot_weight must be finite and non-negative.")
    if not math.isfinite(non_diagonal_pair_weight) or non_diagonal_pair_weight < 0.0:
        raise ValueError("non_diagonal_pair_weight must be finite and non-negative.")
    sensor: ContactSensor = env.scene[sensor_name]
    if sensor.data.found is not None:
        in_contact = sensor.data.found > 0
    elif sensor.data.current_contact_time is not None:
        in_contact = sensor.data.current_contact_time > 0.0
    else:
        raise ValueError(f"Contact sensor '{sensor_name}' lacks 'found' and 'current_contact_time'")
    if in_contact.ndim != 2 or in_contact.shape[1] != 4:
        raise ValueError(f"grounded_support_penalty requires [B, 4] foot contacts, got {tuple(in_contact.shape)}")

    n_contact = in_contact.sum(dim=1)
    cost = (n_contact == 0).float() + single_foot_weight * (n_contact == 1).float()
    if non_diagonal_pair_weight > 0.0:
        (a0, a1), (b0, b1) = _diagonal_foot_pairs(sensor)
        diag_pair = (in_contact[:, a0] & in_contact[:, a1]) | (in_contact[:, b0] & in_contact[:, b1])
        cost = cost + non_diagonal_pair_weight * ((n_contact == 2) & (~diag_pair)).float()

    if command_name is not None:
        command = env.command_manager.get_command(command_name)
        if command is not None:
            moving = (torch.linalg.vector_norm(command[:, :2], dim=1) + command[:, 2].abs() > command_threshold).float()
            cost = cost * moving
    return cost


def feet_gait_diagonal_trot(
    env: ManagerBasedRlEnv,
    period: float = 0.6,
    threshold: float = 0.54,
    sensor_name: str = "feet_ground_contact",
    command_name: str | None = "twist",
) -> torch.Tensor:
    """Reward symmetric diagonal-pair trotting locked to the phase clock on nonzero commands."""
    if not math.isfinite(period) or period <= 0.0:
        raise ValueError("period must be finite and positive.")
    if not math.isfinite(threshold) or not 0.0 < threshold < 1.0:
        raise ValueError("threshold must lie in (0, 1).")
    sensor: ContactSensor = env.scene[sensor_name]
    if sensor.data.found is not None:
        in_contact = sensor.data.found > 0
    elif sensor.data.current_contact_time is not None:
        in_contact = sensor.data.current_contact_time > 0.0
    else:
        raise ValueError(f"Contact sensor '{sensor_name}' lacks 'found' and 'current_contact_time'")
    if in_contact.ndim != 2 or in_contact.shape[1] != 4:
        raise ValueError(f"feet_gait_diagonal_trot requires [B, 4] foot contacts, got {tuple(in_contact.shape)}")
    (a0, a1), (b0, b1) = _diagonal_foot_pairs(sensor)
    offsets = torch.zeros((1, 4), device=in_contact.device, dtype=torch.float32)
    offsets[0, a0] = 0.0
    offsets[0, a1] = 0.0
    offsets[0, b0] = 0.5
    offsets[0, b1] = 0.5
    global_phase = ((env.episode_length_buf.to(device=in_contact.device, dtype=torch.float32) * env.step_dt) / period).unsqueeze(1)
    leg_phase = (global_phase + offsets) % 1.0
    is_stance = leg_phase < threshold
    reward = 2.0 * (is_stance == in_contact).float().mean(dim=1) - 1.0
    if command_name is not None:
        command = env.command_manager.get_command(command_name)
        if command is not None:
            reward = reward * (~is_standing_command(command)).float()
    return reward


class planar_vel_error_l2norm(_HeadingAnchorMixin):
    """Dense bounded L2 planar velocity error norm after heading-anchor rotation."""

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        command_name: str = "twist",
        command_threshold: float = 0.10,
        yaw_cmd_threshold: float = 0.05,
        heading_deadzone: float = 0.45,
        max_error: float = 2.5,
        asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    ) -> torch.Tensor:
        if not math.isfinite(heading_deadzone) or heading_deadzone < 0.0:
            raise ValueError("heading_deadzone must be finite and non-negative.")
        if not math.isfinite(max_error) or max_error <= 0.0:
            raise ValueError("max_error must be finite and positive.")
        asset, command, _, _, cmd_yaw_abs, delta_psi = self._update_heading_delta(
            env, command_name, command_threshold, yaw_cmd_threshold, asset_cfg,
        )
        cmd_eff = _heading_rotated_command_xy(
            command[:, :2],
            cmd_yaw_abs,
            delta_psi,
            yaw_cmd_threshold=yaw_cmd_threshold,
            heading_deadzone=heading_deadzone,
        )
        err = torch.linalg.vector_norm(
            asset.data.root_link_lin_vel_b[:, :2] - cmd_eff, dim=1,
        ).clamp_max(max_error)
        return err * (~is_standing_command(command)).float()


def knee_terrain_clearance_penalty(
    env: ManagerBasedRlEnv,
    min_clearance: float = 0.105,
    sensor_name: str = "knee_height_scan",
    command_name: str | None = "twist",
    front_min_clearance: float | None = None,
    rear_min_clearance: float | None = None,
    linear_weight: float = 0.0,
    front_linear_weight: float | None = None,
    rear_linear_weight: float | None = None,
) -> torch.Tensor:
    """Penalize squared (+ optional linear wedge) shortfall when calf/knee terrain clearance drops below threshold."""
    if not math.isfinite(min_clearance) or min_clearance <= 0.0:
        raise ValueError("min_clearance must be finite and positive.")
    if not math.isfinite(linear_weight) or linear_weight < 0.0:
        raise ValueError("linear_weight must be finite and non-negative.")
    heights = env.scene[sensor_name].data.heights
    if front_min_clearance is None and rear_min_clearance is None:
        shortfall = (min_clearance - heights).clamp_min(0.0)
    else:
        f_min = min_clearance if front_min_clearance is None else front_min_clearance
        r_min = min_clearance if rear_min_clearance is None else rear_min_clearance
        if not math.isfinite(f_min) or f_min <= 0.0 or not math.isfinite(r_min) or r_min <= 0.0:
            raise ValueError("front_min_clearance and rear_min_clearance must be finite and positive.")
        if heights.ndim != 2 or heights.shape[1] != 4:
            raise ValueError(f"Asymmetric knee clearance requires [B, 4] heights, got {tuple(heights.shape)}")
        thresholds = torch.tensor([f_min, f_min, r_min, r_min], device=heights.device, dtype=heights.dtype)
        shortfall = (thresholds - heights).clamp_min(0.0)
    if front_linear_weight is None and rear_linear_weight is None:
        cost = (shortfall.square() + linear_weight * shortfall).sum(dim=1)
    else:
        f_lin = linear_weight if front_linear_weight is None else front_linear_weight
        r_lin = linear_weight if rear_linear_weight is None else rear_linear_weight
        if not math.isfinite(f_lin) or f_lin < 0.0 or not math.isfinite(r_lin) or r_lin < 0.0:
            raise ValueError("front_linear_weight and rear_linear_weight must be finite and non-negative.")
        if heights.ndim != 2 or heights.shape[1] != 4:
            raise ValueError(f"Asymmetric knee clearance requires [B, 4] heights, got {tuple(heights.shape)}")
        lin_w = torch.tensor([f_lin, f_lin, r_lin, r_lin], device=heights.device, dtype=heights.dtype)
        cost = (shortfall.square() + lin_w * shortfall).sum(dim=1)
    if command_name is not None:
        command = env.command_manager.get_command(command_name)
        if command is not None:
            cost = cost * (~is_standing_command(command)).float()
    return cost


def planar_velocity_error_l2(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    max_error: float = 2.5,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Pure continuous L2 planar velocity error norm (zero deadzones or heading gates)."""
    if not math.isfinite(max_error) or max_error <= 0.0:
        raise ValueError("max_error must be finite and positive.")
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    assert command is not None, f"Command '{command_name}' not found."
    err = torch.linalg.vector_norm(
        asset.data.root_link_lin_vel_b[:, :2] - command[:, :2], dim=1
    ).clamp_max(max_error)
    return err * (~is_standing_command(command)).float()


def yaw_vel_error_l1norm(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    max_error: float = 2.5,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Dense bounded L1 yaw-rate tracking error penalty on nonzero commands."""
    if not math.isfinite(max_error) or max_error <= 0.0:
        raise ValueError("max_error must be finite and positive.")
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    assert command is not None, f"Command '{command_name}' not found."
    err = (asset.data.root_link_ang_vel_b[:, 2] - command[:, 2]).abs().clamp_max(max_error)
    return err * (~is_standing_command(command)).float()


def planar_velocity_error_norm(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Unclamped, unconditional L2 planar velocity error norm (active at all commands including stand)."""
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    assert command is not None, f"Command '{command_name}' not found."
    return torch.linalg.vector_norm(
        asset.data.root_link_lin_vel_b[:, :2] - command[:, :2], dim=1
    )


def yaw_velocity_error_abs(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Unclamped, unconditional L1 yaw-rate error (active at all commands including stand)."""
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    assert command is not None, f"Command '{command_name}' not found."
    return (asset.data.root_link_ang_vel_b[:, 2] - command[:, 2]).abs()


class feet_diagonal_trot_unclocked:
    """Reward natural diagonal-pair trotting at any step frequency while balancing diagonal EMA duty."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
        sensor_name = cfg.params.get("sensor_name", "feet_ground_contact")
        sensor: ContactSensor = env.scene[sensor_name]
        data_tensor = sensor.data.found if sensor.data.found is not None else sensor.data.current_contact_time
        if data_tensor is None or data_tensor.ndim != 2 or data_tensor.shape[1] != 4:
            shape = None if data_tensor is None else tuple(data_tensor.shape)
            raise ValueError(f"Contact sensor '{sensor_name}' requires [B, 4] data, got {shape}")
        num_envs = int(getattr(env, "num_envs", data_tensor.shape[0]))
        device = getattr(env, "device", data_tensor.device)
        self.contact_ema = torch.full((num_envs, 4), 0.5, dtype=torch.float32, device=device)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        self.contact_ema[env_ids] = 0.5

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        sensor_name: str = "feet_ground_contact",
        command_name: str | None = "twist",
        diag_reward: float = 1.0,
        non_diag_pair_penalty: float = -0.80,
        flight_penalty: float = -0.50,
        all4_penalty: float = -0.20,
        symmetry_penalty_scale: float = 20.0,
        symmetry_deadzone: float = 0.03,
        ema_alpha: float = 0.02,
        flight_speed_fade_start: float | None = None,
        flight_speed_fade_end: float | None = None,
        flight_speed_fade_min: float = 0.0,
    ) -> torch.Tensor:
        if not math.isfinite(diag_reward) or diag_reward < 0.0:
            raise ValueError("diag_reward must be finite and non-negative.")
        if not math.isfinite(non_diag_pair_penalty) or non_diag_pair_penalty > 0.0:
            raise ValueError("non_diag_pair_penalty must be finite and non-positive.")
        if not math.isfinite(flight_penalty) or flight_penalty > 0.0:
            raise ValueError("flight_penalty must be finite and non-positive.")
        if not math.isfinite(all4_penalty) or all4_penalty > 0.0:
            raise ValueError("all4_penalty must be finite and non-positive.")
        if not math.isfinite(symmetry_penalty_scale) or symmetry_penalty_scale < 0.0:
            raise ValueError("symmetry_penalty_scale must be finite and non-negative.")
        if not math.isfinite(symmetry_deadzone) or symmetry_deadzone < 0.0:
            raise ValueError("symmetry_deadzone must be finite and non-negative.")
        if not math.isfinite(ema_alpha) or not 0.0 < ema_alpha <= 1.0:
            raise ValueError("ema_alpha must lie in (0, 1].")
        if (flight_speed_fade_start is None) != (flight_speed_fade_end is None):
            raise ValueError("flight_speed_fade_start and flight_speed_fade_end must both be None or both be set.")
        if not math.isfinite(flight_speed_fade_min) or not 0.0 <= flight_speed_fade_min <= 1.0:
            raise ValueError("flight_speed_fade_min must lie in [0, 1].")
        if flight_speed_fade_start is not None:
            if (
                not math.isfinite(flight_speed_fade_start)
                or not math.isfinite(flight_speed_fade_end)
                or not 0.0 <= flight_speed_fade_start < flight_speed_fade_end
            ):
                raise ValueError("flight_speed_fade_start and flight_speed_fade_end must satisfy 0 <= start < end.")
        sensor: ContactSensor = env.scene[sensor_name]
        if sensor.data.found is not None:
            in_contact = sensor.data.found > 0
        elif sensor.data.current_contact_time is not None:
            in_contact = sensor.data.current_contact_time > 0.0
        else:
            raise ValueError(f"Contact sensor '{sensor_name}' lacks 'found' and 'current_contact_time'")
        if in_contact.ndim != 2 or in_contact.shape[1] != 4:
            raise ValueError(f"feet_diagonal_trot_unclocked requires [B, 4] foot contacts, got {tuple(in_contact.shape)}")

        command = None
        if command_name is not None:
            command = env.command_manager.get_command(command_name)
            moving = (
                ~is_standing_command(command)
                if command is not None
                else torch.ones(in_contact.shape[0], dtype=torch.bool, device=in_contact.device)
            )
        else:
            moving = torch.ones(in_contact.shape[0], dtype=torch.bool, device=in_contact.device)

        with torch.no_grad():
            updated = (1.0 - ema_alpha) * self.contact_ema + ema_alpha * in_contact.float()
            self.contact_ema.copy_(torch.where(moving.unsqueeze(1), updated, self.contact_ema))

        (a0, a1), (b0, b1) = _diagonal_foot_pairs(sensor)
        n_contact = in_contact.sum(dim=1)
        is_diag_pair = (in_contact[:, a0] & in_contact[:, a1]) | (in_contact[:, b0] & in_contact[:, b1])
        is_diag = (n_contact == 2) & is_diag_pair
        is_non_diag_pair = (n_contact == 2) & (~is_diag_pair)
        is_flight = n_contact == 0
        is_all4 = n_contact == 4

        if flight_speed_fade_start is not None and command is not None:
            cmd_speed = torch.linalg.vector_norm(command[:, :2], dim=1)
            fade_frac = (
                (flight_speed_fade_end - cmd_speed) / (flight_speed_fade_end - flight_speed_fade_start)
            ).clamp(0.0, 1.0)
            flight_scale = flight_speed_fade_min + (1.0 - flight_speed_fade_min) * fade_frac
        else:
            flight_scale = 1.0

        ema_a = 0.5 * (self.contact_ema[:, a0] + self.contact_ema[:, a1])
        ema_b = 0.5 * (self.contact_ema[:, b0] + self.contact_ema[:, b1])
        sym_pen = (
            symmetry_penalty_scale * ((ema_a - ema_b).abs() - symmetry_deadzone).clamp_min(0.0).square()
        ).clamp_max(1.0)
        score = (
            diag_reward * is_diag.float()
            + non_diag_pair_penalty * is_non_diag_pair.float()
            + flight_penalty * flight_scale * is_flight.float()
            + all4_penalty * is_all4.float()
            - sym_pen
        )
        return score * moving.float()


def feet_gait_adaptive_phase(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    command_name: str = "twist",
    freq_base: float = 1.80,
    freq_vel_gain: float = 0.80,
    freq_min: float = 1.80,
    freq_max: float = 3.50,
    yaw_speed_radius: float = 0.30,
    duty_base: float = 0.58,
    duty_vel_gain: float = 0.065,
    duty_min: float = 0.46,
    duty_max: float = 0.58,
    transition_sigma: float = 0.05,
) -> torch.Tensor:
    """Smooth continuous diagonal-trot gait reward driven by adaptive_gait_phase."""
    if not math.isfinite(transition_sigma) or transition_sigma <= 0.0:
        raise ValueError(f"transition_sigma must be finite and positive, got {transition_sigma}")

    from .observations import (
        adaptive_gait_phase,
        advance_adaptive_gait_phase,
        compute_adaptive_gait_frequency_and_duty,
    )

    cfg = getattr(env, "cfg", None)
    if cfg is not None and hasattr(cfg, "observations"):
        obs_groups = cfg.observations
        actor_grp = obs_groups.get("actor") if isinstance(obs_groups, dict) else None
        if actor_grp is not None and "phase" in actor_grp.terms:
            if actor_grp.terms["phase"].func is not adaptive_gait_phase:
                raise ValueError("feet_gait_adaptive_phase requires obs['actor']['phase'].func to be adaptive_gait_phase")

    command = env.command_manager.get_command(command_name)
    assert command is not None, f"Command '{command_name}' not found."
    _, _, _, duty = compute_adaptive_gait_frequency_and_duty(
        command,
        freq_base=freq_base,
        freq_vel_gain=freq_vel_gain,
        freq_min=freq_min,
        freq_max=freq_max,
        yaw_speed_radius=yaw_speed_radius,
        duty_base=duty_base,
        duty_vel_gain=duty_vel_gain,
        duty_min=duty_min,
        duty_max=duty_max,
    )
    phase, standing, _ = advance_adaptive_gait_phase(
        env,
        command_name=command_name,
        freq_base=freq_base,
        freq_vel_gain=freq_vel_gain,
        freq_min=freq_min,
        freq_max=freq_max,
        yaw_speed_radius=yaw_speed_radius,
        update_standing_and_freq=False,
    )

    sensor: ContactSensor = env.scene[sensor_name]
    if sensor.data.found is not None:
        in_contact = sensor.data.found > 0
    elif sensor.data.current_contact_time is not None:
        in_contact = sensor.data.current_contact_time > 0.0
    else:
        raise ValueError(f"Contact sensor '{sensor_name}' lacks 'found' and 'current_contact_time'")
    if in_contact.ndim != 2 or in_contact.shape[1] != 4:
        raise ValueError(f"feet_gait_adaptive_phase requires [B, 4] foot contacts, got {tuple(in_contact.shape)}")

    (a0, a1), (b0, b1) = _diagonal_foot_pairs(sensor)
    offsets = torch.zeros((1, 4), device=in_contact.device, dtype=torch.float32)
    offsets[0, a0] = 0.0
    offsets[0, a1] = 0.0
    offsets[0, b0] = 0.5
    offsets[0, b1] = 0.5

    leg_phase = (phase.to(device=in_contact.device, dtype=torch.float32).unsqueeze(1) + offsets) % 1.0
    d = duty.to(device=in_contact.device, dtype=torch.float32).unsqueeze(1)
    inv_sigma = 1.0 / float(transition_sigma)
    p_stance = (
        torch.special.ndtr(leg_phase * inv_sigma) * (1.0 - torch.special.ndtr((leg_phase - d) * inv_sigma))
        + torch.special.ndtr((leg_phase - 1.0) * inv_sigma) * (1.0 - torch.special.ndtr((leg_phase - 1.0 - d) * inv_sigma))
    )
    desired_sign = 2.0 * p_stance - 1.0
    actual_sign = 2.0 * in_contact.float() - 1.0
    score = (desired_sign * actual_sign).mean(dim=1)
    return score * (~standing.to(device=in_contact.device)).float()


