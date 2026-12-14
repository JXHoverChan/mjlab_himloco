from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.sensor.terrain_height_sensor import TerrainHeightSensor

from .command_utils import is_standing_command
from .rewards import _fit_ray_plane

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

def foot_height(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """Return each foot's vertical clearance above the local terrain.

  ``TerrainHeightSensor`` computes ``foot_frame_z - terrain_hit_z`` for the
  rays around each foot.  This keeps the critic feature invariant to the
  absolute world elevation of a terrain patch while retaining the local
  clearance that matters for locomotion.
  """
  sensor = env.scene[sensor_name]
  assert isinstance(sensor, TerrainHeightSensor), (
    f"foot_height requires a TerrainHeightSensor, got {type(sensor).__name__}"
  )
  return sensor.data.heights


def foot_air_time(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = sensor.data
  current_air_time = sensor_data.current_air_time
  assert current_air_time is not None
  return current_air_time


def foot_contact(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = sensor.data
  assert sensor_data.found is not None
  return (sensor_data.found > 0).float()


def foot_contact_forces(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = sensor.data
  assert sensor_data.force is not None
  forces_flat = sensor_data.force.flatten(start_dim=1)  # [B, N*3]
  return torch.sign(forces_flat) * torch.log1p(torch.abs(forces_flat))


def phase(env: ManagerBasedRlEnv, period: float, command_name: str) -> torch.Tensor:
    global_phase = (env.episode_length_buf * env.step_dt) % period / period
    phase = torch.zeros(env.num_envs, 2, device=env.device)
    phase[:, 0] = torch.sin(global_phase * torch.pi * 2.0)
    phase[:, 1] = torch.cos(global_phase * torch.pi * 2.0)
    stand_mask = torch.linalg.norm(env.command_manager.get_command(command_name), dim=1) < 0.1
    phase = torch.where(stand_mask.unsqueeze(1), torch.zeros_like(phase), phase)
    return phase


def phase_for_commanded_motion(
  env: ManagerBasedRlEnv, period: float, command_name: str
) -> torch.Tensor:
  """Keep phase for any nonzero motion command, including slow pure yaw."""
  command = env.command_manager.get_command(command_name)
  assert command is not None
  angle = (env.episode_length_buf * env.step_dt) % period / period * (2 * torch.pi)
  value = torch.stack((torch.sin(angle), torch.cos(angle)), dim=-1)
  return torch.where(is_standing_command(command).unsqueeze(-1), 0.0, value)


def _validate_adaptive_gait_params(
  *,
  freq_base: float,
  freq_vel_gain: float,
  freq_min: float,
  freq_max: float,
  yaw_speed_radius: float,
  duty_base: float,
  duty_vel_gain: float,
  duty_min: float,
  duty_max: float,
) -> None:
  for name, val in (
    ("freq_base", freq_base),
    ("freq_vel_gain", freq_vel_gain),
    ("freq_min", freq_min),
    ("freq_max", freq_max),
    ("yaw_speed_radius", yaw_speed_radius),
    ("duty_base", duty_base),
    ("duty_vel_gain", duty_vel_gain),
    ("duty_min", duty_min),
    ("duty_max", duty_max),
  ):
    if not math.isfinite(val):
      raise ValueError(f"{name} must be finite, got {val}")
  if not (0.0 < freq_min <= freq_max) or freq_base <= 0.0:
    raise ValueError("Adaptive gait frequency bounds must satisfy 0 < freq_min <= freq_max and freq_base > 0.")
  if freq_vel_gain < 0.0 or duty_vel_gain < 0.0 or yaw_speed_radius < 0.0:
    raise ValueError("Adaptive gait speed gains and yaw_speed_radius must be non-negative.")
  if not (0.0 < duty_min <= duty_max < 1.0) or not (0.0 < duty_base < 1.0):
    raise ValueError("Adaptive gait duty bounds must lie strictly inside (0, 1) with duty_min <= duty_max.")


def compute_adaptive_gait_frequency_and_duty(
  command: torch.Tensor,
  *,
  freq_base: float = 1.80,
  freq_vel_gain: float = 0.80,
  freq_min: float = 1.80,
  freq_max: float = 3.50,
  yaw_speed_radius: float = 0.30,
  duty_base: float = 0.58,
  duty_vel_gain: float = 0.065,
  duty_min: float = 0.46,
  duty_max: float = 0.58,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
  """Compute standing mask, effective planar speed, step frequency [Hz], and stance duty."""
  _validate_adaptive_gait_params(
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
  standing = is_standing_command(command)
  v_eff = torch.sqrt(
    command[:, 0].square()
    + command[:, 1].square()
    + (yaw_speed_radius * command[:, 2]).square()
  )
  freq = torch.where(
    standing,
    torch.zeros_like(v_eff),
    (freq_base + freq_vel_gain * v_eff).clamp(min=freq_min, max=freq_max),
  )
  duty = (duty_base - duty_vel_gain * v_eff).clamp(min=duty_min, max=duty_max)
  return standing, v_eff, freq, duty


def advance_adaptive_gait_phase(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  freq_base: float = 1.80,
  freq_vel_gain: float = 0.80,
  freq_min: float = 1.80,
  freq_max: float = 3.50,
  yaw_speed_radius: float = 0.30,
  *,
  update_standing_and_freq: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Advance and return cached speed-adaptive phase in [0, 1) without phase jumps."""
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  standing, v_eff, curr_freq, _ = compute_adaptive_gait_frequency_and_duty(
    command,
    freq_base=freq_base,
    freq_vel_gain=freq_vel_gain,
    freq_min=freq_min,
    freq_max=freq_max,
    yaw_speed_radius=yaw_speed_radius,
  )
  config_key = (
    command_name,
    float(freq_base),
    float(freq_vel_gain),
    float(freq_min),
    float(freq_max),
    float(yaw_speed_radius),
  )
  num_envs = int(command.shape[0])
  device = command.device

  state = getattr(env, "_adaptive_gait_phase_state", None)
  if state is not None:
    if state["config_key"] != config_key:
      raise ValueError("Conflicting adaptive_gait_phase configuration on the same environment")
    if state["phase"].shape[0] != num_envs or state["phase"].device != device:
      state = None
  if state is None:
    state = {
      "config_key": config_key,
      "phase": torch.zeros(num_envs, dtype=torch.float32, device=device),
      "last_ep_len": torch.full((num_envs,), -1, dtype=torch.long, device=device),
      "last_freq": torch.zeros(num_envs, dtype=torch.float32, device=device),
    }
    setattr(env, "_adaptive_gait_phase_state", state)

  with torch.no_grad():
    ep_len = env.episode_length_buf.to(device=device, dtype=torch.long)
    phase = state["phase"]
    last_ep_len = state["last_ep_len"]
    last_freq = state["last_freq"]
    step_dt = float(env.step_dt)

    uninit = last_ep_len < 0
    reset_mask = (ep_len == 0) | ((~uninit) & (ep_len < last_ep_len))
    delta = (ep_len - last_ep_len).clamp_min(0)
    advance_mask = (~uninit) & (~reset_mask) & (delta > 0)

    curr_freq_f = curr_freq.to(dtype=torch.float32)
    new_phase = torch.where(
      advance_mask,
      (phase + last_freq * (step_dt * delta.float())) % 1.0,
      phase,
    )
    init_phase = (ep_len.float() * step_dt * curr_freq_f) % 1.0
    new_phase = torch.where(uninit, init_phase, new_phase)
    new_phase = torch.where(reset_mask, torch.zeros_like(new_phase), new_phase)

    new_last_ep_len = torch.where(uninit | reset_mask | advance_mask, ep_len, last_ep_len)
    new_last_freq = torch.where(uninit | reset_mask, curr_freq_f, last_freq)

    if update_standing_and_freq:
      new_phase = torch.where(standing, torch.zeros_like(new_phase), new_phase)
      new_last_freq = curr_freq_f

    phase.copy_(new_phase)
    last_ep_len.copy_(new_last_ep_len)
    last_freq.copy_(new_last_freq)
    out_phase = phase.clone()

  return out_phase, standing, v_eff


def adaptive_gait_phase(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  freq_base: float = 1.80,
  freq_vel_gain: float = 0.80,
  freq_min: float = 1.80,
  freq_max: float = 3.50,
  yaw_speed_radius: float = 0.30,
) -> torch.Tensor:
  """Return smooth continuous speed-adaptive gait phase encoding (sin, cos)."""
  phase, standing, _ = advance_adaptive_gait_phase(
    env,
    command_name=command_name,
    freq_base=freq_base,
    freq_vel_gain=freq_vel_gain,
    freq_min=freq_min,
    freq_max=freq_max,
    yaw_speed_radius=yaw_speed_radius,
    update_standing_and_freq=True,
  )
  angle = phase * (2.0 * torch.pi)
  value = torch.stack((torch.sin(angle), torch.cos(angle)), dim=-1)
  return torch.where(standing.unsqueeze(-1), torch.zeros_like(value), value)


def apply_saved_phase_observation(
  cfg: Any,
  saved_env: dict[str, Any] | Path | str | None,
) -> str:
  """Switch eval env's phase observation to adaptive_gait_phase when saved env.yaml used it."""
  if saved_env is None:
    return "fixed_default"
  if isinstance(saved_env, (str, Path)):
    path = Path(saved_env)
    if not path.is_file():
      return "fixed_default"
    try:
      from sim2sim.snapshot import read_snapshot
    except ModuleNotFoundError:
      from src.snapshot import read_snapshot

    saved_data = read_snapshot(path)
  else:
    saved_data = saved_env

  if not isinstance(saved_data, dict):
    return "fixed_default"
  phase_term = (
    saved_data.get("observations", {})
    .get("actor", {})
    .get("terms", {})
    .get("phase")
  )
  if not isinstance(phase_term, dict):
    return "fixed_default"
  func_ref = phase_term.get("func")
  is_adaptive = (
    func_ref is adaptive_gait_phase
    or str(func_ref or "").rsplit(".", 1)[-1].rsplit(":", 1)[-1] == "adaptive_gait_phase"
  )
  if not is_adaptive:
    return "fixed_default"

  params = dict(phase_term.get("params") or {})
  observations = getattr(cfg, "observations", {})
  for group in ("actor", "critic"):
    if group in observations and "phase" in observations[group].terms:
      observations[group].terms["phase"].func = adaptive_gait_phase
      observations[group].terms["phase"].params = dict(params)
  return "adaptive_gait_phase"


def scaled_terrain_height(
  env: ManagerBasedRlEnv, sensor_name: str, max_height: float = 0.5
) -> torch.Tensor:
  """Return clipped local terrain clearances normalized into ``[0, 1]``."""
  if max_height <= 0.0:
    raise ValueError(f"max_height must be positive, got {max_height}")
  sensor = env.scene[sensor_name]
  assert isinstance(sensor, TerrainHeightSensor), (
    f"scaled_terrain_height requires a TerrainHeightSensor, got {type(sensor).__name__}"
  )
  return sensor.data.heights.clamp(0.0, max_height) / max_height


def body_terrain_plane_features(
  env: ManagerBasedRlEnv,
  sensor_name: str = "him_base_height_scan",
  max_slope: float = 1.2,
  roughness_scale: float = 0.15,
  step_deadzone: float = 0.016,
  step_max_boost: float = 0.105,
  step_quantile: float = 0.90,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Compute 4D body-frame terrain slope, roughness, and upper-quantile step features."""
  if roughness_scale <= 0.0:
    raise ValueError(f"roughness_scale must be positive, got {roughness_scale}")
  if step_max_boost <= 0.0:
    raise ValueError(f"step_max_boost must be positive, got {step_max_boost}")
  if not (0.0 < step_quantile <= 1.0):
    raise ValueError(f"step_quantile must be in (0, 1], got {step_quantile}")
  _, dx, dy, dz, raw_sx, raw_sy = _fit_ray_plane(env, sensor_name, max_slope=max_slope)
  res = dz - (raw_sx[:, None] * dx + raw_sy[:, None] * dy)
  res_rms = torch.sqrt((res * res).mean(dim=1))

  asset = env.scene[asset_cfg.name]
  w, x, y, z = asset.data.root_link_quat_w.unbind(-1)
  fx = 1.0 - 2.0 * (y * y + z * z)
  fy = 2.0 * (x * y + w * z)
  heading_norm = torch.hypot(fx, fy).clamp_min(1e-6)
  cos_psi = fx / heading_norm
  sin_psi = fy / heading_norm
  s_fwd_b = raw_sx * cos_psi + raw_sy * sin_psi
  s_lat_b = -raw_sx * sin_psi + raw_sy * cos_psi

  cos_true = torch.rsqrt(1.0 + raw_sx * raw_sx + raw_sy * raw_sy)
  normal_protrusion = res * cos_true[:, None]
  q_val = torch.quantile(normal_protrusion, step_quantile, dim=1)
  step_boost = (q_val - step_deadzone).clamp(min=0.0, max=step_max_boost)

  return torch.stack(
    (
      s_fwd_b.clamp(-1.0, 1.0),
      s_lat_b.clamp(-1.0, 1.0),
      (res_rms / roughness_scale).clamp(0.0, 1.5),
      (step_boost / step_max_boost).clamp(0.0, 1.5),
    ),
    dim=-1,
  )
