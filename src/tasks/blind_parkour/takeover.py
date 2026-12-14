"""Stage I closed-loop Skill #1/#2/#3 -> Frozen Skill #0 proprioceptive takeover logic.

Implements:
- ``Stage1AcceptanceConfig`` & ``ProprioceptiveTakeoverController`` (Skill #1 climb -> Skill #0).
- ``Stage1DropAcceptanceConfig`` & ``ProprioceptiveDropTakeoverController`` (Skill #2 drop -> Skill #0).
- ``Stage1JumpAcceptanceConfig`` & ``ProprioceptiveJumpTakeoverController`` (Skill #3 jump -> Skill #0).
- Pure proprioceptive gating using ONLY IMU/gyro + expert's predicted 16D ``aux_state``;
  zero oracle heights, gap widths, or edge distances permitted at inference/handover time.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import torch

MODE_CLIMB: int = 0
MODE_DROP: int = 0
MODE_JUMP: int = 0
MODE_CRAWL: int = 0
MODE_RECOVER: int = 0
MODE_BLENDING: int = 1
MODE_SKILL0_ACTIVE: int = 2


@dataclass(frozen=True)
class Stage1AcceptanceConfig:
  """Acceptance thresholds for Stage 3A Stage I Skill #1 -> Skill #0 handover."""

  platform_heights_m: tuple[float, ...] = (0.25, 0.30)
  mount_margin_x_m: float = 0.25
  min_mount_base_clearance_z: float = 0.18
  handover_window_s: float = 0.20
  steady_tracking_s: float = 3.0
  min_success_rate: float = 0.95
  max_handover_tilt_deg: float = 22.0
  max_steady_tilt_deg: float = 15.0
  max_steady_vx_mae: float = 0.12
  max_upper_contact_n: float = 1.0
  max_hip_contact_n: float = 2.0
  max_head_lidar_contact_n: float = 40.0
  max_base_torso_contact_n: float = 80.0
  step_dt: float = 0.02


@dataclass(frozen=True)
class Stage1DropAcceptanceConfig:
  """Acceptance thresholds for Stage 3A Stage I Skill #2 -> Skill #0 handover."""

  drop_heights_m: tuple[float, ...] = (0.35, 0.50)
  landing_margin_x_m: float = 0.25
  min_landing_base_z_m: float = 0.16
  max_landing_base_z_m: float = 0.48
  handover_window_s: float = 0.20
  steady_tracking_s: float = 3.0
  min_success_rate: float = 0.95
  max_handover_tilt_deg: float = 22.0
  max_steady_tilt_deg: float = 15.0
  max_steady_vx_mae: float = 0.12
  max_upper_contact_n: float = 1.0
  step_dt: float = 0.02


@dataclass(frozen=True)
class Stage1JumpAcceptanceConfig:
  """Acceptance thresholds for Stage 3A Stage I Skill #3 -> Skill #0 handover."""

  gap_widths_m: tuple[float, ...] = (0.40, 0.60)
  landing_margin_x_m: float = 0.25
  min_landing_base_z_m: float = 0.18
  max_landing_base_z_m: float = 0.48
  handover_window_s: float = 0.20
  steady_tracking_s: float = 3.0
  min_success_rate: float = 0.95
  max_handover_tilt_deg: float = 22.0
  max_steady_tilt_deg: float = 15.0
  max_steady_vx_mae: float = 0.12
  max_upper_contact_n: float = 1.0
  step_dt: float = 0.02


@dataclass(frozen=True)
class Stage1CrawlAcceptanceConfig:
  """Acceptance thresholds for Stage 3A Stage I Skill #4 -> Skill #0 handover."""

  clearances_m: tuple[float, ...] = (0.30, 0.26)
  exit_margin_x_m: float = 0.35
  min_standup_base_z_m: float = 0.25
  max_standup_base_z_m: float = 0.40
  handover_window_s: float = 0.20
  steady_tracking_s: float = 3.0
  min_success_rate: float = 0.95
  max_handover_tilt_deg: float = 22.0
  max_steady_tilt_deg: float = 15.0
  max_steady_vx_mae: float = 0.12
  max_upper_contact_n: float = 1.0
  step_dt: float = 0.02


@dataclass(frozen=True)
class Stage1FallRecoveryAcceptanceConfig:
  """Acceptance thresholds for Stage 3A Stage I Skill #5 -> Skill #0 handover."""

  eval_roll_deg: tuple[float, ...] = (90.0, 180.0)
  min_standup_base_z_m: float = 0.24
  max_standup_base_z_m: float = 0.44
  max_recovery_time_s: float = 5.5
  handover_window_s: float = 0.20
  steady_tracking_s: float = 3.0
  min_success_rate: float = 0.95
  max_handover_tilt_deg: float = 22.0
  max_steady_tilt_deg: float = 15.0
  max_steady_vx_mae: float = 0.12
  max_upper_contact_n: float = 1.0
  step_dt: float = 0.02


@dataclass(frozen=True)
class TakeoverControllerConfig:
  """Thresholds for the pure-proprioceptive climb -> Skill #0 handover trigger."""

  step_dt: float = 0.02
  handover_window_s: float = 0.20
  min_climb_time_s: float = 1.0
  require_climb_event: bool = True
  arm_step_protrusion_min: float = 0.38
  arm_slope_mag_min: float = 0.24
  arm_pitch_deg_min: float = 10.0
  confirm_steps: int = 5
  confirm_max_tilt_deg: float = 15.0
  confirm_max_ang_vel_xy: float = 0.85
  confirm_min_loaded_feet: int = 2
  confirm_foot_contact_thresh: float = 0.5
  confirm_max_slope_abs: float = 0.25
  confirm_max_step_protrusion: float = 0.35


@dataclass(frozen=True)
class DropTakeoverControllerConfig:
  """Thresholds for the pure-proprioceptive drop -> Skill #0 handover trigger."""

  step_dt: float = 0.02
  handover_window_s: float = 0.20
  min_drop_time_s: float = 0.8
  require_drop_event: bool = True
  arm_max_loaded_feet: int = -1
  arm_foot_height_scaled_min: float = 0.45
  arm_tilt_deg_min: float = 14.0
  confirm_steps: int = 10
  confirm_max_tilt_deg: float = 10.0
  confirm_max_ang_vel_xy: float = 0.85
  confirm_min_loaded_feet: int = 2
  confirm_foot_contact_thresh: float = 0.5
  confirm_max_slope_abs: float = 0.25
  confirm_max_step_protrusion: float = 0.35


@dataclass(frozen=True)
class JumpTakeoverControllerConfig:
  """Thresholds for the pure-proprioceptive commanded jump -> Skill #0 handover trigger."""

  step_dt: float = 0.02
  handover_window_s: float = 0.20
  min_jump_time_s: float = 0.6
  require_jump_event: bool = True
  arm_max_loaded_feet: int = -1
  arm_foot_height_scaled_min: float = 0.50
  arm_tilt_deg_min: float = 12.0
  confirm_steps: int = 10
  confirm_max_tilt_deg: float = 10.0
  confirm_max_ang_vel_xy: float = 0.85
  confirm_min_loaded_feet: int = 2
  confirm_foot_contact_thresh: float = 0.5
  confirm_max_slope_abs: float = 0.25
  confirm_max_step_protrusion: float = 0.35


@dataclass(frozen=True)
class CrawlTakeoverControllerConfig:
  """Thresholds for the pure-proprioceptive tunnel crawl -> Skill #0 handover trigger."""

  step_dt: float = 0.02
  handover_window_s: float = 0.20
  min_crawl_time_s: float = 0.6
  require_crawl_event: bool = True
  confirm_steps: int = 10
  confirm_max_tilt_deg: float = 10.0
  confirm_max_ang_vel_xy: float = 0.85
  confirm_min_loaded_feet: int = 2
  confirm_foot_contact_thresh: float = 0.5
  confirm_max_slope_abs: float = 0.25
  confirm_max_step_protrusion: float = 0.35
  confirm_min_knee_height_scaled: float = 0.33


@dataclass(frozen=True)
class FallRecoveryTakeoverControllerConfig:
  """Thresholds for pure-proprioceptive fall recovery -> Skill #0 handover trigger."""

  step_dt: float = 0.02
  handover_window_s: float = 0.20
  min_recover_time_s: float = 0.50
  require_fall_event: bool = True
  arm_max_upright_z: float = 0.70
  confirm_steps: int = 10
  confirm_max_tilt_deg: float = 10.0
  confirm_max_ang_vel_xy: float = 0.85
  confirm_min_loaded_feet: int = 2
  confirm_foot_contact_thresh: float = 0.5
  confirm_max_slope_abs: float = 0.25
  confirm_max_step_protrusion: float = 0.35
  confirm_min_knee_height_scaled: float = 0.33


class _BaseHandoverController:
  """Shared pure-proprioceptive confirmation & linear blend engine."""

  def __init__(
    self,
    num_envs: int,
    *,
    device: torch.device | str = "cpu",
    step_dt: float = 0.02,
    handover_window_s: float = 0.20,
    confirm_steps: int = 5,
  ) -> None:
    if num_envs <= 0:
      raise ValueError(f"num_envs must be positive, got {num_envs}")
    self.num_envs = int(num_envs)
    self.device = torch.device(device)
    self._step_dt = float(step_dt)
    self._confirm_steps = int(confirm_steps)
    self._blend_steps = max(1, int(round(handover_window_s / self._step_dt)))

    self.mode = torch.full((self.num_envs,), MODE_CLIMB, device=self.device, dtype=torch.long)
    self.step_count = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
    self.confirm_streak = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
    self.blend_step_counter = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
    self.blend_alpha = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
    self.handover_start_step = torch.full(
      (self.num_envs,), -1, device=self.device, dtype=torch.long
    )
    self.handover_complete_step = torch.full(
      (self.num_envs,), -1, device=self.device, dtype=torch.long
    )

  def reset(self, env_ids: torch.Tensor | None = None) -> None:
    if env_ids is None:
      idx = slice(None)
    else:
      idx = env_ids
      if len(env_ids) == 0:
        return
    self.mode[idx] = MODE_CLIMB
    self.step_count[idx] = 0
    self.confirm_streak[idx] = 0
    self.blend_step_counter[idx] = 0
    self.blend_alpha[idx] = 0.0
    self.handover_start_step[idx] = -1
    self.handover_complete_step[idx] = -1

  def _advance_handover(
    self,
    *,
    eligible: torch.Tensor,
    settled_flat: torch.Tensor,
    a_expert: torch.Tensor,
    a_skill0: torch.Tensor,
  ) -> torch.Tensor:
    current_step = self.step_count.clone()
    self.confirm_streak = torch.where(
      eligible & settled_flat,
      self.confirm_streak + 1,
      torch.zeros_like(self.confirm_streak),
    )

    trigger_blend = eligible & (self.confirm_streak >= self._confirm_steps)
    if trigger_blend.any():
      self.mode[trigger_blend] = MODE_BLENDING
      self.blend_step_counter[trigger_blend] = 0
      self.handover_start_step[trigger_blend] = current_step[trigger_blend]

    in_blend = self.mode == MODE_BLENDING
    if in_blend.any():
      self.blend_step_counter[in_blend] += 1
      raw_alpha = self.blend_step_counter.float() / float(self._blend_steps)
      self.blend_alpha[in_blend] = torch.clamp(raw_alpha[in_blend], 0.0, 1.0)
      finished = in_blend & (self.blend_step_counter >= self._blend_steps)
      if finished.any():
        self.mode[finished] = MODE_SKILL0_ACTIVE
        self.blend_alpha[finished] = 1.0
        self.handover_complete_step[finished] = current_step[finished]

    in_skill0 = self.mode == MODE_SKILL0_ACTIVE
    if in_skill0.any():
      self.blend_alpha[in_skill0] = 1.0

    alpha = self.blend_alpha.unsqueeze(-1)
    blended = (1.0 - alpha) * a_expert + alpha * a_skill0
    self.step_count += 1
    return blended


def _flat_settled_mask(
  *,
  projected_gravity_b: torch.Tensor,
  base_ang_vel_b: torch.Tensor,
  pred_aux_state: torch.Tensor,
  foot_contact_thresh: float,
  max_tilt_deg: float,
  max_ang_vel_xy: float,
  min_loaded_feet: int,
  max_slope_abs: float,
  max_step_protrusion: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  upright_z = -projected_gravity_b[:, 2]
  ang_vel_xy = torch.linalg.norm(base_ang_vel_b[:, :2], dim=-1)
  pred_contacts = (pred_aux_state[:, 0:4] >= foot_contact_thresh).sum(dim=-1)
  pred_slope_fwd = torch.abs(pred_aux_state[:, 12])
  pred_slope_lat = torch.abs(pred_aux_state[:, 13])
  pred_step_protrusion = pred_aux_state[:, 15]

  cos_confirm = math.cos(math.radians(max_tilt_deg))
  settled_flat = (
    (upright_z >= cos_confirm)
    & (ang_vel_xy <= max_ang_vel_xy)
    & (pred_contacts >= min_loaded_feet)
    & (pred_slope_fwd <= max_slope_abs)
    & (pred_slope_lat <= max_slope_abs)
    & (pred_step_protrusion <= max_step_protrusion)
  )
  return settled_flat, pred_contacts, pred_slope_fwd


class ProprioceptiveTakeoverController(_BaseHandoverController):
  """Pure-proprioceptive state machine blending Skill #1 climb -> frozen Skill #0."""

  def __init__(
    self,
    num_envs: int,
    *,
    device: torch.device | str = "cpu",
    cfg: TakeoverControllerConfig | None = None,
  ) -> None:
    self.cfg = cfg or TakeoverControllerConfig()
    super().__init__(
      num_envs,
      device=device,
      step_dt=self.cfg.step_dt,
      handover_window_s=self.cfg.handover_window_s,
      confirm_steps=self.cfg.confirm_steps,
    )
    self.climb_event_seen = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)

  def reset(self, env_ids: torch.Tensor | None = None) -> None:
    super().reset(env_ids)
    idx = slice(None) if env_ids is None else env_ids
    if env_ids is None or len(env_ids) > 0:
      self.climb_event_seen[idx] = False

  def step(
    self,
    *,
    projected_gravity_b: torch.Tensor,
    base_ang_vel_b: torch.Tensor,
    pred_aux_state: torch.Tensor,
    a_skill1: torch.Tensor,
    a_skill0: torch.Tensor,
    climb_triggered: torch.Tensor | None = None,
  ) -> torch.Tensor:
    """Update mode transitions and return blended control action ``[B, 12]``."""
    cfg = self.cfg
    elapsed_s = self.step_count.float() * cfg.step_dt
    settled_flat, _, pred_slope_fwd = _flat_settled_mask(
      projected_gravity_b=projected_gravity_b,
      base_ang_vel_b=base_ang_vel_b,
      pred_aux_state=pred_aux_state,
      foot_contact_thresh=cfg.confirm_foot_contact_thresh,
      max_tilt_deg=cfg.confirm_max_tilt_deg,
      max_ang_vel_xy=cfg.confirm_max_ang_vel_xy,
      min_loaded_feet=cfg.confirm_min_loaded_feet,
      max_slope_abs=cfg.confirm_max_slope_abs,
      max_step_protrusion=cfg.confirm_max_step_protrusion,
    )
    pitch_proxy = torch.abs(projected_gravity_b[:, 0])
    pred_step_protrusion = pred_aux_state[:, 15]
    arm_pitch_sin = math.sin(math.radians(cfg.arm_pitch_deg_min))
    saw_climb_cue = (
      (pred_step_protrusion >= cfg.arm_step_protrusion_min)
      | (pred_slope_fwd >= cfg.arm_slope_mag_min)
      | (pitch_proxy >= arm_pitch_sin)
    )
    if climb_triggered is not None:
      saw_climb_cue = saw_climb_cue & climb_triggered.bool()
    self.climb_event_seen |= (self.mode == MODE_CLIMB) & saw_climb_cue

    armed = (~torch.tensor(cfg.require_climb_event, device=self.device)) | self.climb_event_seen
    eligible = (self.mode == MODE_CLIMB) & (elapsed_s >= cfg.min_climb_time_s) & armed
    return self._advance_handover(
      eligible=eligible, settled_flat=settled_flat, a_expert=a_skill1, a_skill0=a_skill0
    )


def _airborne_or_tilt_cue(
  *,
  projected_gravity_b: torch.Tensor,
  pred_aux_state: torch.Tensor,
  pred_contacts: torch.Tensor,
  max_loaded_feet: int,
  foot_height_scaled_min: float,
  tilt_deg_min: float,
) -> torch.Tensor:
  """Return boolean cue indicating unweighting, foot clearance, or body tilt excursion."""
  upright_z = -projected_gravity_b[:, 2]
  max_foot_clearance_scaled = pred_aux_state[:, 4:8].max(dim=-1).values
  cos_arm_tilt = math.cos(math.radians(tilt_deg_min))
  cue = (max_foot_clearance_scaled >= foot_height_scaled_min) | (upright_z <= cos_arm_tilt)
  if max_loaded_feet >= 0:
    cue = cue | (pred_contacts <= max_loaded_feet)
  return cue


class ProprioceptiveDropTakeoverController(_BaseHandoverController):
  """Pure-proprioceptive state machine blending Skill #2 drop recovery -> frozen Skill #0."""

  def __init__(
    self,
    num_envs: int,
    *,
    device: torch.device | str = "cpu",
    cfg: DropTakeoverControllerConfig | None = None,
  ) -> None:
    self.cfg = cfg or DropTakeoverControllerConfig()
    super().__init__(
      num_envs,
      device=device,
      step_dt=self.cfg.step_dt,
      handover_window_s=self.cfg.handover_window_s,
      confirm_steps=self.cfg.confirm_steps,
    )
    self.drop_event_seen = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)

  def reset(self, env_ids: torch.Tensor | None = None) -> None:
    super().reset(env_ids)
    idx = slice(None) if env_ids is None else env_ids
    if env_ids is None or len(env_ids) > 0:
      self.drop_event_seen[idx] = False

  def step(
    self,
    *,
    projected_gravity_b: torch.Tensor,
    base_ang_vel_b: torch.Tensor,
    pred_aux_state: torch.Tensor,
    a_skill2: torch.Tensor,
    a_skill0: torch.Tensor,
  ) -> torch.Tensor:
    """Update mode transitions and return blended control action ``[B, 12]``."""
    cfg = self.cfg
    elapsed_s = self.step_count.float() * cfg.step_dt
    settled_flat, pred_contacts, _ = _flat_settled_mask(
      projected_gravity_b=projected_gravity_b,
      base_ang_vel_b=base_ang_vel_b,
      pred_aux_state=pred_aux_state,
      foot_contact_thresh=cfg.confirm_foot_contact_thresh,
      max_tilt_deg=cfg.confirm_max_tilt_deg,
      max_ang_vel_xy=cfg.confirm_max_ang_vel_xy,
      min_loaded_feet=cfg.confirm_min_loaded_feet,
      max_slope_abs=cfg.confirm_max_slope_abs,
      max_step_protrusion=cfg.confirm_max_step_protrusion,
    )
    # Arm strictly on proprioceptive unweighting / airborne foot clearance / tilt excursion.
    saw_drop_cue = _airborne_or_tilt_cue(
      projected_gravity_b=projected_gravity_b,
      pred_aux_state=pred_aux_state,
      pred_contacts=pred_contacts,
      max_loaded_feet=cfg.arm_max_loaded_feet,
      foot_height_scaled_min=cfg.arm_foot_height_scaled_min,
      tilt_deg_min=cfg.arm_tilt_deg_min,
    )
    self.drop_event_seen |= (self.mode == MODE_DROP) & saw_drop_cue

    armed = (~torch.tensor(cfg.require_drop_event, device=self.device)) | self.drop_event_seen
    eligible = (self.mode == MODE_DROP) & (elapsed_s >= cfg.min_drop_time_s) & armed
    return self._advance_handover(
      eligible=eligible, settled_flat=settled_flat, a_expert=a_skill2, a_skill0=a_skill0
    )


class ProprioceptiveJumpTakeoverController(_BaseHandoverController):
  """Pure-proprioceptive state machine blending Skill #3 commanded jump -> frozen Skill #0."""

  def __init__(
    self,
    num_envs: int,
    *,
    device: torch.device | str = "cpu",
    cfg: JumpTakeoverControllerConfig | None = None,
  ) -> None:
    self.cfg = cfg or JumpTakeoverControllerConfig()
    super().__init__(
      num_envs,
      device=device,
      step_dt=self.cfg.step_dt,
      handover_window_s=self.cfg.handover_window_s,
      confirm_steps=self.cfg.confirm_steps,
    )
    self.jump_event_seen = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)

  def reset(self, env_ids: torch.Tensor | None = None) -> None:
    super().reset(env_ids)
    idx = slice(None) if env_ids is None else env_ids
    if env_ids is None or len(env_ids) > 0:
      self.jump_event_seen[idx] = False

  def step(
    self,
    *,
    projected_gravity_b: torch.Tensor,
    base_ang_vel_b: torch.Tensor,
    pred_aux_state: torch.Tensor,
    a_skill3: torch.Tensor,
    a_skill0: torch.Tensor,
    jump_triggered: torch.Tensor | None = None,
  ) -> torch.Tensor:
    """Update mode transitions and return blended control action ``[B, 12]``."""
    cfg = self.cfg
    elapsed_s = self.step_count.float() * cfg.step_dt
    settled_flat, pred_contacts, _ = _flat_settled_mask(
      projected_gravity_b=projected_gravity_b,
      base_ang_vel_b=base_ang_vel_b,
      pred_aux_state=pred_aux_state,
      foot_contact_thresh=cfg.confirm_foot_contact_thresh,
      max_tilt_deg=cfg.confirm_max_tilt_deg,
      max_ang_vel_xy=cfg.confirm_max_ang_vel_xy,
      min_loaded_feet=cfg.confirm_min_loaded_feet,
      max_slope_abs=cfg.confirm_max_slope_abs,
      max_step_protrusion=cfg.confirm_max_step_protrusion,
    )
    airborne_or_tilt = _airborne_or_tilt_cue(
      projected_gravity_b=projected_gravity_b,
      pred_aux_state=pred_aux_state,
      pred_contacts=pred_contacts,
      max_loaded_feet=cfg.arm_max_loaded_feet,
      foot_height_scaled_min=cfg.arm_foot_height_scaled_min,
      tilt_deg_min=cfg.arm_tilt_deg_min,
    )
    saw_jump_cue = (
      airborne_or_tilt if jump_triggered is None else (jump_triggered & airborne_or_tilt)
    )
    self.jump_event_seen |= (self.mode == MODE_JUMP) & saw_jump_cue

    armed = (~torch.tensor(cfg.require_jump_event, device=self.device)) | self.jump_event_seen
    eligible = (self.mode == MODE_JUMP) & (elapsed_s >= cfg.min_jump_time_s) & armed
    return self._advance_handover(
      eligible=eligible, settled_flat=settled_flat, a_expert=a_skill3, a_skill0=a_skill0
    )


class ProprioceptiveCrawlTakeoverController(_BaseHandoverController):
  """Pure-proprioceptive state machine blending Skill #4 tunnel crawl -> frozen Skill #0."""

  def __init__(
    self,
    num_envs: int,
    *,
    device: torch.device | str = "cpu",
    cfg: CrawlTakeoverControllerConfig | None = None,
  ) -> None:
    self.cfg = cfg or CrawlTakeoverControllerConfig()
    super().__init__(
      num_envs,
      device=device,
      step_dt=self.cfg.step_dt,
      handover_window_s=self.cfg.handover_window_s,
      confirm_steps=self.cfg.confirm_steps,
    )
    self.crawl_event_seen = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)

  def reset(self, env_ids: torch.Tensor | None = None) -> None:
    super().reset(env_ids)
    idx = slice(None) if env_ids is None else env_ids
    if env_ids is None or len(env_ids) > 0:
      self.crawl_event_seen[idx] = False

  def step(
    self,
    *,
    projected_gravity_b: torch.Tensor,
    base_ang_vel_b: torch.Tensor,
    pred_aux_state: torch.Tensor,
    a_skill4: torch.Tensor,
    a_skill0: torch.Tensor,
    crouch_active: torch.Tensor | None = None,
  ) -> torch.Tensor:
    """Update mode transitions and return blended control action ``[B, 12]``."""
    cfg = self.cfg
    elapsed_s = self.step_count.float() * cfg.step_dt
    settled_flat, _, _ = _flat_settled_mask(
      projected_gravity_b=projected_gravity_b,
      base_ang_vel_b=base_ang_vel_b,
      pred_aux_state=pred_aux_state,
      foot_contact_thresh=cfg.confirm_foot_contact_thresh,
      max_tilt_deg=cfg.confirm_max_tilt_deg,
      max_ang_vel_xy=cfg.confirm_max_ang_vel_xy,
      min_loaded_feet=cfg.confirm_min_loaded_feet,
      max_slope_abs=cfg.confirm_max_slope_abs,
      max_step_protrusion=cfg.confirm_max_step_protrusion,
    )
    knee_height_scaled = pred_aux_state[:, 8:12].mean(dim=-1)
    if crouch_active is not None:
      crouch_flag = crouch_active.to(device=self.device, dtype=torch.bool)
      saw_crawl_cue = crouch_flag
      out_of_tunnel = ~crouch_flag
    else:
      saw_crawl_cue = knee_height_scaled < cfg.confirm_min_knee_height_scaled
      out_of_tunnel = torch.ones_like(knee_height_scaled, dtype=torch.bool)
    self.crawl_event_seen |= (self.mode == MODE_CRAWL) & saw_crawl_cue

    stood_flat = (
      settled_flat
      & out_of_tunnel
      & (knee_height_scaled >= cfg.confirm_min_knee_height_scaled)
    )
    armed = (~torch.tensor(cfg.require_crawl_event, device=self.device)) | self.crawl_event_seen
    eligible = (self.mode == MODE_CRAWL) & (elapsed_s >= cfg.min_crawl_time_s) & armed
    return self._advance_handover(
      eligible=eligible, settled_flat=stood_flat, a_expert=a_skill4, a_skill0=a_skill0
    )


class ProprioceptiveFallRecoveryTakeoverController(_BaseHandoverController):
  """Pure-proprioceptive state machine blending Skill #5 fall recovery -> frozen Skill #0."""

  def __init__(
    self,
    num_envs: int,
    *,
    device: torch.device | str = "cpu",
    cfg: FallRecoveryTakeoverControllerConfig | None = None,
  ) -> None:
    self.cfg = cfg or FallRecoveryTakeoverControllerConfig()
    super().__init__(
      num_envs,
      device=device,
      step_dt=self.cfg.step_dt,
      handover_window_s=self.cfg.handover_window_s,
      confirm_steps=self.cfg.confirm_steps,
    )
    self.fall_event_seen = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)

  def reset(self, env_ids: torch.Tensor | None = None) -> None:
    super().reset(env_ids)
    idx = slice(None) if env_ids is None else env_ids
    if env_ids is None or len(env_ids) > 0:
      self.fall_event_seen[idx] = False

  def step(
    self,
    *,
    projected_gravity_b: torch.Tensor,
    base_ang_vel_b: torch.Tensor,
    pred_aux_state: torch.Tensor,
    a_skill5: torch.Tensor,
    a_skill0: torch.Tensor,
  ) -> torch.Tensor:
    """Update mode transitions and return blended control action ``[B, 12]``."""
    cfg = self.cfg
    elapsed_s = self.step_count.float() * cfg.step_dt
    settled_flat, _, _ = _flat_settled_mask(
      projected_gravity_b=projected_gravity_b,
      base_ang_vel_b=base_ang_vel_b,
      pred_aux_state=pred_aux_state,
      foot_contact_thresh=cfg.confirm_foot_contact_thresh,
      max_tilt_deg=cfg.confirm_max_tilt_deg,
      max_ang_vel_xy=cfg.confirm_max_ang_vel_xy,
      min_loaded_feet=cfg.confirm_min_loaded_feet,
      max_slope_abs=cfg.confirm_max_slope_abs,
      max_step_protrusion=cfg.confirm_max_step_protrusion,
    )
    upright_z = -projected_gravity_b[:, 2]
    self.fall_event_seen |= (self.mode == MODE_RECOVER) & (upright_z <= cfg.arm_max_upright_z)

    knee_height_scaled = pred_aux_state[:, 8:12].mean(dim=-1)
    stood_flat = settled_flat & (knee_height_scaled >= cfg.confirm_min_knee_height_scaled)
    armed = (~torch.tensor(cfg.require_fall_event, device=self.device)) | self.fall_event_seen
    eligible = (self.mode == MODE_RECOVER) & (elapsed_s >= cfg.min_recover_time_s) & armed
    return self._advance_handover(
      eligible=eligible, settled_flat=stood_flat, a_expert=a_skill5, a_skill0=a_skill0
    )


def _evaluate_handover_and_steady(
  *,
  trace: dict[str, Any],
  goal_mask: np.ndarray,
  missing_goal_label: str,
  lost_goal_label: str,
  dt: float,
  handover_window_s: float,
  steady_tracking_s: float,
  max_handover_tilt_deg: float,
  max_steady_tilt_deg: float,
  max_steady_vx_mae: float,
  max_upper_contact_n: float,
  check_upper_contact_from_handover: bool = False,
  max_recovery_time_s: float | None = None,
) -> dict[str, Any]:
  root_x = np.asarray(trace["root_x_m"], dtype=np.float64)
  root_y = np.asarray(trace["root_y_m"], dtype=np.float64)
  root_z = np.asarray(trace["root_z_m"], dtype=np.float64)
  upright_z = np.asarray(trace["upright_z"], dtype=np.float64)
  vx = np.asarray(trace["vx_mps"], dtype=np.float64)
  cmd_vx = np.asarray(trace["cmd_vx_mps"], dtype=np.float64)
  upper_n = np.asarray(trace["upper_contact_n"], dtype=np.float64)
  mode = np.asarray(trace["mode"], dtype=np.int64)

  t_steps = len(root_x)
  origin_y = float(trace.get("origin_y_m", 0.0))
  deck_half_y = float(trace.get("deck_half_y_m", 1.3))

  failures: list[str] = []
  arrays = (root_x, root_y, root_z, upright_z, vx, cmd_vx, upper_n, mode)
  if t_steps == 0 or any(len(a) != t_steps for a in arrays):
    raise ValueError("All trace arrays must be non-empty and equal length")
  if not all(np.isfinite(a).all() for a in (root_x, root_y, root_z, upright_z, vx, cmd_vx, upper_n)):
    failures.append("non_finite_trace")

  achieved_goal = bool(goal_mask.any())
  if not achieved_goal:
    failures.append(missing_goal_label)
  if (not check_upper_contact_from_handover) and bool((upper_n > max_upper_contact_n).any()):
    failures.append("upper_contact")
  if bool((np.abs(root_y - origin_y) > deck_half_y).any()):
    failures.append("corridor_exit")

  tilt_deg = np.degrees(np.arccos(np.clip(upright_z, -1.0, 1.0)))
  blend_indices = np.flatnonzero(mode >= MODE_BLENDING)
  skill0_indices = np.flatnonzero(mode == MODE_SKILL0_ACTIVE)

  handover_start_s: float | None = None
  handover_duration_s: float | None = None
  peak_handover_tilt_deg: float | None = None
  steady_duration_s: float = 0.0
  steady_vx_mae: float | None = None
  peak_steady_tilt_deg: float | None = None

  if len(blend_indices) == 0:
    failures.append("no_handover_triggered")
  elif len(skill0_indices) == 0:
    failures.append("handover_incomplete")
  else:
    h_start = int(blend_indices[0])
    h_end_candidates = skill0_indices[skill0_indices >= h_start]
    if len(h_end_candidates) == 0:
      failures.append("handover_incomplete")
    else:
      h_end = int(h_end_candidates[0])
      handover_start_s = float(h_start * dt)
      if max_recovery_time_s is not None and handover_start_s > float(max_recovery_time_s) + 1e-6:
        failures.append("recovery_too_slow")
      if check_upper_contact_from_handover and bool((upper_n[h_start:] > max_upper_contact_n).any()):
        failures.append("upper_contact")
      if not bool(goal_mask[h_start]):
        failures.append("premature_handover")
      handover_duration_s = float((h_end - h_start) * dt)
      if handover_duration_s > handover_window_s + 1e-6:
        failures.append("handover_window_exceeded")
      peak_handover_tilt_deg = float(np.max(tilt_deg[h_start : h_end + 1]))
      if peak_handover_tilt_deg > max_handover_tilt_deg:
        failures.append("handover_tilt_exceeded")

      req_steps = max(1, int(round(steady_tracking_s / dt)))
      post_len = t_steps - h_end
      if post_len < req_steps:
        steady_duration_s = float(post_len * dt)
        failures.append("insufficient_steady_horizon")
      else:
        sl = slice(h_end, h_end + req_steps)
        if not bool((mode[sl] == MODE_SKILL0_ACTIVE).all()):
          failures.append("mode_reverted_during_steady")
        if not bool(goal_mask[sl].all()):
          failures.append(lost_goal_label)
        steady_duration_s = float(req_steps * dt)
        peak_steady_tilt_deg = float(np.max(tilt_deg[sl]))
        if peak_steady_tilt_deg > max_steady_tilt_deg:
          failures.append("steady_tilt_exceeded")
        steady_vx_mae = float(np.mean(np.abs(vx[sl] - cmd_vx[sl])))
        if steady_vx_mae > max_steady_vx_mae:
          failures.append("steady_vx_mae_exceeded")

  return {
    "passed": len(failures) == 0,
    "failures": failures,
    "goal_achieved": achieved_goal,
    "handover_start_s": handover_start_s,
    "handover_duration_s": handover_duration_s,
    "peak_handover_tilt_deg": peak_handover_tilt_deg,
    "steady_duration_s": steady_duration_s,
    "steady_vx_mae": steady_vx_mae,
    "peak_steady_tilt_deg": peak_steady_tilt_deg,
  }


def evaluate_stage1_takeover_trace(
  trace: dict[str, Any],
  cfg: Stage1AcceptanceConfig | None = None,
) -> dict[str, Any]:
  """Verify one single-episode closed-loop Skill #1 -> Skill #0 handover rollout."""
  cfg = cfg or Stage1AcceptanceConfig()
  dt = float(trace.get("step_dt", cfg.step_dt))
  root_x = np.asarray(trace["root_x_m"], dtype=np.float64)
  root_z = np.asarray(trace["root_z_m"], dtype=np.float64)
  step_x = float(trace["step_x_m"])
  platform_h = float(trace["platform_height_m"])

  mounted_mask = (root_x >= step_x + cfg.mount_margin_x_m) & (
    root_z >= platform_h + cfg.min_mount_base_clearance_z
  )
  verdict = _evaluate_handover_and_steady(
    trace=trace,
    goal_mask=mounted_mask,
    missing_goal_label="never_mounted",
    lost_goal_label="lost_deck_during_steady",
    dt=dt,
    handover_window_s=cfg.handover_window_s,
    steady_tracking_s=cfg.steady_tracking_s,
    max_handover_tilt_deg=cfg.max_handover_tilt_deg,
    max_steady_tilt_deg=cfg.max_steady_tilt_deg,
    max_steady_vx_mae=cfg.max_steady_vx_mae,
    max_upper_contact_n=cfg.max_upper_contact_n,
    check_upper_contact_from_handover=True,
  )

  # Hardware-safety contact checks over the full episode: hip zero tolerance, torso/head light-moderate only.
  failures = list(verdict["failures"])
  for trace_key, out_key, limit_n, fail_label in (
    ("hip_contact_n", "peak_hip_contact_n", cfg.max_hip_contact_n, "hip_contact"),
    ("head_lidar_contact_n", "peak_head_lidar_contact_n", cfg.max_head_lidar_contact_n, "head_lidar_heavy_contact"),
    ("base_torso_contact_n", "peak_base_torso_contact_n", cfg.max_base_torso_contact_n, "base_torso_heavy_contact"),
    ("thigh_contact_n", "peak_thigh_contact_n", None, None),
  ):
    if trace_key in trace:
      arr = np.asarray(trace[trace_key], dtype=np.float64)
      peak_val = float(np.max(arr)) if len(arr) > 0 else 0.0
      verdict[out_key] = peak_val
      if limit_n is not None and fail_label is not None and peak_val > float(limit_n):
        failures.append(fail_label)

  if mounted_mask.any():
    mount_idx = int(np.flatnonzero(mounted_mask)[0])
    if "triggered" in trace:
      trig_hits = np.flatnonzero(np.asarray(trace["triggered"], dtype=bool))
      trig_idx = int(trig_hits[0]) if len(trig_hits) > 0 else 0
    else:
      trig_idx = 0
    verdict["climb_duration_s"] = float(max(0, mount_idx - trig_idx) * dt)
  else:
    verdict["climb_duration_s"] = None

  verdict["failures"] = failures
  verdict["passed"] = len(failures) == 0
  verdict["platform_height_m"] = platform_h
  verdict["mounted"] = verdict.pop("goal_achieved")
  return verdict


def evaluate_stage1_drop_trace(
  trace: dict[str, Any],
  cfg: Stage1DropAcceptanceConfig | None = None,
) -> dict[str, Any]:
  """Verify one single-episode closed-loop Skill #2 -> Skill #0 drop recovery rollout."""
  cfg = cfg or Stage1DropAcceptanceConfig()
  dt = float(trace.get("step_dt", cfg.step_dt))
  root_x = np.asarray(trace["root_x_m"], dtype=np.float64)
  root_z = np.asarray(trace["root_z_m"], dtype=np.float64)
  edge_x = float(trace["edge_x_m"])
  drop_h = float(trace["drop_height_m"])
  landing_z = float(trace.get("landing_z_m", 0.0))

  rel_z = root_z - landing_z
  landed_mask = (
    (root_x >= edge_x + cfg.landing_margin_x_m)
    & (rel_z >= cfg.min_landing_base_z_m)
    & (rel_z <= cfg.max_landing_base_z_m)
  )
  verdict = _evaluate_handover_and_steady(
    trace=trace,
    goal_mask=landed_mask,
    missing_goal_label="never_landed",
    lost_goal_label="lost_stability_during_steady",
    dt=dt,
    handover_window_s=cfg.handover_window_s,
    steady_tracking_s=cfg.steady_tracking_s,
    max_handover_tilt_deg=cfg.max_handover_tilt_deg,
    max_steady_tilt_deg=cfg.max_steady_tilt_deg,
    max_steady_vx_mae=cfg.max_steady_vx_mae,
    max_upper_contact_n=cfg.max_upper_contact_n,
  )
  verdict["drop_height_m"] = drop_h
  verdict["landed"] = verdict.pop("goal_achieved")
  return verdict


def evaluate_stage1_jump_trace(
  trace: dict[str, Any],
  cfg: Stage1JumpAcceptanceConfig | None = None,
) -> dict[str, Any]:
  """Verify one single-episode closed-loop Skill #3 -> Skill #0 jump rollout."""
  cfg = cfg or Stage1JumpAcceptanceConfig()
  dt = float(trace.get("step_dt", cfg.step_dt))
  root_x = np.asarray(trace["root_x_m"], dtype=np.float64)
  root_z = np.asarray(trace["root_z_m"], dtype=np.float64)
  gap_end_x = float(trace["gap_end_x_m"])
  gap_w = float(trace["gap_width_m"])
  landing_z = float(trace.get("landing_z_m", 0.0))

  rel_z = root_z - landing_z
  landed_mask = (
    (root_x >= gap_end_x + cfg.landing_margin_x_m)
    & (rel_z >= cfg.min_landing_base_z_m)
    & (rel_z <= cfg.max_landing_base_z_m)
  )
  verdict = _evaluate_handover_and_steady(
    trace=trace,
    goal_mask=landed_mask,
    missing_goal_label="never_landed",
    lost_goal_label="lost_stability_during_steady",
    dt=dt,
    handover_window_s=cfg.handover_window_s,
    steady_tracking_s=cfg.steady_tracking_s,
    max_handover_tilt_deg=cfg.max_handover_tilt_deg,
    max_steady_tilt_deg=cfg.max_steady_tilt_deg,
    max_steady_vx_mae=cfg.max_steady_vx_mae,
    max_upper_contact_n=cfg.max_upper_contact_n,
  )
  verdict["gap_width_m"] = gap_w
  verdict["landed"] = verdict.pop("goal_achieved")
  return verdict


def evaluate_stage1_crawl_trace(
  trace: dict[str, Any],
  cfg: Stage1CrawlAcceptanceConfig | None = None,
) -> dict[str, Any]:
  """Verify one single-episode closed-loop Skill #4 -> Skill #0 tunnel crawl rollout."""
  cfg = cfg or Stage1CrawlAcceptanceConfig()
  dt = float(trace.get("step_dt", cfg.step_dt))
  root_x = np.asarray(trace["root_x_m"], dtype=np.float64)
  root_z = np.asarray(trace["root_z_m"], dtype=np.float64)
  tunnel_end_x = float(trace["tunnel_end_x_m"])
  clearance_m = float(trace["clearance_m"])
  deck_z = float(trace.get("deck_z_m", 0.0))

  rel_z = root_z - deck_z
  exited_and_stood_mask = (
    (root_x >= tunnel_end_x + cfg.exit_margin_x_m)
    & (rel_z >= cfg.min_standup_base_z_m)
    & (rel_z <= cfg.max_standup_base_z_m)
  )
  verdict = _evaluate_handover_and_steady(
    trace=trace,
    goal_mask=exited_and_stood_mask,
    missing_goal_label="never_exited_and_stood",
    lost_goal_label="lost_standup_during_steady",
    dt=dt,
    handover_window_s=cfg.handover_window_s,
    steady_tracking_s=cfg.steady_tracking_s,
    max_handover_tilt_deg=cfg.max_handover_tilt_deg,
    max_steady_tilt_deg=cfg.max_steady_tilt_deg,
    max_steady_vx_mae=cfg.max_steady_vx_mae,
    max_upper_contact_n=cfg.max_upper_contact_n,
  )
  verdict["clearance_m"] = clearance_m
  verdict["exited_and_stood"] = verdict.pop("goal_achieved")
  return verdict


def evaluate_stage1_fall_recovery_trace(
  trace: dict[str, Any],
  cfg: Stage1FallRecoveryAcceptanceConfig | None = None,
) -> dict[str, Any]:
  """Verify one single-episode closed-loop Skill #5 -> Skill #0 self-righting rollout."""
  cfg = cfg or Stage1FallRecoveryAcceptanceConfig()
  dt = float(trace.get("step_dt", cfg.step_dt))
  root_z = np.asarray(trace["root_z_m"], dtype=np.float64)
  upright_z = np.asarray(trace["upright_z"], dtype=np.float64)
  init_roll_deg = float(trace["init_roll_deg"])
  deck_z = float(trace.get("deck_z_m", 0.0))

  rel_z = root_z - deck_z
  cos_max_tilt = math.cos(math.radians(cfg.max_handover_tilt_deg))
  upright_mask = (
    (upright_z >= cos_max_tilt)
    & (rel_z >= cfg.min_standup_base_z_m)
    & (rel_z <= cfg.max_standup_base_z_m)
  )
  verdict = _evaluate_handover_and_steady(
    trace=trace,
    goal_mask=upright_mask,
    missing_goal_label="never_stood_upright",
    lost_goal_label="lost_upright_during_steady",
    dt=dt,
    handover_window_s=cfg.handover_window_s,
    steady_tracking_s=cfg.steady_tracking_s,
    max_handover_tilt_deg=cfg.max_handover_tilt_deg,
    max_steady_tilt_deg=cfg.max_steady_tilt_deg,
    max_steady_vx_mae=cfg.max_steady_vx_mae,
    max_upper_contact_n=cfg.max_upper_contact_n,
    check_upper_contact_from_handover=True,
    max_recovery_time_s=cfg.max_recovery_time_s,
  )
  verdict["init_roll_deg"] = init_roll_deg
  verdict["stood_upright"] = verdict.pop("goal_achieved")
  verdict["recovery_time_s"] = verdict["handover_start_s"]
  return verdict


def _summarize_trials(
  results: list[dict[str, Any]],
  *,
  min_success_rate: float,
  height_key: str,
  unit_suffix: str = "m",
  decimals: int = 2,
) -> dict[str, Any]:
  total = len(results)
  passed_count = sum(1 for r in results if r.get("passed"))
  success_rate = float(passed_count / total) if total > 0 else 0.0

  failure_counts: dict[str, int] = {}
  by_height: dict[str, dict[str, Any]] = {}
  handover_durations: list[float] = []
  steady_vx_maes: list[float] = []
  handover_tilts: list[float] = []

  for r in results:
    h_key = f"{float(r[height_key]):.{int(decimals)}f}{unit_suffix}"
    bucket = by_height.setdefault(h_key, {"total": 0, "passed": 0, "success_rate": 0.0})
    bucket["total"] += 1
    if r.get("passed"):
      bucket["passed"] += 1
    for reason in r.get("failures", []):
      failure_counts[reason] = failure_counts.get(reason, 0) + 1
    if r.get("handover_duration_s") is not None:
      handover_durations.append(float(r["handover_duration_s"]))
    if r.get("steady_vx_mae") is not None:
      steady_vx_maes.append(float(r["steady_vx_mae"]))
    if r.get("peak_handover_tilt_deg") is not None:
      handover_tilts.append(float(r["peak_handover_tilt_deg"]))

  for bucket in by_height.values():
    bucket["success_rate"] = float(bucket["passed"] / bucket["total"]) if bucket["total"] > 0 else 0.0

  return {
    "total": total,
    "passed_count": passed_count,
    "success_rate": success_rate,
    "min_success_rate": min_success_rate,
    "passes_gate": bool(total > 0 and success_rate >= min_success_rate),
    "by_height": by_height,
    "failure_counts": failure_counts,
    "handover_duration_s_max": max(handover_durations) if handover_durations else None,
    "steady_vx_mae_mean": float(np.mean(steady_vx_maes)) if steady_vx_maes else None,
    "peak_handover_tilt_deg_max": max(handover_tilts) if handover_tilts else None,
  }


def summarize_stage1_trials(
  results: list[dict[str, Any]],
  cfg: Stage1AcceptanceConfig | None = None,
) -> dict[str, Any]:
  """Aggregate per-trial Stage I Skill #1 verdicts into an acceptance report."""
  cfg = cfg or Stage1AcceptanceConfig()
  summary = _summarize_trials(results, min_success_rate=cfg.min_success_rate, height_key="platform_height_m")
  contact_force_summary: dict[str, dict[str, float]] = {}
  for ckey in (
    "peak_hip_contact_n",
    "peak_head_lidar_contact_n",
    "peak_base_torso_contact_n",
    "peak_thigh_contact_n",
  ):
    vals = [float(r[ckey]) for r in results if r.get(ckey) is not None]
    if vals:
      arr = np.asarray(vals, dtype=np.float64)
      contact_force_summary[ckey] = {
        "max": float(np.max(arr)),
        "p95": float(np.percentile(arr, 95)),
        "mean": float(np.mean(arr)),
      }
  if contact_force_summary:
    summary["contact_force_summary"] = contact_force_summary
  climb_durs = [float(r["climb_duration_s"]) for r in results if r.get("climb_duration_s") is not None]
  if climb_durs:
    summary["climb_duration_s_mean"] = float(np.mean(climb_durs))
  return summary


def summarize_stage1_drop_trials(
  results: list[dict[str, Any]],
  cfg: Stage1DropAcceptanceConfig | None = None,
) -> dict[str, Any]:
  """Aggregate per-trial Stage I Skill #2 drop-recovery verdicts into an acceptance report."""
  cfg = cfg or Stage1DropAcceptanceConfig()
  return _summarize_trials(results, min_success_rate=cfg.min_success_rate, height_key="drop_height_m")


def summarize_stage1_jump_trials(
  results: list[dict[str, Any]],
  cfg: Stage1JumpAcceptanceConfig | None = None,
) -> dict[str, Any]:
  """Aggregate per-trial Stage I Skill #3 commanded-jump verdicts into an acceptance report."""
  cfg = cfg or Stage1JumpAcceptanceConfig()
  return _summarize_trials(results, min_success_rate=cfg.min_success_rate, height_key="gap_width_m")


def summarize_stage1_crawl_trials(
  results: list[dict[str, Any]],
  cfg: Stage1CrawlAcceptanceConfig | None = None,
) -> dict[str, Any]:
  """Aggregate per-trial Stage I Skill #4 tunnel-crawl verdicts into an acceptance report."""
  cfg = cfg or Stage1CrawlAcceptanceConfig()
  return _summarize_trials(results, min_success_rate=cfg.min_success_rate, height_key="clearance_m")


def summarize_stage1_fall_recovery_trials(
  results: list[dict[str, Any]],
  cfg: Stage1FallRecoveryAcceptanceConfig | None = None,
) -> dict[str, Any]:
  """Aggregate per-trial Stage I Skill #5 fall-recovery verdicts into an acceptance report."""
  cfg = cfg or Stage1FallRecoveryAcceptanceConfig()
  return _summarize_trials(
    results,
    min_success_rate=cfg.min_success_rate,
    height_key="init_roll_deg",
    unit_suffix="deg",
    decimals=1,
  )
