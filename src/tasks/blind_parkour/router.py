"""Pure-proprioceptive unified 6-skill parkour router & Stage II-A gauntlet evaluator."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import torch

from .takeover import _airborne_or_tilt_cue, _flat_settled_mask

SKILL_LOCO: int = 0
SKILL_CLIMB: int = 1
SKILL_DROP: int = 2
SKILL_JUMP: int = 3
SKILL_CRAWL: int = 4
SKILL_RECOVER: int = 5

NUM_SKILLS: int = 6

SKILL_NAMES: dict[int, str] = {
  SKILL_LOCO: "SKILL#0:LOCO",
  SKILL_CLIMB: "SKILL#1:CLIMB",
  SKILL_DROP: "SKILL#2:DROP",
  SKILL_JUMP: "SKILL#3:JUMP",
  SKILL_CRAWL: "SKILL#4:CRAWL",
  SKILL_RECOVER: "SKILL#5:RECOVER",
}


@dataclass(frozen=True)
class UnifiedRouterConfig:
  """Pure-proprioceptive transition, blend, and exit confirmation thresholds."""

  step_dt: float = 0.02
  handover_window_s: float = 0.20
  ballistic_entry_blend_s: float = 0.06
  reentry_cooldown_s: float = 0.60

  # Emergency fall preemption into Skill #5 (never fires during normal parkour).
  fall_trigger_max_upright_z: float = 0.55
  emergency_fall_max_upright_z: float = 0.18
  emergency_fall_confirm_steps: int = 6

  # Autonomous entry into Skill #1 (climb) from Skill #0 on forward wall stall.
  climb_entry_confirm_steps: int = 3
  climb_entry_min_cmd_vx: float = 0.35
  climb_entry_max_pred_vx: float = 0.28
  climb_entry_min_vel_err: float = 0.25
  climb_entry_min_step_protrusion: float = 0.20
  climb_entry_min_slope: float = 0.18
  climb_entry_min_pitch_deg: float = 8.0
  climb_bumper_stall_confirm_steps: int = 6
  climb_bumper_stall_max_pred_vx: float = 0.34

  # Autonomous entry into Skill #2 (drop) from Skill #0 on front/body unweighting & drop cue.
  drop_entry_confirm_steps: int = 1
  drop_entry_max_contacts: int = 2
  drop_entry_min_foot_height_scaled: float = 0.25
  drop_entry_min_nose_down_deg: float = 5.5
  drop_entry_min_guard_nose_down_deg: float = 3.0
  drop_entry_min_pred_vx: float = 0.45

  # Stage I exit-to-Skill-#0 confirmation parameters.
  climb_min_time_s: float = 1.0
  climb_confirm_steps: int = 5
  climb_confirm_max_tilt_deg: float = 15.0
  climb_arm_step_protrusion_min: float = 0.38
  climb_arm_slope_mag_min: float = 0.24
  climb_arm_pitch_deg_min: float = 10.0

  drop_min_time_s: float = 0.8
  drop_confirm_steps: int = 10
  drop_arm_foot_height_scaled_min: float = 0.45
  drop_arm_tilt_deg_min: float = 14.0

  jump_min_time_s: float = 0.6
  jump_confirm_steps: int = 10
  jump_arm_foot_height_scaled_min: float = 0.50
  jump_arm_tilt_deg_min: float = 12.0

  crawl_min_time_s: float = 0.6
  crawl_confirm_steps: int = 10

  recover_min_time_s: float = 0.5
  recover_confirm_steps: int = 10
  recover_arm_max_upright_z: float = 0.70

  confirm_max_tilt_deg: float = 10.0
  confirm_max_ang_vel_xy: float = 0.85
  confirm_min_loaded_feet: int = 2
  confirm_foot_contact_thresh: float = 0.5
  confirm_max_slope_abs: float = 0.25
  confirm_max_step_protrusion: float = 0.35
  confirm_min_knee_height_scaled: float = 0.33


@dataclass(frozen=True)
class Stage2AGauntletAcceptanceConfig:
  """End-to-end verification criteria for Stage II-A 6-skill chained parkour gauntlet."""

  courses: tuple[str, ...] = ("easy", "hard")
  milestone_margin_x_m: float = 0.35
  min_plat_clearance_z_m: float = 0.18
  min_drop_base_z_m: float = 0.16
  max_drop_base_z_m: float = 0.48
  min_gap_land_base_z_m: float = 0.18
  min_crawl_standup_z_m: float = 0.24
  max_crawl_standup_z_m: float = 0.44
  min_recover_base_z_m: float = 0.24
  max_recover_base_z_m: float = 0.44
  max_handover_tilt_deg: float = 22.0
  handover_window_s: float = 0.20
  steady_tracking_s: float = 3.0
  min_success_rate: float = 0.95
  max_steady_tilt_deg: float = 15.0
  max_steady_vx_mae: float = 0.12
  max_upper_contact_n: float = 1.0
  step_dt: float = 0.02


def prepare_expert_actor_hist(
  actor_hist: torch.Tensor,
  *,
  skill_id: int,
  jump_cmd_hist: torch.Tensor | None = None,
  crawl_cmd_hist: torch.Tensor | None = None,
) -> torch.Tensor:
  """Return `[B, H, 47]` formatted with the target expert's native `command[:, 1]` history."""
  if skill_id in (SKILL_LOCO, SKILL_CLIMB, SKILL_DROP, SKILL_RECOVER):
    return actor_hist
  out = actor_hist.clone()
  if skill_id == SKILL_JUMP:
    if jump_cmd_hist is not None:
      out[:, :, 7] = jump_cmd_hist
    else:
      out[:, :, 7] = 0.0
    return out
  if skill_id == SKILL_CRAWL:
    if crawl_cmd_hist is not None:
      out[:, :, 7] = crawl_cmd_hist
    else:
      out[:, :, 7] = 0.0
    return out
  raise ValueError(f"Unsupported skill_id: {skill_id}")


class UnifiedBlindParkourRouter:
  """100% pure-proprioceptive state machine routing `#0 LOCO <-> {#1..#5}` with `<= 0.20 s` blends."""

  def __init__(
    self,
    num_envs: int,
    *,
    history_length: int = 24,
    device: torch.device | str = "cpu",
    cfg: UnifiedRouterConfig | None = None,
  ) -> None:
    if num_envs <= 0:
      raise ValueError(f"num_envs must be positive, got {num_envs}")
    self.num_envs = int(num_envs)
    self.history_length = int(history_length)
    self.device = torch.device(device)
    self.cfg = cfg or UnifiedRouterConfig()
    self._blend_steps = max(1, int(round(self.cfg.handover_window_s / self.cfg.step_dt)))
    self._ballistic_entry_blend_steps = max(
      1, int(round(self.cfg.ballistic_entry_blend_s / self.cfg.step_dt))
    )
    self._cooldown_max_steps = max(1, int(round(self.cfg.reentry_cooldown_s / self.cfg.step_dt)))

    self.initialized = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
    self.active_skill = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
    self.prev_skill = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
    self.blending = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
    self.blend_step_counter = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
    self.blend_total_steps = torch.full(
      (self.num_envs,), self._blend_steps, device=self.device, dtype=torch.long
    )
    self.blend_alpha = torch.ones(self.num_envs, device=self.device, dtype=torch.float32)

    self.step_count = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
    self.skill_steps = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
    self.confirm_streak = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
    self.climb_stall_streak = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
    self.climb_bumper_streak = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
    self.drop_cue_streak = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
    self.fall_streak = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
    self.cooldown_steps = torch.zeros((self.num_envs, NUM_SKILLS), device=self.device, dtype=torch.long)

    self.climb_event_seen = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
    self.drop_event_seen = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
    self.jump_event_seen = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
    self.crouch_seen = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
    self.fall_event_seen = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)

    self.cmd_hist_jump = torch.zeros((self.num_envs, self.history_length), device=self.device)
    self.cmd_hist_crawl = torch.zeros((self.num_envs, self.history_length), device=self.device)

  def reset(self, env_ids: torch.Tensor | None = None) -> None:
    idx = slice(None) if env_ids is None else env_ids
    if env_ids is not None and len(env_ids) == 0:
      return
    self.initialized[idx] = False
    self.active_skill[idx] = SKILL_LOCO
    self.prev_skill[idx] = SKILL_LOCO
    self.blending[idx] = False
    self.blend_step_counter[idx] = 0
    self.blend_total_steps[idx] = self._blend_steps
    self.blend_alpha[idx] = 1.0
    self.step_count[idx] = 0
    self.skill_steps[idx] = 0
    self.confirm_streak[idx] = 0
    self.climb_stall_streak[idx] = 0
    self.climb_bumper_streak[idx] = 0
    self.drop_cue_streak[idx] = 0
    self.fall_streak[idx] = 0
    self.cooldown_steps[idx] = 0
    self.climb_event_seen[idx] = False
    self.drop_event_seen[idx] = False
    self.jump_event_seen[idx] = False
    self.crouch_seen[idx] = False
    self.fall_event_seen[idx] = False
    self.cmd_hist_jump[idx] = 0.0
    self.cmd_hist_crawl[idx] = 0.0

  def push_command_channels(
    self,
    *,
    jump_active: torch.Tensor,
    jump_gap_width_m: torch.Tensor,
    crawl_active: torch.Tensor,
    crawl_crouch_depth_m: torch.Tensor,
  ) -> None:
    """Shift per-step discrete jump and crawl `command[:, 1]` channels into rolling 24-frame histories."""
    j_val = torch.where(jump_active.bool(), jump_gap_width_m.float(), torch.zeros_like(jump_gap_width_m))
    c_val = torch.where(crawl_active.bool(), crawl_crouch_depth_m.float(), torch.zeros_like(crawl_crouch_depth_m))
    self.cmd_hist_jump = torch.cat([self.cmd_hist_jump[:, 1:], j_val.unsqueeze(-1)], dim=1)
    self.cmd_hist_crawl = torch.cat([self.cmd_hist_crawl[:, 1:], c_val.unsqueeze(-1)], dim=1)

  def _start_transition(self, mask: torch.Tensor, target_skill: int) -> None:
    if not mask.any():
      return
    self.prev_skill[mask] = self.active_skill[mask]
    self.active_skill[mask] = int(target_skill)
    self.blending[mask] = True
    self.blend_total_steps[mask] = (
      self._ballistic_entry_blend_steps
      if int(target_skill) in (SKILL_DROP, SKILL_JUMP)
      else self._blend_steps
    )
    if int(target_skill) in (SKILL_DROP, SKILL_JUMP):
      # Start ballistic drop/jump blend immediately on trigger frame (1/3 -> 2/3 -> 1.0 in 0.06 s).
      self.blend_step_counter[mask] = 1
      self.blend_alpha[mask] = min(
        1.0, 1.0 / float(max(1, int(self._ballistic_entry_blend_steps)))
      )
    else:
      self.blend_step_counter[mask] = 0
      self.blend_alpha[mask] = 0.0
    self.skill_steps[mask] = 0
    self.confirm_streak[mask] = 0
    self.climb_stall_streak[mask] = 0
    self.climb_bumper_streak[mask] = 0
    self.drop_cue_streak[mask] = 0
    self.fall_streak[mask] = 0
    if target_skill == SKILL_CLIMB:
      self.climb_event_seen[mask] = False
    elif target_skill == SKILL_DROP:
      self.drop_event_seen[mask] = False
    elif target_skill == SKILL_JUMP:
      self.jump_event_seen[mask] = False
    elif target_skill == SKILL_CRAWL:
      self.crouch_seen[mask] = False
    elif target_skill == SKILL_RECOVER:
      self.fall_event_seen[mask] = True

  def _exit_to_loco(self, mask: torch.Tensor) -> None:
    if not mask.any():
      return
    exited = self.active_skill[mask]
    rows = mask.nonzero(as_tuple=False).squeeze(-1)
    self.cooldown_steps[rows, exited] = self._cooldown_max_steps
    self._start_transition(mask, SKILL_LOCO)

  def step(
    self,
    *,
    projected_gravity_b: torch.Tensor,
    base_ang_vel_b: torch.Tensor,
    cmd_vx: torch.Tensor,
    pred_vel_b: torch.Tensor,
    pred_aux_state: torch.Tensor,
    jump_trigger_active: torch.Tensor,
    crawl_trigger_active: torch.Tensor,
    actions_by_skill: torch.Tensor,
  ) -> torch.Tensor:
    """Advance router transitions and return blended control action ``[B, 12]``.

    Args:
      actions_by_skill: Tensor ``[B, 6, 12]`` holding each skill's proposed action.
    """
    cfg = self.cfg
    upright_z = -projected_gravity_b[:, 2]
    # Body +X forward, +Z up: gravity (0, 0, -1) has gx > 0 on nose-down pitch and gx < 0 on nose-up pitch.
    nose_down_deg = torch.rad2deg(
      torch.atan2(projected_gravity_b[:, 0], torch.clamp(-projected_gravity_b[:, 2], min=1e-4))
    )
    nose_up_deg = -nose_down_deg
    tilt_deg = torch.rad2deg(torch.acos(torch.clamp(upright_z, -1.0, 1.0)))

    # On initial step (step_count == 0), enter Skill #5 directly if spawned fallen.
    was_initialized = self.initialized.clone()
    init_fall = (~was_initialized) & (upright_z <= cfg.fall_trigger_max_upright_z)
    if init_fall.any():
      self.active_skill[init_fall] = SKILL_RECOVER
      self.prev_skill[init_fall] = SKILL_RECOVER
      self.blending[init_fall] = False
      self.blend_alpha[init_fall] = 1.0
      self.fall_event_seen[init_fall] = True
    self.initialized[:] = True

    # Decrement reentry cooldowns.
    self.cooldown_steps = torch.clamp(self.cooldown_steps - 1, min=0)

    # 1) Advance ongoing blends; freeze skill transitions until blend completes (except hard fall preemption).
    in_blend = self.blending
    if in_blend.any():
      self.blend_step_counter[in_blend] += 1
      self.blend_alpha[in_blend] = torch.clamp(
        self.blend_step_counter[in_blend].float()
        / self.blend_total_steps[in_blend].float().clamp(min=1.0),
        0.0,
        1.0,
      )
      done_blend = in_blend & (self.blend_step_counter >= self.blend_total_steps)
      if done_blend.any():
        self.blending[done_blend] = False
        self.blend_alpha[done_blend] = 1.0
        self.skill_steps[done_blend] = 0
        self.confirm_streak[done_blend] = 0

    # Emergency fall preemption into Skill #5 from any other active skill (sustained post-init capsize).
    capsize_now = (
      was_initialized
      & (upright_z <= cfg.emergency_fall_max_upright_z)
      & (self.active_skill != SKILL_RECOVER)
    )
    self.fall_streak = torch.where(
      capsize_now,
      self.fall_streak + 1,
      torch.zeros_like(self.fall_streak),
    )
    fallen_now = self.fall_streak >= cfg.emergency_fall_confirm_steps
    if fallen_now.any():
      self._start_transition(fallen_now, SKILL_RECOVER)

    steady = ~self.blending
    self.skill_steps[steady] += 1

    pred_contacts = (pred_aux_state[:, 0:4] >= cfg.confirm_foot_contact_thresh).sum(dim=-1)
    foot_height_max = torch.max(pred_aux_state[:, 4:8], dim=-1).values
    knee_height_scaled = pred_aux_state[:, 8:12].mean(dim=-1)
    slope_fwd = torch.abs(pred_aux_state[:, 12])
    slope_lat = torch.abs(pred_aux_state[:, 13])
    step_protrusion = pred_aux_state[:, 15]

    settled_10, _, _ = _flat_settled_mask(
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
    settled_climb, _, _ = _flat_settled_mask(
      projected_gravity_b=projected_gravity_b,
      base_ang_vel_b=base_ang_vel_b,
      pred_aux_state=pred_aux_state,
      foot_contact_thresh=cfg.confirm_foot_contact_thresh,
      max_tilt_deg=cfg.climb_confirm_max_tilt_deg,
      max_ang_vel_xy=cfg.confirm_max_ang_vel_xy,
      min_loaded_feet=cfg.confirm_min_loaded_feet,
      max_slope_abs=cfg.confirm_max_slope_abs,
      max_step_protrusion=cfg.confirm_max_step_protrusion,
    )

    # 2) Transitions OUT of SKILL_LOCO (#0).
    in_loco = steady & (self.active_skill == SKILL_LOCO)
    if in_loco.any():
      jump_trig = in_loco & jump_trigger_active & (self.cooldown_steps[:, SKILL_JUMP] == 0)
      crawl_trig = (
        in_loco & (~jump_trig) & crawl_trigger_active & (self.cooldown_steps[:, SKILL_CRAWL] == 0)
      )

      pred_vx = pred_vel_b[:, 0]
      stall_cue = (
        (cmd_vx >= cfg.climb_entry_min_cmd_vx)
        & (pred_vx <= cfg.climb_bumper_stall_max_pred_vx)
        & (
          (pred_vx <= cfg.climb_entry_max_pred_vx)
          | ((cmd_vx - pred_vx) >= cfg.climb_entry_min_vel_err)
        )
      )
      terrain_wall_cue = (
        (step_protrusion >= cfg.climb_entry_min_step_protrusion)
        | (slope_fwd >= cfg.climb_entry_min_slope)
        | (nose_up_deg >= cfg.climb_entry_min_pitch_deg)
      )
      climb_eligible = in_loco & (~jump_trigger_active) & (~crawl_trigger_active)
      self.climb_stall_streak = torch.where(
        climb_eligible & stall_cue & terrain_wall_cue,
        self.climb_stall_streak + 1,
        torch.where(in_loco, torch.zeros_like(self.climb_stall_streak), self.climb_stall_streak),
      )
      bumper_stall_cue = (
        (cmd_vx >= cfg.climb_entry_min_cmd_vx) & (pred_vx <= cfg.climb_bumper_stall_max_pred_vx)
      )
      self.climb_bumper_streak = torch.where(
        climb_eligible & bumper_stall_cue,
        self.climb_bumper_streak + 1,
        torch.where(in_loco, torch.zeros_like(self.climb_bumper_streak), self.climb_bumper_streak),
      )

      drop_cue = (
        (~stall_cue)
        & (pred_vx >= cfg.drop_entry_min_pred_vx)
        & (nose_down_deg >= cfg.drop_entry_min_guard_nose_down_deg)
        & (pred_contacts <= cfg.drop_entry_max_contacts)
        & (
          (foot_height_max >= cfg.drop_entry_min_foot_height_scaled)
          | (nose_down_deg >= cfg.drop_entry_min_nose_down_deg)
        )
      )
      self.drop_cue_streak = torch.where(
        in_loco & (~jump_trigger_active) & (~crawl_trigger_active) & drop_cue,
        self.drop_cue_streak + 1,
        torch.where(in_loco, torch.zeros_like(self.drop_cue_streak), self.drop_cue_streak),
      )

      drop_trig = (
        in_loco
        & (~jump_trig)
        & (~crawl_trig)
        & (self.cooldown_steps[:, SKILL_DROP] == 0)
        & (self.drop_cue_streak >= cfg.drop_entry_confirm_steps)
      )
      climb_trig = (
        in_loco
        & (~jump_trig)
        & (~crawl_trig)
        & (~drop_trig)
        & (self.cooldown_steps[:, SKILL_CLIMB] == 0)
        & (
          (self.climb_stall_streak >= cfg.climb_entry_confirm_steps)
          | (self.climb_bumper_streak >= cfg.climb_bumper_stall_confirm_steps)
        )
      )

      self._start_transition(jump_trig, SKILL_JUMP)
      self._start_transition(crawl_trig, SKILL_CRAWL)
      self._start_transition(drop_trig, SKILL_DROP)
      self._start_transition(climb_trig, SKILL_CLIMB)
    else:
      self.climb_stall_streak[~in_loco] = 0
      self.climb_bumper_streak[~in_loco] = 0
      self.drop_cue_streak[~in_loco] = 0

    # 3) Transitions OUT of active skills (#1..#5) -> SKILL_LOCO (#0).
    skill_t = self.skill_steps.float() * cfg.step_dt

    # Skill #1 Climb -> Skill #0
    in_climb = steady & (self.active_skill == SKILL_CLIMB)
    if in_climb.any():
      saw_climb = (
        (step_protrusion >= cfg.climb_arm_step_protrusion_min)
        | (slope_fwd >= cfg.climb_arm_slope_mag_min)
        | (slope_lat >= cfg.climb_arm_slope_mag_min)
        | (torch.abs(nose_up_deg) >= cfg.climb_arm_pitch_deg_min)
      )
      self.climb_event_seen |= in_climb & saw_climb
      elig = in_climb & (skill_t >= cfg.climb_min_time_s) & self.climb_event_seen
      self.confirm_streak = torch.where(
        elig & settled_climb,
        self.confirm_streak + 1,
        torch.where(in_climb, torch.zeros_like(self.confirm_streak), self.confirm_streak),
      )
      self._exit_to_loco(elig & (self.confirm_streak >= cfg.climb_confirm_steps))

    # Skill #2 Drop -> Skill #0
    in_drop = steady & (self.active_skill == SKILL_DROP)
    if in_drop.any():
      saw_drop = _airborne_or_tilt_cue(
        projected_gravity_b=projected_gravity_b,
        pred_aux_state=pred_aux_state,
        pred_contacts=pred_contacts,
        max_loaded_feet=-1,
        foot_height_scaled_min=cfg.drop_arm_foot_height_scaled_min,
        tilt_deg_min=cfg.drop_arm_tilt_deg_min,
      )
      self.drop_event_seen |= in_drop & saw_drop
      elig = in_drop & (skill_t >= cfg.drop_min_time_s) & self.drop_event_seen
      self.confirm_streak = torch.where(
        elig & settled_10,
        self.confirm_streak + 1,
        torch.where(in_drop, torch.zeros_like(self.confirm_streak), self.confirm_streak),
      )
      self._exit_to_loco(elig & (self.confirm_streak >= cfg.drop_confirm_steps))

    # Skill #3 Jump -> Skill #0
    in_jump = steady & (self.active_skill == SKILL_JUMP)
    if in_jump.any():
      saw_jump = _airborne_or_tilt_cue(
        projected_gravity_b=projected_gravity_b,
        pred_aux_state=pred_aux_state,
        pred_contacts=pred_contacts,
        max_loaded_feet=-1,
        foot_height_scaled_min=cfg.jump_arm_foot_height_scaled_min,
        tilt_deg_min=cfg.jump_arm_tilt_deg_min,
      )
      self.jump_event_seen |= in_jump & (jump_trigger_active | saw_jump)
      elig = in_jump & (~jump_trigger_active) & (skill_t >= cfg.jump_min_time_s) & self.jump_event_seen
      self.confirm_streak = torch.where(
        elig & settled_10,
        self.confirm_streak + 1,
        torch.where(in_jump, torch.zeros_like(self.confirm_streak), self.confirm_streak),
      )
      self._exit_to_loco(elig & (self.confirm_streak >= cfg.jump_confirm_steps))

    # Skill #4 Crawl -> Skill #0
    in_crawl = steady & (self.active_skill == SKILL_CRAWL)
    if in_crawl.any():
      self.crouch_seen |= in_crawl & (
        crawl_trigger_active | (knee_height_scaled < cfg.confirm_min_knee_height_scaled)
      )
      stood_crawl = settled_10 & (knee_height_scaled >= cfg.confirm_min_knee_height_scaled)
      elig = in_crawl & self.crouch_seen & (~crawl_trigger_active) & (skill_t >= cfg.crawl_min_time_s)
      self.confirm_streak = torch.where(
        elig & stood_crawl,
        self.confirm_streak + 1,
        torch.where(in_crawl, torch.zeros_like(self.confirm_streak), self.confirm_streak),
      )
      self._exit_to_loco(elig & (self.confirm_streak >= cfg.crawl_confirm_steps))

    # Skill #5 Recover -> Skill #0
    in_recover = steady & (self.active_skill == SKILL_RECOVER)
    if in_recover.any():
      self.fall_event_seen |= in_recover & (upright_z <= cfg.recover_arm_max_upright_z)
      stood_rec = settled_10 & (knee_height_scaled >= cfg.confirm_min_knee_height_scaled)
      elig = in_recover & self.fall_event_seen & (skill_t >= cfg.recover_min_time_s)
      self.confirm_streak = torch.where(
        elig & stood_rec,
        self.confirm_streak + 1,
        torch.where(in_recover, torch.zeros_like(self.confirm_streak), self.confirm_streak),
      )
      self._exit_to_loco(elig & (self.confirm_streak >= cfg.recover_confirm_steps))

    # 4) Compute blended action from `actions_by_skill [B, 6, 12]`.
    batch_idx = torch.arange(self.num_envs, device=self.device)
    a_curr = actions_by_skill[batch_idx, self.active_skill]
    a_prev = actions_by_skill[batch_idx, self.prev_skill]
    alpha = torch.where(self.blending, self.blend_alpha, torch.ones_like(self.blend_alpha)).unsqueeze(-1)
    blended = (1.0 - alpha) * a_prev + alpha * a_curr
    self.step_count += 1
    return blended


def evaluate_stage2a_gauntlet_trace(
  trace: dict[str, Any],
  cfg: Stage2AGauntletAcceptanceConfig | None = None,
) -> dict[str, Any]:
  """Evaluate one complete 6-skill chained parkour episode against Stage II-A milestones."""
  cfg = cfg or Stage2AGauntletAcceptanceConfig()
  dt = float(trace.get("step_dt", cfg.step_dt))

  root_x = np.asarray(trace["root_x_m"], dtype=np.float64)
  root_y = np.asarray(trace["root_y_m"], dtype=np.float64)
  root_z = np.asarray(trace["root_z_m"], dtype=np.float64)
  upright_z = np.asarray(trace["upright_z"], dtype=np.float64)
  vx = np.asarray(trace["vx_mps"], dtype=np.float64)
  cmd_vx = np.asarray(trace["cmd_vx_mps"], dtype=np.float64)
  upper_n = np.asarray(trace["upper_contact_n"], dtype=np.float64)
  skill_id = np.asarray(trace["skill_id"], dtype=np.int64)
  blending = np.asarray(trace["blending"], dtype=bool)

  t_steps = len(root_x)
  arrays = (root_x, root_y, root_z, upright_z, vx, cmd_vx, upper_n, skill_id, blending)
  if t_steps == 0 or any(len(a) != t_steps for a in arrays):
    raise ValueError("All trace arrays must be non-empty and equal length")

  failures: list[str] = []
  if not all(np.isfinite(a).all() for a in (root_x, root_y, root_z, upright_z, vx, cmd_vx, upper_n)):
    failures.append("non_finite_trace")

  origin_y = float(trace["origin_y_m"])
  corridor_half_y = float(trace["corridor_half_y_m"])
  plat_x = float(trace["plat_x_m"])
  plat_z = float(trace["plat_z_m"])
  drop_x = float(trace["drop_x_m"])
  lower_z = float(trace["lower_z_m"])
  gap_end_x = float(trace["gap_end_x_m"])
  tunnel_end_x = float(trace["tunnel_end_x_m"])
  margin = float(cfg.milestone_margin_x_m)

  if bool((np.abs(root_y - origin_y) > corridor_half_y).any()):
    failures.append("corridor_exit")

  tilt_deg = np.degrees(np.arccos(np.clip(upright_z, -1.0, 1.0)))
  cos_stand = math.cos(math.radians(cfg.max_handover_tilt_deg))

  rec_mask = (
    (root_x < plat_x)
    & (upright_z >= cos_stand)
    & (root_z >= cfg.min_recover_base_z_m)
    & (root_z <= cfg.max_recover_base_z_m)
  )
  climb_mask = (root_x >= plat_x + margin) & (root_z >= plat_z + cfg.min_plat_clearance_z_m)
  drop_mask = (
    (root_x >= drop_x + margin)
    & (root_z >= lower_z + cfg.min_drop_base_z_m)
    & (root_z <= lower_z + cfg.max_drop_base_z_m)
  )
  gap_mask = (root_x >= gap_end_x + margin) & (root_z >= lower_z + cfg.min_gap_land_base_z_m)
  crawl_mask = (
    (root_x >= tunnel_end_x + margin)
    & (root_z >= lower_z + cfg.min_crawl_standup_z_m)
    & (root_z <= lower_z + cfg.max_crawl_standup_z_m)
  )

  def _first_idx(mask: np.ndarray, min_idx: int = 0) -> int | None:
    hits = np.flatnonzero(mask & (np.arange(t_steps) >= min_idx))
    return int(hits[0]) if len(hits) > 0 else None

  i_rec = _first_idx(rec_mask, 0)
  i_climb = _first_idx(climb_mask, i_rec if i_rec is not None else 0)
  i_drop = _first_idx(drop_mask, i_climb if i_climb is not None else 0)
  i_gap = _first_idx(gap_mask, i_drop if i_drop is not None else 0)
  i_crawl = _first_idx(crawl_mask, i_gap if i_gap is not None else 0)

  if i_rec is None:
    failures.append("failed_initial_recovery")
  if i_climb is None:
    failures.append("failed_platform_climb")
  if i_drop is None:
    failures.append("failed_drop_recovery")
  if i_gap is None:
    failures.append("failed_gap_jump")
  if i_crawl is None:
    failures.append("failed_tunnel_crawl")

  steady_vx_mae: float | None = None
  peak_steady_tilt_deg: float | None = None
  steady_duration_s = 0.0

  if i_crawl is not None:
    loco_after = np.flatnonzero(
      (np.arange(t_steps) >= i_crawl) & (skill_id == SKILL_LOCO) & (~blending)
    )
    if len(loco_after) == 0:
      failures.append("no_final_skill0_handover")
    else:
      h_end = int(loco_after[0])
      req_steps = max(1, int(round(cfg.steady_tracking_s / dt)))
      post_len = t_steps - h_end
      if post_len < req_steps:
        steady_duration_s = float(post_len * dt)
        failures.append("insufficient_final_steady_horizon")
      else:
        sl = slice(h_end, h_end + req_steps)
        steady_duration_s = float(req_steps * dt)
        if not bool(((skill_id[sl] == SKILL_LOCO) & (~blending[sl])).all()):
          failures.append("mode_reverted_during_final_steady")
        if bool((upper_n[sl] > cfg.max_upper_contact_n).any()):
          failures.append("upper_contact_during_final_steady")
        peak_steady_tilt_deg = float(np.max(tilt_deg[sl]))
        if peak_steady_tilt_deg > cfg.max_steady_tilt_deg:
          failures.append("steady_tilt_exceeded")
        steady_vx_mae = float(np.mean(np.abs(vx[sl] - cmd_vx[sl])))
        if steady_vx_mae > cfg.max_steady_vx_mae:
          failures.append("steady_vx_mae_exceeded")

  return {
    "course": str(trace["course"]),
    "init_roll_deg": float(trace["init_roll_deg"]),
    "passed": len(failures) == 0,
    "failures": failures,
    "recovered_upright": i_rec is not None,
    "climbed_platform": i_climb is not None,
    "dropped_to_lower": i_drop is not None,
    "cleared_gap": i_gap is not None,
    "crawled_and_stood": i_crawl is not None,
    "recovery_time_s": float(i_rec * dt) if i_rec is not None else None,
    "climb_time_s": float(i_climb * dt) if i_climb is not None else None,
    "drop_time_s": float(i_drop * dt) if i_drop is not None else None,
    "gap_time_s": float(i_gap * dt) if i_gap is not None else None,
    "crawl_exit_time_s": float(i_crawl * dt) if i_crawl is not None else None,
    "total_time_s": float(t_steps * dt),
    "steady_duration_s": steady_duration_s,
    "steady_vx_mae": steady_vx_mae,
    "peak_steady_tilt_deg": peak_steady_tilt_deg,
  }


def summarize_stage2a_gauntlet_trials(
  results: list[dict[str, Any]],
  cfg: Stage2AGauntletAcceptanceConfig | None = None,
) -> dict[str, Any]:
  """Aggregate per-trial Stage II-A chained parkour verdicts."""
  cfg = cfg or Stage2AGauntletAcceptanceConfig()
  total = len(results)
  passed_count = sum(1 for r in results if r.get("passed"))
  success_rate = float(passed_count / total) if total > 0 else 0.0

  failure_counts: dict[str, int] = {}
  by_course: dict[str, dict[str, Any]] = {}
  milestone_counts = {
    k: sum(1 for r in results if r.get(k))
    for k in ("recovered_upright", "climbed_platform", "dropped_to_lower", "cleared_gap", "crawled_and_stood")
  }
  vx_maes = [float(r["steady_vx_mae"]) for r in results if r.get("steady_vx_mae") is not None]

  for r in results:
    c_key = str(r["course"])
    bucket = by_course.setdefault(c_key, {"total": 0, "passed": 0, "success_rate": 0.0})
    bucket["total"] += 1
    if r.get("passed"):
      bucket["passed"] += 1
    for reason in r.get("failures", []):
      failure_counts[reason] = failure_counts.get(reason, 0) + 1

  for bucket in by_course.values():
    bucket["success_rate"] = float(bucket["passed"] / bucket["total"]) if bucket["total"] > 0 else 0.0

  return {
    "total": total,
    "passed_count": passed_count,
    "success_rate": success_rate,
    "min_success_rate": cfg.min_success_rate,
    "passes_gate": bool(total > 0 and success_rate >= cfg.min_success_rate),
    "by_course": by_course,
    "milestone_counts": milestone_counts,
    "failure_counts": failure_counts,
    "steady_vx_mae_mean": float(np.mean(vx_maes)) if vx_maes else None,
  }
