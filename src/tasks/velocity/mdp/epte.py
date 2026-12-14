"""Simulator-independent, explicitly defined episode percentage tracking error.

EPTE-SP is an evaluation/course score, not an extra PPO reward. Values here are
fractions (1 == 100%). The zero-command scales and per-step cap are our explicit
local convention, not a claim that the paper specified every edge case.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math



@dataclass(frozen=True)
class EpteConfig:
  zero_linear_scale: float = 0.2
  zero_yaw_scale: float = 0.2
  version: str = "go2-epte-sp-v1"

  def __post_init__(self):
    if any(not math.isfinite(x) or x <= 0 for x in
           (self.zero_linear_scale, self.zero_yaw_scale)):
      raise ValueError("EPTE zero-command scales must be finite and positive")
    if self.version != "go2-epte-sp-v1":
      raise ValueError("Unsupported EPTE definition")

  def contract(self):
    return {**asdict(self), "frame": "body", "step_error_cap": 1.0,
            "joint_weights": [0.5, 0.5], "failure_frame": "maximum_error",
            "failure_tail": "maximum_error", "administrative_reset": "excluded"}

  def sha256(self):
    return hashlib.sha256(json.dumps(self.contract(), sort_keys=True).encode()).hexdigest()


def tracking_errors(linear_velocity, yaw_velocity, command, cfg: EpteConfig = EpteConfig()):
  """Return absolute, uncapped relative, and capped errors, each shaped [N, 2]."""
  import torch

  if linear_velocity.ndim != 2 or linear_velocity.shape[-1] != 2:
    raise ValueError("linear_velocity must be [N, 2]")
  if command.shape != (linear_velocity.shape[0], 3) or yaw_velocity.shape != command.shape[:1]:
    raise ValueError("command must be [N, 3] and yaw_velocity [N]")
  raw = torch.stack(((linear_velocity - command[:, :2]).norm(dim=-1),
                     (yaw_velocity - command[:, 2]).abs()), dim=-1)
  magnitude = torch.stack((command[:, :2].norm(dim=-1), command[:, 2].abs()), dim=-1)
  zero_scale = magnitude.new_tensor((cfg.zero_linear_scale, cfg.zero_yaw_scale))
  relative = raw / torch.where(magnitude > 0, magnitude, zero_scale)
  return raw, relative, relative.clamp(max=1.0)


class EpteAccumulator:
  """Full physical episodes, independent from PPO rollout boundaries.

  Call update after termination/reward and before auto-reset. Failed frames do
  not enter valid sums. Call finish only on actual terminal/timeout episodes;
  clear (not finish) on administrative resets. No host synchronization per step.
  """
  def __init__(self, num_envs, planned_steps, device="cpu", cfg=EpteConfig()):
    import torch

    if planned_steps <= 0 or int(planned_steps) != planned_steps or num_envs <= 0:
      raise ValueError("Positive integer episode length and environment count required")
    self.planned_steps, self.cfg = int(planned_steps), cfg
    self.elapsed = torch.zeros(num_envs, dtype=torch.long, device=device)
    self.valid_steps = torch.zeros_like(self.elapsed)
    self.error_sum = torch.zeros(num_envs, 2, dtype=torch.float64, device=device)
    self.raw_sum = torch.zeros_like(self.error_sum)
    self.relative_sum = torch.zeros_like(self.error_sum)
    self.episode_return = torch.zeros(num_envs, dtype=torch.float64, device=device)
    self.invalid = torch.zeros(num_envs, dtype=torch.bool, device=device)
    self.active = torch.zeros_like(self.invalid)

  def clear(self, ids, *, activate=True):
    for buf in (self.elapsed, self.valid_steps, self.error_sum, self.raw_sum,
                self.relative_sum, self.episode_return, self.invalid):
      buf[ids] = 0
    self.active[ids] = activate

  def update(self, linear_velocity, yaw_velocity, command, failed, rewards=None, *, mask=None):
    import torch

    raw, relative, capped = tracking_errors(linear_velocity, yaw_velocity, command, self.cfg)
    active = self.active if mask is None else self.active & mask
    valid = active & ~failed
    finite = torch.isfinite(raw).all(-1) & torch.isfinite(relative).all(-1)
    if rewards is not None:
      finite &= torch.isfinite(rewards)
      self.episode_return += torch.where(active, rewards, 0).double()
    self.invalid |= active & ~finite
    self.elapsed += active.long()
    self.valid_steps += valid.long()
    self.invalid |= self.elapsed > self.planned_steps
    for buf, value in ((self.error_sum, capped), (self.raw_sum, raw),
                       (self.relative_sum, relative)):
      buf += torch.where(valid[:, None], value, 0).double()

  def errors(self):
    tail = (self.planned_steps - self.valid_steps).unsqueeze(-1)
    return (self.error_sum + tail) / self.planned_steps

  def finish(self, ids, failed):
    if self.invalid[ids].any():
      raise FloatingPointError("Nonfinite or overlong EPTE episode: run is invalid")
    if not self.active[ids].all() or (self.elapsed[ids] == 0).any():
      raise ValueError("Cannot score unstarted/administrative episodes")
    if ((~failed) & (self.elapsed[ids] != self.planned_steps)).any():
      raise ValueError("A nonfailed episode must complete its planned physical steps")
    errors = self.errors()[ids]
    return {"xy": errors[:, 0].clone(), "yaw": errors[:, 1].clone(),
            "joint": errors.mean(-1), "valid_steps": self.valid_steps[ids].clone(),
            "elapsed_steps": self.elapsed[ids].clone(),
            "raw_sum": self.raw_sum[ids].clone(),
            "relative_sum": self.relative_sum[ids].clone(),
            "episode_return": self.episode_return[ids].clone()}
