"""Unified Stage II-B pure-proprioceptive multi-skill policy and DAgger buffers."""

from __future__ import annotations

import copy
from pathlib import Path
import shutil
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.benchmarks.blind_loco.policy import load_policy
from src.tasks.blind_parkour.router import NUM_SKILLS, prepare_expert_actor_hist
from src.tasks.velocity.rl.himactor import HIMActor

STAGE2B_SCHEMA = "unified_blind_parkour_v1"
PARKOUR_CMD_DIM = 2
PARKOUR_CMD_FEAT_DIM = 10
BUCKET_BLENDING = NUM_SKILLS  # bucket 6 stores skill-transition/blending frames
NUM_REPLAY_BUCKETS = NUM_SKILLS + 1


def reshape_actor_obs(actor_obs: torch.Tensor, history_length: int = 24, obs_dim: int = 47) -> torch.Tensor:
  """Normalize actor observation batch into `[B, H, D]` view."""
  if actor_obs.ndim == 3:
    return actor_obs
  if actor_obs.ndim == 2 and actor_obs.shape[1] == history_length * obs_dim:
    return actor_obs.reshape(actor_obs.shape[0], history_length, obs_dim)
  raise ValueError(f"Expected [B, {history_length}, {obs_dim}] or [B, {history_length * obs_dim}], got {tuple(actor_obs.shape)}")


def summarize_parkour_cmd_hist(parkour_cmd_hist: torch.Tensor) -> torch.Tensor:
  """Summarize `[B, H, 2]` discrete jump/crawl trigger history into `[B, 10]`.

  Zero inputs map identically to zero outputs (`0.0` throughout).
  """
  if parkour_cmd_hist.ndim != 3 or parkour_cmd_hist.shape[-1] != PARKOUR_CMD_DIM:
    raise ValueError(f"Expected [B, H, {PARKOUR_CMD_DIM}], got {tuple(parkour_cmd_hist.shape)}")
  h_len = parkour_cmd_hist.shape[1]
  cur = parkour_cmd_hist[:, -1, :]
  prev = parkour_cmd_hist[:, -2, :] if h_len >= 2 else cur
  short_w = min(6, h_len)
  short_mean = parkour_cmd_hist[:, -short_w:, :].mean(dim=1)
  full_mean = parkour_cmd_hist.mean(dim=1)
  full_max = parkour_cmd_hist.amax(dim=1)
  return torch.cat((cur, prev, short_mean, full_mean, full_max), dim=-1)


class ParkourCommandHistory:
  """Rolling `[B, H, 2]` buffer tracking active `#3 Jump` width and `#4 Crawl` depth."""

  def __init__(self, num_envs: int, *, history_length: int = 24, device: torch.device | str = "cpu") -> None:
    self.num_envs = int(num_envs)
    self.history_length = int(history_length)
    self.device = torch.device(device)
    self.tensor = torch.zeros((self.num_envs, self.history_length, PARKOUR_CMD_DIM), device=self.device, dtype=torch.float32)

  def reset(self, env_ids: torch.Tensor | None = None) -> None:
    if env_ids is None:
      self.tensor.zero_()
    elif len(env_ids) > 0:
      self.tensor[env_ids] = 0.0

  def push(
    self,
    *,
    jump_active: torch.Tensor,
    jump_gap_width_m: torch.Tensor,
    crawl_active: torch.Tensor,
    crawl_crouch_depth_m: torch.Tensor,
  ) -> torch.Tensor:
    j_val = torch.where(jump_active.bool(), jump_gap_width_m.float(), torch.zeros_like(jump_gap_width_m, dtype=torch.float32))
    c_val = torch.where(crawl_active.bool(), crawl_crouch_depth_m.float(), torch.zeros_like(crawl_crouch_depth_m, dtype=torch.float32))
    step_cmd = torch.stack((j_val, c_val), dim=-1).unsqueeze(1)
    self.tensor = torch.cat((self.tensor[:, 1:, :], step_cmd), dim=1)
    return self.tensor


def _freeze_normalizers(actor: HIMActor) -> None:
  """Freeze running input normalizers so `Skill #0` input scaling never drifts during DAgger."""
  for mod in (
    actor.obs_normalizer,
    actor.source_encoder.obs_normalizer,
    getattr(actor.source_encoder, "velocity_obs_normalizer", None),
  ):
    if mod is not None:
      mod.eval()
      for p in mod.parameters():
        p.requires_grad_(False)


class UnifiedBlindParkourPolicy(nn.Module):
  """Single unified 6-skill Stage II-B blind policy preserving exact `#0 Loco` parity at zero commands."""

  def __init__(self, base_actor: HIMActor, *, cmd_hidden_dim: int = 64) -> None:
    super().__init__()
    self.base_actor = copy.deepcopy(base_actor)
    self.base_actor.requires_grad_(True)
    _freeze_normalizers(self.base_actor)
    if self.base_actor.distribution is not None:
      for p in self.base_actor.distribution.parameters():
        p.requires_grad_(False)
    if getattr(self.base_actor.source_encoder, "decouple_velocity_estimator", False) and hasattr(
      self.base_actor.source_encoder, "mlp"
    ):
      for p in self.base_actor.source_encoder.mlp.parameters():
        p.requires_grad_(False)

    policy_in_dim = int(self.base_actor.policy_input_dim)
    fc1 = nn.Linear(PARKOUR_CMD_FEAT_DIM, int(cmd_hidden_dim), bias=False)
    fc2 = nn.Linear(int(cmd_hidden_dim), policy_in_dim, bias=False)
    nn.init.zeros_(fc2.weight)
    # Zero-bias + ELU ensures parkour_cmd_encoder(0) == 0 identically (bit-for-bit Skill #0 parity).
    self.parkour_cmd_encoder = nn.Sequential(fc1, nn.ELU(), fc2)

    mlp_layers = list(self.base_actor.mlp)
    penultimate_dim = int(mlp_layers[-1].in_features)
    self.skill_classifier = nn.Linear(penultimate_dim, NUM_SKILLS)

  @classmethod
  def from_skill0_actor(cls, skill0_actor: HIMActor) -> "UnifiedBlindParkourPolicy":
    return cls(skill0_actor)

  def train(self, mode: bool = True) -> "UnifiedBlindParkourPolicy":
    super().train(mode)
    _freeze_normalizers(self.base_actor)
    return self

  def forward_all(
    self,
    obs_47: torch.Tensor,
    parkour_cmd_hist: torch.Tensor | None = None,
    *,
    detach_encoder: bool = True,
  ) -> dict[str, torch.Tensor]:
    """Compute action, auxiliary estimator predictions, and skill logits for Stage II-B."""
    obs_3d = reshape_actor_obs(obs_47, self.base_actor.history_length, self.base_actor.one_step_obs_dim)
    pred_vel, latent, aux_raw = self.base_actor.source_encoder.encode_all(obs_3d)
    assert pred_vel is not None
    aux_norm = (
      self.base_actor.source_encoder.aux_state_norm(aux_raw)
      if aux_raw is not None
      else None
    )

    v_in = pred_vel.detach() if detach_encoder else pred_vel
    l_in = latent.detach() if detach_encoder else latent
    a_in = aux_norm.detach() if (aux_norm is not None and detach_encoder) else aux_norm

    parts: list[torch.Tensor] = []
    if self.base_actor.actor_temporal_channels > 0:
      current_obs, temporal_feat = self.base_actor._compute_temporal_features(obs_3d)
      parts.extend((current_obs, v_in, l_in))
      if a_in is not None:
        parts.append(a_in)
      parts.append(temporal_feat)
    else:
      current_obs = self.base_actor.obs_normalizer(obs_3d[:, -1, :])
      parts.extend((current_obs, v_in, l_in))
      if a_in is not None:
        parts.append(a_in)

    mlp_in = torch.cat(parts, dim=-1)
    if parkour_cmd_hist is not None:
      cmd_feat = summarize_parkour_cmd_hist(parkour_cmd_hist)
      mlp_in = mlp_in + self.parkour_cmd_encoder(cmd_feat)

    mlp_layers = list(self.base_actor.mlp)
    hidden = mlp_in
    for layer in mlp_layers[:-1]:
      hidden = layer(hidden)
    raw_out = mlp_layers[-1](hidden)
    if self.base_actor.distribution is not None:
      action = self.base_actor.distribution.deterministic_output(raw_out)
    else:
      action = raw_out
    skill_logits = self.skill_classifier(hidden)

    return {
      "action": action,
      "pred_vel": pred_vel,
      "aux_raw": aux_raw if aux_raw is not None else torch.zeros_like(latent[:, :0]),
      "skill_logits": skill_logits,
    }

  def act(self, obs_47: torch.Tensor, parkour_cmd_hist: torch.Tensor | None = None) -> torch.Tensor:
    return self.forward_all(obs_47, parkour_cmd_hist, detach_encoder=True)["action"]


def save_unified_parkour_checkpoint(
  path: Path,
  policy: UnifiedBlindParkourPolicy,
  *,
  meta: dict[str, Any],
  skill0_params_dir: Path | None = None,
) -> Path:
  """Save Stage II-B checkpoint compatible with both `load_unified_parkour_policy` and `load_policy`."""
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  if skill0_params_dir is not None and skill0_params_dir.is_dir():
    dst_params = path.parent / "params"
    dst_params.mkdir(parents=True, exist_ok=True)
    for fname in ("agent.yaml", "env.yaml"):
      src_f = skill0_params_dir / fname
      dst_f = dst_params / fname
      if src_f.is_file() and not dst_f.is_file():
        shutil.copy2(src_f, dst_f)

  payload = {
    "stage2b_schema": STAGE2B_SCHEMA,
    "iter": int(meta.get("round", 0)),
    "actor_state_dict": policy.base_actor.state_dict(),
    "parkour_cmd_encoder_state_dict": policy.parkour_cmd_encoder.state_dict(),
    "skill_classifier_state_dict": policy.skill_classifier.state_dict(),
    "stage2b_meta": meta,
  }
  tmp = path.with_suffix(".pt.tmp")
  torch.save(payload, tmp)
  tmp.replace(path)
  return path


def load_unified_parkour_policy(
  checkpoint: Path,
  *,
  device: str = "cpu",
) -> tuple[UnifiedBlindParkourPolicy, int, dict[str, Any]]:
  """Load Stage II-B checkpoint onto `device` in eval inference mode."""
  checkpoint = Path(checkpoint).resolve()
  base_actor, hist_len, meta = load_policy(checkpoint, device=device)
  package = torch.load(checkpoint, map_location="cpu", weights_only=False)
  cmd_hidden_dim = (
    int(package["parkour_cmd_encoder_state_dict"]["0.weight"].shape[0])
    if "parkour_cmd_encoder_state_dict" in package
    else 64
  )
  policy = UnifiedBlindParkourPolicy(base_actor, cmd_hidden_dim=cmd_hidden_dim)
  if "parkour_cmd_encoder_state_dict" in package:
    policy.parkour_cmd_encoder.load_state_dict(package["parkour_cmd_encoder_state_dict"], strict=True)
  if "skill_classifier_state_dict" in package:
    policy.skill_classifier.load_state_dict(package["skill_classifier_state_dict"], strict=True)
  policy.to(device).eval().requires_grad_(False)
  meta["stage2b_schema"] = package.get("stage2b_schema")
  meta["stage2b_meta"] = package.get("stage2b_meta")
  return policy, hist_len, meta


class SkillStratifiedReplayBuffer:
  """7-bucket CPU ring replay buffer (Skills #0..#5 + Blending) for balanced DAgger updates."""

  def __init__(
    self,
    *,
    capacities: dict[int, int] | None = None,
    history_length: int = 24,
    obs_dim: int = 47,
    action_dim: int = 12,
    vel_dim: int = 3,
    aux_dim: int = 16,
  ) -> None:
    default_caps = {
      0: 80_000,
      1: 50_000,
      2: 50_000,
      3: 50_000,
      4: 50_000,
      5: 50_000,
      6: 50_000,
    }
    self.capacities = dict(capacities or default_caps)
    self.history_length = int(history_length)
    self.obs_dim = int(obs_dim)
    self.action_dim = int(action_dim)
    self.vel_dim = int(vel_dim)
    self.aux_dim = int(aux_dim)

    self._buckets: dict[int, dict[str, torch.Tensor]] = {}
    self._sizes: dict[int, int] = {}
    self._ptrs: dict[int, int] = {}
    for b, cap in self.capacities.items():
      c = int(cap)
      self._buckets[b] = {
        "obs": torch.empty((c, self.history_length, self.obs_dim), dtype=torch.float16),
        "cmd": torch.empty((c, self.history_length, PARKOUR_CMD_DIM), dtype=torch.float16),
        "act": torch.empty((c, self.action_dim), dtype=torch.float32),
        "vel": torch.empty((c, self.vel_dim), dtype=torch.float32),
        "aux": torch.empty((c, self.aux_dim), dtype=torch.float32),
        "skill": torch.empty((c,), dtype=torch.long),
      }
      self._sizes[b] = 0
      self._ptrs[b] = 0

  def bucket_sizes(self) -> dict[int, int]:
    return dict(self._sizes)

  def add_batch(
    self,
    *,
    obs: torch.Tensor,
    cmd: torch.Tensor,
    act: torch.Tensor,
    vel: torch.Tensor,
    aux: torch.Tensor,
    skill_id: torch.Tensor,
    blending: torch.Tensor,
  ) -> None:
    obs_cpu = reshape_actor_obs(obs, self.history_length, self.obs_dim).detach().to("cpu", dtype=torch.float16)
    cmd_cpu = cmd.detach().to("cpu", dtype=torch.float16)
    act_cpu = act.detach().to("cpu", dtype=torch.float32)
    vel_cpu = vel.detach().to("cpu", dtype=torch.float32)
    aux_cpu = aux.detach().to("cpu", dtype=torch.float32)
    sk_cpu = skill_id.detach().to("cpu", dtype=torch.long)
    bl_cpu = blending.detach().to("cpu", dtype=torch.bool)
    bucket_ids = torch.where(bl_cpu, torch.full_like(sk_cpu, BUCKET_BLENDING), sk_cpu)

    for b in range(NUM_REPLAY_BUCKETS):
      idx = (bucket_ids == b).nonzero(as_tuple=False).squeeze(-1)
      n_add = int(idx.numel())
      if n_add == 0:
        continue
      cap = self.capacities[b]
      if n_add >= cap:
        idx = idx[-cap:]
        n_add = cap
      ptr = self._ptrs[b]
      buf = self._buckets[b]
      first = min(n_add, cap - ptr)
      second = n_add - first
      if first > 0:
        sl = slice(ptr, ptr + first)
        src = idx[:first]
        buf["obs"][sl] = obs_cpu[src]
        buf["cmd"][sl] = cmd_cpu[src]
        buf["act"][sl] = act_cpu[src]
        buf["vel"][sl] = vel_cpu[src]
        buf["aux"][sl] = aux_cpu[src]
        buf["skill"][sl] = sk_cpu[src]
      if second > 0:
        sl2 = slice(0, second)
        src2 = idx[first:]
        buf["obs"][sl2] = obs_cpu[src2]
        buf["cmd"][sl2] = cmd_cpu[src2]
        buf["act"][sl2] = act_cpu[src2]
        buf["vel"][sl2] = vel_cpu[src2]
        buf["aux"][sl2] = aux_cpu[src2]
        buf["skill"][sl2] = sk_cpu[src2]
      self._ptrs[b] = (ptr + n_add) % cap
      self._sizes[b] = min(cap, self._sizes[b] + n_add)

  def sample_balanced(self, batch_size: int, device: torch.device | str) -> dict[str, torch.Tensor]:
    non_empty = [b for b, sz in self._sizes.items() if sz > 0]
    if not non_empty:
      raise RuntimeError("Replay buffer is empty")
    n_active = len(non_empty)
    per_b = batch_size // n_active
    rem = batch_size % n_active

    parts: dict[str, list[torch.Tensor]] = {k: [] for k in ("obs", "cmd", "act", "vel", "aux", "skill", "bucket")}
    for i, b in enumerate(non_empty):
      cnt = per_b + (1 if i < rem else 0)
      if cnt <= 0:
        continue
      sz = self._sizes[b]
      r_idx = torch.randint(0, sz, (cnt,))
      buf = self._buckets[b]
      parts["obs"].append(buf["obs"][r_idx].float())
      parts["cmd"].append(buf["cmd"][r_idx].float())
      parts["act"].append(buf["act"][r_idx])
      parts["vel"].append(buf["vel"][r_idx])
      parts["aux"].append(buf["aux"][r_idx])
      parts["skill"].append(buf["skill"][r_idx])
      parts["bucket"].append(torch.full((cnt,), b, dtype=torch.long))

    dev = torch.device(device)
    return {k: torch.cat(v, dim=0).to(dev, non_blocking=False) for k, v in parts.items()}


def query_staged_gauntlet_teacher(
  *,
  router: Any,
  actors: tuple[Any, ...],
  actor_hist: torch.Tensor,
  cmd: Any,
  robot: Any,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
  """Step sealed 6-expert Stage II-A teacher + R4 router on `[B, H, 47]` observations."""
  n_envs = actor_hist.shape[0]
  obs_3d = reshape_actor_obs(actor_hist, 24, 47)
  router.push_command_channels(
    jump_active=cmd.jump_trigger_active,
    jump_gap_width_m=cmd.jump_gap_width_m,
    crawl_active=cmd.crawl_trigger_active,
    crawl_crouch_depth_m=cmd.crawl_crouch_depth_m,
  )
  actions: list[torch.Tensor] = []
  pred_vels: list[torch.Tensor] = []
  pred_auxs: list[torch.Tensor] = []
  from tensordict import TensorDict

  for sid, actor in enumerate(actors):
    hist_i = prepare_expert_actor_hist(
      obs_3d,
      skill_id=sid,
      jump_cmd_hist=router.cmd_hist_jump,
      crawl_cmd_hist=router.cmd_hist_crawl,
    )
    td_i = TensorDict({"actor": hist_i}, batch_size=[n_envs])
    with torch.no_grad():
      pv_i, _, pa_i = actor.source_encoder.encode_all(hist_i)
      act_i = actor(td_i)
    actions.append(act_i)
    pred_vels.append(pv_i)
    pred_auxs.append(pa_i)

  actions_by_skill = torch.stack(actions, dim=1)
  pred_vel_stack = torch.stack(pred_vels, dim=1)
  pred_aux_stack = torch.stack(pred_auxs, dim=1)
  batch_idx = torch.arange(n_envs, device=obs_3d.device)
  active_pre = router.active_skill
  active_pred_vel = pred_vel_stack[batch_idx, active_pre]
  active_pred_aux = pred_aux_stack[batch_idx, active_pre]

  action = router.step(
    projected_gravity_b=robot.data.projected_gravity_b,
    base_ang_vel_b=robot.data.root_link_ang_vel_b,
    cmd_vx=cmd.command[:, 0],
    pred_vel_b=active_pred_vel,
    pred_aux_state=active_pred_aux,
    jump_trigger_active=cmd.jump_trigger_active,
    crawl_trigger_active=cmd.crawl_trigger_active,
    actions_by_skill=actions_by_skill,
  )
  return action, {
    "active_skill": router.active_skill.clone(),
    "blending": router.blending.clone(),
    "active_pred_vel": active_pred_vel,
    "active_pred_aux": active_pred_aux,
  }


def stage2b_distillation_loss(
  *,
  outputs: dict[str, torch.Tensor],
  target_act: torch.Tensor,
  target_vel: torch.Tensor,
  target_aux: torch.Tensor,
  target_skill: torch.Tensor | None = None,
  action_weights: torch.Tensor | None = None,
  cls_weight: float = 0.15,
) -> tuple[torch.Tensor, dict[str, float]]:
  """Compute weighted Stage II-B DAgger action + auxiliary encoder + skill classification loss."""
  act_s = outputs["action"]
  err_l1 = F.smooth_l1_loss(act_s, target_act, beta=0.25, reduction="none").mean(dim=-1)
  err_l2 = ((act_s - target_act) ** 2).mean(dim=-1)
  per_sample_act = err_l1 + 0.5 * err_l2
  if action_weights is not None:
    loss_act = (per_sample_act * action_weights).mean()
  else:
    loss_act = per_sample_act.mean()

  loss_vel = F.mse_loss(outputs["pred_vel"], target_vel)
  loss_aux = F.mse_loss(outputs["aux_raw"], target_aux)
  loss_enc = 0.5 * loss_vel + 0.5 * loss_aux

  if target_skill is not None:
    loss_cls = F.cross_entropy(outputs["skill_logits"], target_skill)
  else:
    loss_cls = torch.zeros((), device=act_s.device, dtype=act_s.dtype)

  total = loss_act + loss_enc + float(cls_weight) * loss_cls
  return total, {
    "total": float(total.detach().item()),
    "action": float(loss_act.detach().item()),
    "vel": float(loss_vel.detach().item()),
    "aux": float(loss_aux.detach().item()),
    "skill_cls": float(loss_cls.detach().item()),
  }
