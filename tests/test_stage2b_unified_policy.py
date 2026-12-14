"""Pure-CPU unit tests for Stage II-B unified multi-skill blind policy."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import torch
from tensordict import TensorDict

from src.benchmarks.blind_loco.policy import load_policy
from src.tasks.blind_parkour.unified_policy import (
  ParkourCommandHistory,
  SkillStratifiedReplayBuffer,
  UnifiedBlindParkourPolicy,
  load_unified_parkour_policy,
  save_unified_parkour_checkpoint,
  stage2b_distillation_loss,
  summarize_parkour_cmd_hist,
)
from src.tasks.velocity.rl.himactor import HIMActor
from src.tasks.velocity.rl.himencoder import HIMEncoder

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_dummy_skill0_actor(*, obs_norm: bool = True) -> HIMActor:
  torch.manual_seed(0)
  enc = HIMEncoder(
    input_dim=47,
    history_length=24,
    hidden_dims=(512, 256, 128),
    latent_dim=16,
    velocity_dim=3,
    activation="elu",
    obs_normalization=obs_norm,
    predict_velocity=True,
    decouple_velocity_estimator=True,
    velocity_conv_channels=128,
    velocity_conv_dilations=(1, 2, 4),
    velocity_hidden_dims=(256, 128),
    actor_temporal_channels=128,
    actor_temporal_dim=64,
    actor_temporal_mode="pool6",
    actor_temporal_layernorm=True,
    aux_state_dim=16,
    aux_hidden_dims=(256, 128),
  )
  obs = TensorDict({"actor": torch.zeros(2, 24, 47)}, batch_size=[2])
  actor = HIMActor(
    obs=obs,
    obs_groups={"actor": ["actor"]},
    obs_set="actor",
    output_dim=12,
    source_encoder=enc,
    hidden_dims=(512, 256, 128),
    activation="elu",
    obs_normalization=obs_norm,
    distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"},
  )
  actor.eval().requires_grad_(False)
  return actor


def test_unified_policy_zero_cmd_exact_parity_with_skill0() -> None:
  actor = _make_dummy_skill0_actor(obs_norm=True)
  unified = UnifiedBlindParkourPolicy.from_skill0_actor(actor).eval()

  obs_3d = torch.randn(5, 24, 47)
  zero_cmd = torch.zeros(5, 24, 2)
  with torch.no_grad():
    ref_act = actor(TensorDict({"actor": obs_3d}, batch_size=[5]))
    out_init = unified.act(obs_3d, zero_cmd)
    assert float((ref_act - out_init).abs().max().item()) == 0.0

    # Even with arbitrary non-zero parkour_cmd_encoder weights, zero cmd -> zero residual identically.
    for p in unified.parkour_cmd_encoder.parameters():
      torch.nn.init.normal_(p, mean=0.0, std=0.25)
    out_after = unified.act(obs_3d, zero_cmd)
    assert float((ref_act - out_after).abs().max().item()) == 0.0

    # Non-zero jump/crawl command shifts output away from Skill #0 reference.
    active_cmd = zero_cmd.clone()
    active_cmd[:, -4:, 0] = 0.60
    assert summarize_parkour_cmd_hist(active_cmd).shape == (5, 10)
    out_active = unified.act(obs_3d, active_cmd)
    assert float((ref_act - out_active).abs().max().item()) > 1e-4

  assert not torch.cuda.is_initialized()


def test_unified_policy_gradients_and_checkpoint_roundtrip(tmp_path: Path) -> None:
  actor = _make_dummy_skill0_actor(obs_norm=True)
  unified = UnifiedBlindParkourPolicy.from_skill0_actor(actor)
  unified.train()
  # Running normalizers must stay in eval mode and frozen even after .train().
  assert not unified.base_actor.obs_normalizer.training
  assert not any(p.requires_grad for p in unified.base_actor.obs_normalizer.parameters())

  obs_3d = torch.randn(4, 24, 47)
  cmd_hist = torch.zeros(4, 24, 2)
  cmd_hist[:, -3:, 1] = 0.14
  out = unified.forward_all(obs_3d, cmd_hist, detach_encoder=True)
  loss, stats = stage2b_distillation_loss(
    outputs=out,
    target_act=torch.randn(4, 12),
    target_vel=torch.randn(4, 3),
    target_aux=torch.randn(4, 16),
    target_skill=torch.tensor([0, 3, 4, 5], dtype=torch.long),
  )
  assert torch.isfinite(loss) and stats["total"] > 0.0
  loss.backward()
  assert unified.parkour_cmd_encoder[0].weight.requires_grad
  assert unified.parkour_cmd_encoder[2].weight.requires_grad
  assert unified.parkour_cmd_encoder[0].weight.grad is not None
  assert unified.parkour_cmd_encoder[2].weight.grad is not None
  assert unified.base_actor.mlp[0].weight.requires_grad
  assert unified.base_actor.mlp[0].weight.grad is not None
  assert unified.base_actor.temporal_mlp[0].weight.requires_grad
  assert unified.base_actor.temporal_mlp[0].weight.grad is not None
  assert unified.base_actor.source_encoder.velocity_mlp[0].weight.requires_grad
  assert unified.base_actor.source_encoder.velocity_mlp[0].weight.grad is not None
  assert unified.base_actor.source_encoder.aux_state_mlp[0].weight.requires_grad
  assert unified.base_actor.source_encoder.aux_state_mlp[0].weight.grad is not None
  assert not any(p.requires_grad for p in unified.base_actor.distribution.parameters())
  assert not any(p.requires_grad for p in unified.base_actor.source_encoder.mlp.parameters())

  src_agent = _REPO_ROOT / "sim2sim/staging/7.1_model_200/params"
  if not (src_agent / "agent.yaml").is_file():
    pytest.skip("7.1_model_200 agent.yaml not present")

  ckpt_path = tmp_path / "unified_test.pt"
  save_unified_parkour_checkpoint(
    ckpt_path,
    unified,
    meta={"round": 7},
    skill0_params_dir=src_agent,
  )
  reloaded_u, hist_len, meta = load_unified_parkour_policy(ckpt_path, device="cpu")
  assert hist_len == 24
  assert meta["stage2b_schema"] == "unified_blind_parkour_v1"

  # Compatible with standard load_policy() too (exact match when parkour_cmd == 0).
  reloaded_base, hist2, _ = load_policy(ckpt_path, device="cpu")
  assert hist2 == 24
  with torch.no_grad():
    a_u_zero = reloaded_u.act(obs_3d, torch.zeros_like(cmd_hist))
    a_b = reloaded_base(TensorDict({"actor": obs_3d}, batch_size=[4]))
    assert float((a_u_zero - a_b).abs().max().item()) == 0.0

    # Roundtrip preserves non-zero parkour command encoder weights identically.
    unified.eval()
    a_orig_cmd = unified.act(obs_3d, cmd_hist)
    a_reload_cmd = reloaded_u.act(obs_3d, cmd_hist)
    assert float((a_orig_cmd - a_reload_cmd).abs().max().item()) == 0.0

  buf_cmd = ParkourCommandHistory(2, history_length=24, device="cpu")
  pushed = buf_cmd.push(
    jump_active=torch.tensor([True, False]),
    jump_gap_width_m=torch.tensor([0.60, 0.40]),
    crawl_active=torch.tensor([False, True]),
    crawl_crouch_depth_m=torch.tensor([0.10, 0.14]),
  )
  assert float(pushed[0, -1, 0]) == pytest.approx(0.60, abs=1e-5)
  assert float(pushed[1, -1, 1]) == pytest.approx(0.14, abs=1e-5)
  buf_cmd.reset(torch.tensor([0]))
  assert float(buf_cmd.tensor[0].abs().sum()) == 0.0


def test_skill_stratified_replay_buffer_balancing() -> None:
  buf = SkillStratifiedReplayBuffer(capacities={b: 64 for b in range(7)})
  # Push 100 skill-0 frames and only 4 frames per skill 1..5 + blending.
  buf.add_batch(
    obs=torch.randn(100, 24, 47),
    cmd=torch.zeros(100, 24, 2),
    act=torch.randn(100, 12),
    vel=torch.randn(100, 3),
    aux=torch.randn(100, 16),
    skill_id=torch.zeros(100, dtype=torch.long),
    blending=torch.zeros(100, dtype=torch.bool),
  )
  for sid in range(1, 6):
    buf.add_batch(
      obs=torch.randn(4, 24, 47),
      cmd=torch.zeros(4, 24, 2),
      act=torch.randn(4, 12),
      vel=torch.randn(4, 3),
      aux=torch.randn(4, 16),
      skill_id=torch.full((4,), sid, dtype=torch.long),
      blending=torch.zeros(4, dtype=torch.bool),
    )
  buf.add_batch(
    obs=torch.randn(4, 24, 47),
    cmd=torch.zeros(4, 24, 2),
    act=torch.randn(4, 12),
    vel=torch.randn(4, 3),
    aux=torch.randn(4, 16),
    skill_id=torch.zeros(4, dtype=torch.long),
    blending=torch.ones(4, dtype=torch.bool),
  )

  sample = buf.sample_balanced(70, device="cpu")
  assert sample["obs"].shape == (70, 24, 47)
  assert sample["obs"].dtype == torch.float32
  counts = torch.bincount(sample["bucket"], minlength=7)
  assert all(int(c) == 10 for c in counts.tolist())


def test_stage2b_cli_help_and_cpu_preflight() -> None:
  for script in ("scripts/train_stage2b_distill.py", "scripts/eval_stage2b_unified.py"):
    proc = subprocess.run(
      [sys.executable, str(_REPO_ROOT / script), "--help"],
      cwd=str(_REPO_ROOT),
      capture_output=True,
      text=True,
      check=False,
    )
    assert proc.returncode == 0, f"{script} --help failed: {proc.stderr}"
    assert "usage:" in proc.stdout.lower()

  pre = subprocess.run(
    [sys.executable, str(_REPO_ROOT / "scripts/eval_stage2b_unified.py"), "--preflight", "--device", "cpu"],
    cwd=str(_REPO_ROOT),
    capture_output=True,
    text=True,
    check=False,
  )
  assert pre.returncode == 0, f"eval_stage2b_unified --preflight failed: {pre.stderr}"
  assert "STAGE2B_EVAL_PREFLIGHT_OK" in pre.stdout
