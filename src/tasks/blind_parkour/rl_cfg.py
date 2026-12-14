"""RL runner configurations for Stage 3A blind atomic parkour tasks."""

from __future__ import annotations

from copy import deepcopy

from mjlab.rl import RslRlOnPolicyRunnerCfg

from src.tasks.velocity.config.go2.rl_cfg import unitree_go2_him_runner_cfg


def _make_blind_parkour_runner_cfg(run_name: str) -> RslRlOnPolicyRunnerCfg:
  """Return HIM-PPO runner config binary-compatible with ``7.0/7.1`` actor & encoder weights."""
  cfg = deepcopy(unitree_go2_him_runner_cfg())
  cfg.experiment_name = "go2_blind_parkour"
  cfg.run_name = run_name
  cfg.max_iterations = 3001
  cfg.save_interval = 100
  cfg.num_steps_per_env = 24
  cfg.obs_groups = {"actor": ("actor",), "critic": ("critic",)}

  alg = cfg.algorithm
  alg.num_mini_batches = 8
  alg.learning_rate = 3.0e-4
  alg.encoder_learning_rate = 5.0e-4
  alg.min_learning_rate = 1.0e-4
  alg.max_learning_rate = 6.0e-4
  alg.desired_kl = 0.015
  alg.entropy_coef = 0.0025
  alg.kl_adapt_scope = "iteration"
  alg.resume_kl_grace_iters = 16
  alg.rollout_chunks = 4
  alg.gradient_accumulation_steps = 4
  alg.temperature = 0.25
  alg.estimation_loss_coef = 2.5
  alg.swap_loss_coef = 1.0
  alg.aux_obs_group = "aux_state"
  alg.aux_loss_coef = 2.0

  # Source encoder: exact match to 7.0/7.1 (42D Causal TCN + 16D aux_state + pool6 LayerNorm).
  src_enc = alg.source_encoder
  src_enc.hidden_dims = (512, 256, 128)
  src_enc.latent_dim = 16
  src_enc.velocity_dim = 3
  src_enc.predict_velocity = True
  src_enc.decouple_velocity_estimator = True
  src_enc.velocity_conv_channels = 128
  src_enc.velocity_conv_dilations = (1, 2, 4)
  src_enc.velocity_hidden_dims = (256, 128)
  src_enc.actor_temporal_channels = 128
  src_enc.actor_temporal_dim = 64
  src_enc.actor_temporal_mode = "pool6"
  src_enc.actor_temporal_layernorm = True
  src_enc.aux_state_dim = 16
  src_enc.aux_hidden_dims = (256, 128)

  # Target encoder: MUST remain (128, 64) MLP on 45D target_encoder obs to match 7.0/7.1.
  tgt_enc = alg.target_encoder
  tgt_enc.hidden_dims = (128, 64)
  tgt_enc.latent_dim = 16
  tgt_enc.velocity_dim = 3
  tgt_enc.predict_velocity = False
  tgt_enc.decouple_velocity_estimator = False
  tgt_enc.actor_temporal_channels = 0
  tgt_enc.actor_temporal_dim = 0
  tgt_enc.actor_temporal_layernorm = False
  tgt_enc.aux_state_dim = 0

  return cfg


def unitree_go2_blind_platform_climb_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Return HIM-PPO runner config for Skill #1 blind platform climb."""
  return _make_blind_parkour_runner_cfg("Go2-Blind-Platform-Climb")


def unitree_go2_blind_drop_recovery_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Return HIM-PPO runner config for Skill #2 blind drop-down recovery."""
  return _make_blind_parkour_runner_cfg("Go2-Blind-Drop-Recovery")


def unitree_go2_blind_command_jump_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Return HIM-PPO runner config for Skill #3 blind commanded gap jump."""
  return _make_blind_parkour_runner_cfg("Go2-Blind-Command-Jump")


def unitree_go2_blind_crawl_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Return HIM-PPO runner config for Skill #4 blind low-clearance crawl."""
  return _make_blind_parkour_runner_cfg("Go2-Blind-Crawl")


def unitree_go2_blind_fall_recovery_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Return HIM-PPO runner config for Skill #5 blind fall recovery."""
  return _make_blind_parkour_runner_cfg("Go2-Blind-Fall-Recovery")


def unitree_go2_blind_parkour_gauntlet_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Return HIM-PPO runner config for the compiled Stage II-A gauntlet."""
  return _make_blind_parkour_runner_cfg("Go2-Blind-Parkour-Gauntlet")
