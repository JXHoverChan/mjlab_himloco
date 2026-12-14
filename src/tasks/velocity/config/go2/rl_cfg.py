"""RL configuration for Unitree Go2 velocity task."""

from dataclasses import dataclass, field
from typing import Any, Literal

from mjlab.rl import (
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)


@dataclass
class HIMEncoderCfg:
  """Configuration for one source or target HIM encoder."""

  class_name: str = "src.tasks.velocity.rl.himencoder:HIMEncoder"
  hidden_dims: tuple[int, ...] = (128, 64)
  latent_dim: int = 16
  velocity_dim: int = 3
  activation: str = "elu"
  obs_normalization: bool = True
  predict_velocity: bool = False
  decouple_velocity_estimator: bool = False
  velocity_conv_channels: int = 128
  velocity_conv_dilations: tuple[int, ...] = (1, 1)
  velocity_hidden_dims: tuple[int, ...] = (256, 128)
  actor_temporal_channels: int = 0
  actor_temporal_dim: int = 0
  actor_temporal_mode: Literal["pool6", "recent6_pool3"] = "pool6"
  actor_temporal_layernorm: bool = False
  aux_state_dim: int = 0
  aux_hidden_dims: tuple[int, ...] = (256, 128)


@dataclass
class HIMAlgorithmCfg(RslRlPpoAlgorithmCfg):
  """PPO configuration plus the HIM auxiliary objective."""

  class_name: str = "src.tasks.velocity.rl.himppo:HIM_PPO"
  # None follows PPO's adaptive rate, as in the author's HIM implementation.
  # A number deliberately opts into an independent, fixed auxiliary rate.
  encoder_learning_rate: float | None = None
  encoder_max_grad_norm: float = 10.0
  min_learning_rate: float = 1e-5
  max_learning_rate: float = 1e-2
  kl_adapt_scope: Literal["minibatch", "iteration"] = "minibatch"
  rollout_chunks: int = 1
  gradient_accumulation_steps: int = 1
  num_prototypes: int = 32
  temperature: float = 3.0
  sinkhorn_epsilon: float = 0.05
  sinkhorn_iterations: int = 3
  estimation_loss_coef: float = 1.0
  swap_loss_coef: float = 1.0
  source_obs_group: str = "actor"
  target_obs_group: str = "target_encoder"
  velocity_obs_group: str = "velocity"
  source_encoder: HIMEncoderCfg = field(
    default_factory=lambda: HIMEncoderCfg(predict_velocity=True)
  )
  target_encoder: HIMEncoderCfg = field(default_factory=HIMEncoderCfg)
  rnd_cfg: dict[str, Any] | None = None
  symmetry_cfg: dict[str, Any] | None = None
  # HIM-specific actor-only loss; does not reflect PPO/HIM auxiliary transitions.
  actor_mirror_loss_coef: float = 0.0
  actor_mirror_chunk_size: int = 4096
  actor_mirror_phase_negate: bool = False
  actor_mirror_warmup_iters: int = 0
  aux_obs_group: str | None = None
  aux_loss_coef: float = 0.0
  resume_kl_grace_iters: int = 0


def unitree_go2_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Create RL runner configuration for Unitree Go2 velocity task."""
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.01,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-3,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    experiment_name="go2_velocity",
    save_interval=100,
    num_steps_per_env=24,
    max_iterations=10001,
  )


def unitree_go2_him_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Create the HIM training configuration for Unitree Go2."""
  return RslRlOnPolicyRunnerCfg(
    obs_groups={"actor": ("actor",), "critic": ("critic",)},
    actor=RslRlModelCfg(
      class_name="src.tasks.velocity.rl.himactor:HIMActor",
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
    ),
    algorithm=HIMAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.01,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-3,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
      encoder_max_grad_norm=10.0,
      num_prototypes=16,
      temperature=3.0,
      sinkhorn_epsilon=0.05,
      sinkhorn_iterations=3,
      estimation_loss_coef=1.0,
      swap_loss_coef=1.0,
    ),
    # 2026-10-21: 2.4 starts from scratch with revised terrain/self-collisions.
    # The version labels a run; retain this factory rather than adding versions.
    seed=42,
    run_name="Go2-HIM-Rough-2.4",
    resume=False,
    experiment_name="go2_him",
    save_interval=100,
    num_steps_per_env=24,
    max_iterations=20001,
  )
