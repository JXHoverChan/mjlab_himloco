"""Actor model that consumes the HIM source encoder features."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
from tensordict import TensorDict

from rsl_rl.modules import EmpiricalNormalization, HiddenState, MLP
from rsl_rl.modules.distribution import Distribution
from rsl_rl.utils import resolve_callable

from .himencoder import HIMEncoder

_ACTIVATIONS: dict[str, type[nn.Module]] = {
  "elu": nn.ELU,
  "relu": nn.ReLU,
  "silu": nn.SiLU,
  "tanh": nn.Tanh,
  "leaky_relu": nn.LeakyReLU,
}


def _temporal_pool_branch(
  history: torch.Tensor,
  obs_normalizer: nn.Module,
  history_length: int,
  one_step_obs_dim: int,
  temporal_mlp: nn.Module,
  mode: str = "pool6",
) -> tuple[torch.Tensor, torch.Tensor]:
  """Extract normalized current observation and multi-scale temporal reflex features."""
  if mode == "pool6":
    s_last = history[:, -1, :]
    s_prev = history[:, -2, :]
    w3 = min(3, history_length)
    w6 = min(6, history_length)
    w12 = min(12, history_length)
    s_m3 = history[:, -w3:, :].mean(dim=1)
    s_m6 = history[:, -w6:, :].mean(dim=1)
    s_m12 = history[:, -w12:, :].mean(dim=1)
    s_all = history.mean(dim=1)
    stacked = torch.stack((s_last, s_prev, s_m3, s_m6, s_m12, s_all), dim=1)
    norm_s = obs_normalizer(stacked.reshape(-1, one_step_obs_dim)).reshape(
      -1, 6, one_step_obs_dim
    )
    current_obs = norm_s[:, 0, :]
    feat = torch.cat(
      (
        current_obs,
        current_obs - norm_s[:, 1, :],
        norm_s[:, 2, :] - norm_s[:, 3, :],
        norm_s[:, 3, :],
        norm_s[:, 4, :],
        norm_s[:, 5, :],
      ),
      dim=-1,
    )
    return current_obs, temporal_mlp(feat)
  if mode == "recent6_pool3":
    idx = [max(0, history_length - 1 - k) for k in range(6)]
    frames = [history[:, i, :] for i in idx]
    if history_length > 6:
      mid_start = max(0, history_length - 12)
      s_mid = history[:, mid_start : history_length - 6, :].mean(dim=1)
    else:
      s_mid = history.mean(dim=1)
    s_far = (
      history[:, : history_length - 12, :].mean(dim=1)
      if history_length > 12
      else history.mean(dim=1)
    )
    stacked = torch.stack((*frames, s_mid, s_far), dim=1)
    norm_s = obs_normalizer(stacked.reshape(-1, one_step_obs_dim)).reshape(
      -1, 8, one_step_obs_dim
    )
    current_obs = norm_s[:, 0, :]
    feat = torch.cat(
      (
        current_obs,
        current_obs - norm_s[:, 1, :],
        *(norm_s[:, i, :] for i in range(1, 8)),
      ),
      dim=-1,
    )
    return current_obs, temporal_mlp(feat)
  raise ValueError(f"Unsupported actor_temporal_mode: {mode}")


class HIMActor(nn.Module):
  """Policy model using the latest proprioception and detached HIM features."""

  is_recurrent: bool = False

  def __init__(
    self,
    obs: TensorDict,
    obs_groups: dict[str, list[str]],
    obs_set: str,
    output_dim: int,
    source_encoder: HIMEncoder,
    source_obs_group: str = "actor",
    hidden_dims: tuple[int, ...] | list[int] = (512, 256, 128),
    activation: str = "elu",
    obs_normalization: bool = False,
    distribution_cfg: dict | None = None,
  ) -> None:
    super().__init__()
    del obs_groups, obs_set

    if source_obs_group not in obs:
      raise KeyError(f"Source observation group '{source_obs_group}' is not present in {list(obs.keys())}")
    source_observation = obs[source_obs_group]
    if source_observation.ndim != 3:
      raise ValueError(
        "HIMActor requires the source observation group to have shape [N, H, D]. "
        f"Got {tuple(source_observation.shape)} for '{source_obs_group}'."
      )
    if source_observation.shape[1] != source_encoder.history_length:
      raise ValueError(
        f"Source history length mismatch: observation has {source_observation.shape[1]}, "
        f"encoder expects {source_encoder.history_length}"
      )
    if source_observation.shape[2] != source_encoder.input_dim:
      raise ValueError(
        f"Source observation dimension mismatch: observation has {source_observation.shape[2]}, "
        f"encoder expects {source_encoder.input_dim}"
      )
    if not source_encoder.predict_velocity:
      raise ValueError("HIMActor requires a source encoder with predict_velocity=True")
    if not hidden_dims:
      raise ValueError("hidden_dims must contain at least one layer")

    self.source_obs_group = source_obs_group
    self.source_encoder = source_encoder
    self.one_step_obs_dim = int(source_observation.shape[-1])
    self.history_length = int(source_observation.shape[-2])
    self.obs_dim = self.one_step_obs_dim

    self.obs_normalization = obs_normalization
    if obs_normalization:
      self.obs_normalizer: nn.Module = EmpiricalNormalization(self.one_step_obs_dim)
    else:
      self.obs_normalizer = nn.Identity()

    self.actor_temporal_channels = int(getattr(source_encoder, "actor_temporal_channels", 0))
    self.actor_temporal_dim = int(getattr(source_encoder, "actor_temporal_dim", 0))
    self.actor_temporal_mode = str(getattr(source_encoder, "actor_temporal_mode", "pool6"))
    self.actor_temporal_layernorm = bool(getattr(source_encoder, "actor_temporal_layernorm", False))
    self.aux_state_dim = int(getattr(source_encoder, "aux_state_dim", 0))
    if self.aux_state_dim < 0:
      raise ValueError(f"aux_state_dim must be non-negative, got {self.aux_state_dim}")
    if self.actor_temporal_mode not in ("pool6", "recent6_pool3"):
      raise ValueError(f"Unsupported actor_temporal_mode: {self.actor_temporal_mode}")
    if (self.actor_temporal_channels > 0) != (self.actor_temporal_dim > 0):
      raise ValueError("actor_temporal_channels and actor_temporal_dim must both be zero or both be positive")
    if self.actor_temporal_channels > 0:
      if self.history_length < 2:
        raise ValueError("actor_temporal_channels > 0 requires history_length >= 2")
      act_cls = _ACTIVATIONS.get(activation.lower())
      if act_cls is None:
        raise ValueError(f"Unsupported activation for actor temporal branch: {activation}")
      num_blocks = 9 if self.actor_temporal_mode == "recent6_pool3" else 6
      temporal_layers: list[nn.Module] = [
        nn.Linear(num_blocks * self.one_step_obs_dim, self.actor_temporal_channels),
        act_cls(),
        nn.Linear(self.actor_temporal_channels, self.actor_temporal_dim),
        act_cls(),
      ]
      if self.actor_temporal_layernorm:
        temporal_layers.append(nn.LayerNorm(self.actor_temporal_dim))
      self.temporal_mlp = nn.Sequential(*temporal_layers)

    self.policy_input_dim = (
      self.one_step_obs_dim
      + source_encoder.velocity_dim
      + source_encoder.latent_dim
      + self.aux_state_dim
      + self.actor_temporal_dim
    )

    if distribution_cfg is not None:
      distribution_cfg = copy.deepcopy(distribution_cfg)
      dist_class: type[Distribution] = resolve_callable(distribution_cfg.pop("class_name"))  # type: ignore
      self.distribution: Distribution | None = dist_class(output_dim, **distribution_cfg)
      mlp_output_dim = self.distribution.input_dim
    else:
      self.distribution = None
      mlp_output_dim = output_dim

    self.mlp = MLP(self.policy_input_dim, mlp_output_dim, hidden_dims, activation)
    if self.distribution is not None:
      self.distribution.init_mlp_weights(self.mlp)

  def _source_history(self, obs: TensorDict) -> torch.Tensor:
    history = obs[self.source_obs_group]
    if history.ndim == 2 and self.history_length == 1:
      history = history.unsqueeze(1)
    if history.ndim != 3:
      raise ValueError(f"Expected source history with 3 dimensions, got {tuple(history.shape)}")
    return history

  def _compute_temporal_features(self, history: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return _temporal_pool_branch(
      history,
      self.obs_normalizer,
      self.history_length,
      self.one_step_obs_dim,
      self.temporal_mlp,
      mode=self.actor_temporal_mode,
    )

  def get_latent(
    self,
    obs: TensorDict,
    masks: torch.Tensor | None = None,
    hidden_state: HiddenState = None,
  ) -> torch.Tensor:
    del masks, hidden_state
    history = self._source_history(obs)
    # HIM encoders are updated only by the contrastive/velocity objective.
    with torch.no_grad():
      if self.aux_state_dim > 0:
        velocity, latent, aux_features = self.source_encoder.policy_features_all(history)
      else:
        velocity, latent = self.source_encoder.policy_features(history)
        aux_features = None
    if self.actor_temporal_channels > 0:
      current_observation, temporal_features = self._compute_temporal_features(history)
      if aux_features is not None:
        return torch.cat((current_observation, velocity, latent, aux_features, temporal_features), dim=-1)
      return torch.cat((current_observation, velocity, latent, temporal_features), dim=-1)
    current_observation = self.obs_normalizer(history[:, -1, :])
    if aux_features is not None:
      return torch.cat((current_observation, velocity, latent, aux_features), dim=-1)
    return torch.cat((current_observation, velocity, latent), dim=-1)

  def forward(
    self,
    obs: TensorDict,
    masks: torch.Tensor | None = None,
    hidden_state: HiddenState = None,
    stochastic_output: bool = False,
  ) -> torch.Tensor:
    latent = self.get_latent(obs, masks, hidden_state)
    mlp_output = self.mlp(latent)
    if self.distribution is None:
      return mlp_output
    if stochastic_output:
      self.distribution.update(mlp_output)
      return self.distribution.sample()
    return self.distribution.deterministic_output(mlp_output)

  def update_normalization(self, obs: TensorDict) -> None:
    if not self.obs_normalization:
      return
    history = self._source_history(obs)
    normalization = self.obs_normalizer
    assert isinstance(normalization, EmpiricalNormalization)
    normalization.update(history[:, -1, :])

  def reset(self, dones: torch.Tensor | None = None, hidden_state: HiddenState = None) -> None:
    del dones, hidden_state

  def get_hidden_state(self) -> HiddenState:
    return None

  def detach_hidden_state(self, dones: torch.Tensor | None = None) -> None:
    del dones

  @property
  def output_mean(self) -> torch.Tensor:
    assert self.distribution is not None
    return self.distribution.mean

  @property
  def output_std(self) -> torch.Tensor:
    assert self.distribution is not None
    return self.distribution.std

  @property
  def output_entropy(self) -> torch.Tensor:
    assert self.distribution is not None
    return self.distribution.entropy

  @property
  def output_distribution_params(self) -> tuple[torch.Tensor, ...]:
    assert self.distribution is not None
    return self.distribution.params

  def get_output_log_prob(self, outputs: torch.Tensor) -> torch.Tensor:
    assert self.distribution is not None
    return self.distribution.log_prob(outputs)

  def get_kl_divergence(
    self,
    old_params: tuple[torch.Tensor, ...],
    new_params: tuple[torch.Tensor, ...],
  ) -> torch.Tensor:
    assert self.distribution is not None
    return self.distribution.kl_divergence(old_params, new_params)

  def as_jit(self) -> nn.Module:
    return _HIMActorExport(self)

  def as_onnx(self, verbose: bool = False) -> nn.Module:
    del verbose
    return _HIMActorExport(self)


class _HIMActorExport(nn.Module):
  """Tensor-only deterministic policy wrapper for JIT and ONNX export."""

  def __init__(self, actor: HIMActor) -> None:
    super().__init__()
    self.decouple_velocity_estimator = bool(
      getattr(actor.source_encoder, "decouple_velocity_estimator", False)
    )
    if self.decouple_velocity_estimator:
      self.source_encoder = copy.deepcopy(actor.source_encoder)
    else:
      self.source_normalizer = copy.deepcopy(actor.source_encoder.obs_normalizer)
      self.source_mlp = copy.deepcopy(actor.source_encoder.mlp)
    self.obs_normalizer = copy.deepcopy(actor.obs_normalizer)
    self.actor_temporal_channels = int(getattr(actor, "actor_temporal_channels", 0))
    self.actor_temporal_dim = int(getattr(actor, "actor_temporal_dim", 0))
    self.actor_temporal_mode = str(getattr(actor, "actor_temporal_mode", "pool6"))
    self.aux_state_dim = int(getattr(actor, "aux_state_dim", 0))
    if self.actor_temporal_channels > 0:
      self.temporal_mlp = copy.deepcopy(actor.temporal_mlp)
    self.mlp = copy.deepcopy(actor.mlp)
    assert actor.distribution is not None
    self.deterministic_output = actor.distribution.as_deterministic_output_module()
    self.history_length = actor.history_length
    self.one_step_obs_dim = actor.one_step_obs_dim
    self.flat_source_dim = actor.source_encoder.flat_input_dim
    self.velocity_dim = actor.source_encoder.velocity_dim

  def forward(self, history: torch.Tensor) -> torch.Tensor:
    obs_3d = history.reshape(history.shape[0], self.history_length, self.one_step_obs_dim)
    if self.decouple_velocity_estimator:
      if self.aux_state_dim > 0:
        velocity, latent, aux_features = self.source_encoder.policy_features_all(obs_3d)
      else:
        velocity, latent = self.source_encoder.policy_features(obs_3d)
        aux_features = None
    else:
      flat_history = history.reshape(history.shape[0], self.flat_source_dim)
      source_output = self.source_mlp(self.source_normalizer(flat_history))
      velocity = source_output[..., : self.velocity_dim]
      latent = torch.nn.functional.normalize(source_output[..., self.velocity_dim :], dim=-1, p=2.0)
      aux_features = None
    if self.actor_temporal_channels > 0:
      current_observation, temporal_features = _temporal_pool_branch(
        obs_3d,
        self.obs_normalizer,
        self.history_length,
        self.one_step_obs_dim,
        self.temporal_mlp,
        mode=self.actor_temporal_mode,
      )
      if aux_features is not None:
        policy_input = torch.cat((current_observation, velocity, latent, aux_features, temporal_features), dim=-1)
      else:
        policy_input = torch.cat((current_observation, velocity, latent, temporal_features), dim=-1)
    else:
      current_observation = self.obs_normalizer(obs_3d[:, -1, :])
      if aux_features is not None:
        policy_input = torch.cat((current_observation, velocity, latent, aux_features), dim=-1)
      else:
        policy_input = torch.cat((current_observation, velocity, latent), dim=-1)
    return self.deterministic_output(self.mlp(policy_input))

  def get_dummy_inputs(self) -> tuple[torch.Tensor]:
    return (torch.zeros(1, self.history_length, self.one_step_obs_dim),)

  @property
  def input_names(self) -> list[str]:
    return ["obs_history"]

  @property
  def output_names(self) -> list[str]:
    return ["actions"]
