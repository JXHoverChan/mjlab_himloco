"""History and privileged-observation encoders for HIM training."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from rsl_rl.modules import EmpiricalNormalization, MLP


_ACTIVATIONS: dict[str, type[nn.Module]] = {
  "elu": nn.ELU,
  "relu": nn.ReLU,
  "silu": nn.SiLU,
  "tanh": nn.Tanh,
  "leaky_relu": nn.LeakyReLU,
}


class HIMEncoder(nn.Module):
  """Encode a history or a one-step target observation into a HIM latent.

  The source encoder can also predict base linear velocity. When
  ``decouple_velocity_estimator`` is enabled on the 47D blind actor stream, the
  explicit linear-velocity head runs on a dedicated temporal 1D-CNN operating
  solely on the 42D proprioceptive channels and their step differences, while
  keeping the flat ``mlp`` dedicated to contrastive latent representation.
  """

  def __init__(
    self,
    input_dim: int,
    history_length: int,
    hidden_dims: tuple[int, ...] | list[int] = (128, 64),
    latent_dim: int = 16,
    velocity_dim: int = 3,
    activation: str = "elu",
    obs_normalization: bool = False,
    predict_velocity: bool = False,
    decouple_velocity_estimator: bool = False,
    velocity_conv_channels: int = 128,
    velocity_conv_dilations: tuple[int, ...] | list[int] = (1, 1),
    velocity_hidden_dims: tuple[int, ...] | list[int] = (256, 128),
    actor_temporal_channels: int = 0,
    actor_temporal_dim: int = 0,
    actor_temporal_mode: str = "pool6",
    actor_temporal_layernorm: bool = False,
    aux_state_dim: int = 0,
    aux_hidden_dims: tuple[int, ...] | list[int] = (256, 128),
  ) -> None:
    super().__init__()

    if input_dim <= 0:
      raise ValueError(f"input_dim must be positive, got {input_dim}")
    if history_length <= 0:
      raise ValueError(f"history_length must be positive, got {history_length}")
    if latent_dim <= 0:
      raise ValueError(f"latent_dim must be positive, got {latent_dim}")
    if not hidden_dims:
      raise ValueError("hidden_dims must contain at least one layer")
    dilations_tuple = tuple(velocity_conv_dilations)
    if not dilations_tuple or any(isinstance(d, bool) or type(d) is not int or d < 1 for d in dilations_tuple):
      raise ValueError(f"velocity_conv_dilations must be a non-empty sequence of positive ints, got {velocity_conv_dilations}")
    if (
      isinstance(actor_temporal_channels, bool)
      or type(actor_temporal_channels) is not int
      or actor_temporal_channels < 0
    ):
      raise ValueError(f"actor_temporal_channels must be a non-negative integer, got {actor_temporal_channels}")
    if isinstance(actor_temporal_dim, bool) or type(actor_temporal_dim) is not int or actor_temporal_dim < 0:
      raise ValueError(f"actor_temporal_dim must be a non-negative integer, got {actor_temporal_dim}")
    if (actor_temporal_channels > 0) != (actor_temporal_dim > 0):
      raise ValueError("actor_temporal_channels and actor_temporal_dim must both be zero or both be positive")
    if actor_temporal_channels > 0 and history_length < 2:
      raise ValueError("actor_temporal_channels > 0 requires history_length >= 2")
    if actor_temporal_mode not in ("pool6", "recent6_pool3"):
      raise ValueError(f"Unsupported actor_temporal_mode: {actor_temporal_mode}")

    self.input_dim = input_dim
    self.history_length = history_length
    self.flat_input_dim = input_dim * history_length
    self.latent_dim = latent_dim
    self.velocity_dim = velocity_dim
    self.predict_velocity = predict_velocity
    self.decouple_velocity_estimator = decouple_velocity_estimator
    self.velocity_conv_dilations = dilations_tuple
    if isinstance(aux_state_dim, bool) or not isinstance(aux_state_dim, int) or aux_state_dim < 0:
      raise ValueError(f"aux_state_dim must be a non-negative integer, got {aux_state_dim}")
    if not isinstance(actor_temporal_layernorm, bool):
      raise ValueError("actor_temporal_layernorm must be a boolean")
    if aux_state_dim > 0 and not decouple_velocity_estimator:
      raise ValueError("aux_state_dim > 0 requires decouple_velocity_estimator=True")
    self.actor_temporal_channels = actor_temporal_channels
    self.actor_temporal_dim = actor_temporal_dim
    self.actor_temporal_mode = actor_temporal_mode
    self.actor_temporal_layernorm = actor_temporal_layernorm
    self.aux_state_dim = aux_state_dim
    self.activation_name = activation.lower()

    self.obs_normalization = obs_normalization
    self.obs_normalizer: nn.Module
    if obs_normalization:
      self.obs_normalizer = EmpiricalNormalization(self.flat_input_dim)
    else:
      self.obs_normalizer = nn.Identity()

    if decouple_velocity_estimator:
      if not predict_velocity:
        raise ValueError("decouple_velocity_estimator requires predict_velocity=True")
      if input_dim != 47:
        raise ValueError(f"decouple_velocity_estimator expects 47D blind actor input, got {input_dim}")
      if history_length < 2:
        raise ValueError("decouple_velocity_estimator requires history_length >= 2")
      if velocity_conv_channels <= 0 or not velocity_hidden_dims:
        raise ValueError("velocity_conv_channels and velocity_hidden_dims must be positive and non-empty")
      act_cls = _ACTIVATIONS.get(activation.lower())
      if act_cls is None:
        raise ValueError(f"Unsupported activation for decoupled velocity estimator: {activation}")
      self.mlp = MLP(self.flat_input_dim, latent_dim, hidden_dims, activation)
      # Strip exogenous twist command [6:9] and phase clock [9:11] so the
      # velocity estimator relies exclusively on intrinsic 42D proprioception.
      self.proprio_dim = 42
      if obs_normalization:
        self.velocity_obs_normalizer: nn.Module = EmpiricalNormalization(self.proprio_dim)
      else:
        self.velocity_obs_normalizer = nn.Identity()
      if dilations_tuple == (1, 1):
        self.velocity_conv = nn.Sequential(
          nn.Conv1d(self.proprio_dim * 2, velocity_conv_channels, kernel_size=3, padding=1),
          act_cls(),
          nn.Conv1d(velocity_conv_channels, velocity_conv_channels, kernel_size=3, padding=1),
          act_cls(),
        )
      else:
        # Strict causal left-only padding avoids future-frame zero corruption at t = H - 1.
        conv_layers: list[nn.Module] = []
        for idx, dilation in enumerate(dilations_tuple):
          in_ch = self.proprio_dim * 2 if idx == 0 else velocity_conv_channels
          conv_layers.extend((
            nn.ConstantPad1d((2 * dilation, 0), 0.0),
            nn.Conv1d(in_ch, velocity_conv_channels, kernel_size=3, dilation=dilation, padding=0),
            act_cls(),
          ))
        self.velocity_conv = nn.Sequential(*conv_layers)
      self.velocity_mlp = MLP(
        self.proprio_dim + 3 * velocity_conv_channels, velocity_dim, velocity_hidden_dims, activation
      )
      if aux_state_dim > 0:
        aux_dims_tuple = tuple(int(d) for d in aux_hidden_dims)
        if not aux_dims_tuple or any(d <= 0 for d in aux_dims_tuple):
          raise ValueError(f"aux_hidden_dims must contain positive integers, got {aux_hidden_dims}")
        self.aux_state_mlp = MLP(
          self.proprio_dim + 3 * velocity_conv_channels, aux_state_dim, aux_dims_tuple, activation
        )
        self.aux_state_norm = nn.LayerNorm(aux_state_dim, elementwise_affine=False)
    else:
      output_dim = latent_dim + (velocity_dim if predict_velocity else 0)
      self.mlp = MLP(self.flat_input_dim, output_dim, hidden_dims, activation)

  def _flatten_input(self, observations: torch.Tensor) -> torch.Tensor:
    """Convert ``[B, H, D]`` or ``[B, H*D]`` input to ``[B, H*D]``."""
    if observations.ndim == 3:
      if observations.shape[1] != self.history_length or observations.shape[2] != self.input_dim:
        raise ValueError(
          f"Expected observations with shape [B, {self.history_length}, {self.input_dim}], "
          f"got {tuple(observations.shape)}"
        )
      return observations.reshape(observations.shape[0], self.flat_input_dim)

    if observations.ndim == 2:
      if observations.shape[1] != self.flat_input_dim:
        raise ValueError(
          f"Expected flattened observations with last dimension {self.flat_input_dim}, "
          f"got {tuple(observations.shape)}"
        )
      return observations

    raise ValueError(f"Expected a 2D or 3D observation tensor, got {tuple(observations.shape)}")

  def _extract_proprio_3d(self, observations: torch.Tensor) -> torch.Tensor:
    """Extract the 42D pure-proprioceptive history sequence [B, H, 42]."""
    obs_3d = self._flatten_input(observations).reshape(-1, self.history_length, self.input_dim)
    return torch.cat((obs_3d[..., :6], obs_3d[..., 11:]), dim=-1)

  def _extract_proprio_pooled(self, observations: torch.Tensor) -> torch.Tensor:
    """Compute causal TCN pooled features once from normalized 42D proprioception."""
    proprio = self._extract_proprio_3d(observations)
    norm_p = self.velocity_obs_normalizer(
      proprio.reshape(-1, self.proprio_dim)
    ).reshape(-1, self.history_length, self.proprio_dim)
    diff_p = torch.cat((torch.zeros_like(norm_p[:, :1, :]), norm_p[:, 1:, :] - norm_p[:, :-1, :]), dim=1)
    kin_seq = torch.cat((norm_p, diff_p), dim=-1).transpose(1, 2).contiguous()
    feat = self.velocity_conv(kin_seq)
    short_w = min(6, self.history_length)
    return torch.cat(
      (norm_p[:, -1, :], feat[:, :, -1], feat[:, :, -short_w:].mean(dim=-1), feat.mean(dim=-1)),
      dim=-1,
    )

  def _predict_decoupled_velocity(self, observations: torch.Tensor) -> torch.Tensor:
    """Predict body linear velocity from temporal proprioception and step deltas."""
    return self.velocity_mlp(self._extract_proprio_pooled(observations))

  def _forward_raw(self, observations: torch.Tensor) -> torch.Tensor:
    flat_observations = self._flatten_input(observations)
    normalized_observations = self.obs_normalizer(flat_observations)
    return self.mlp(normalized_observations)

  def encode(self, observations: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Return optional velocity prediction and normalized latent."""
    output = self._forward_raw(observations)
    if self.decouple_velocity_estimator:
      velocity: torch.Tensor | None = self._predict_decoupled_velocity(observations)
      latent = F.normalize(output, dim=-1, p=2)
      return velocity, latent
    if self.predict_velocity:
      velocity = output[..., : self.velocity_dim]
      latent = output[..., self.velocity_dim :]
    else:
      velocity = None
      latent = output
    latent = F.normalize(latent, dim=-1, p=2)
    return velocity, latent

  def encode_all(
    self, observations: torch.Tensor
  ) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor | None]:
    """Return optional velocity prediction, normalized latent, and optional raw aux state."""
    output = self._forward_raw(observations)
    if self.decouple_velocity_estimator:
      pooled = self._extract_proprio_pooled(observations)
      velocity: torch.Tensor | None = self.velocity_mlp(pooled)
      latent = F.normalize(output, dim=-1, p=2)
      aux_raw = self.aux_state_mlp(pooled) if self.aux_state_dim > 0 else None
      return velocity, latent, aux_raw
    if self.predict_velocity:
      velocity = output[..., : self.velocity_dim]
      latent = output[..., self.velocity_dim :]
    else:
      velocity = None
      latent = output
    latent = F.normalize(latent, dim=-1, p=2)
    return velocity, latent, None

  def policy_features(self, observations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return source velocity and latent features for the actor."""
    if not self.predict_velocity:
      raise RuntimeError("policy_features() requires a source encoder with predict_velocity=True")
    velocity, latent = self.encode(observations)
    assert velocity is not None
    return velocity, latent

  def policy_features_all(
    self, observations: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Return source velocity, latent, and LayerNorm-normalized aux features for the actor."""
    if not self.predict_velocity:
      raise RuntimeError("policy_features_all() requires a source encoder with predict_velocity=True")
    velocity, latent, aux_raw = self.encode_all(observations)
    assert velocity is not None
    aux_norm = self.aux_state_norm(aux_raw) if aux_raw is not None else None
    return velocity, latent, aux_norm

  def forward(self, observations: torch.Tensor) -> torch.Tensor:
    """Return the normalized latent embedding."""
    return self.encode(observations)[1]

  @torch.no_grad()
  def update_normalization(self, observations: torch.Tensor) -> None:
    """Update the encoder's running observation statistics."""
    if not self.obs_normalization:
      return
    flat_observations = self._flatten_input(observations)
    normalization = self.obs_normalizer
    assert isinstance(normalization, EmpiricalNormalization)
    normalization.update(flat_observations)
    if self.decouple_velocity_estimator:
      vel_norm = self.velocity_obs_normalizer
      assert isinstance(vel_norm, EmpiricalNormalization)
      vel_norm.update(self._extract_proprio_3d(observations).reshape(-1, self.proprio_dim))
