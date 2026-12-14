"""Rollout storage extensions required by the HIM auxiliary objective."""

from __future__ import annotations

from collections.abc import Generator

from tensordict import TensorDict
import torch

from rsl_rl.storage import RolloutStorage


class HIMRolloutStorage(RolloutStorage):
  """Standard PPO storage plus aligned target, velocity, and optional CPU chunk staging."""

  class Transition(RolloutStorage.Transition):
    def __init__(self) -> None:
      super().__init__()
      self.next_target_observation: torch.Tensor | None = None
      self.velocity_target: torch.Tensor | None = None

    def clear(self) -> None:
      self.__init__()

  def __init__(
    self,
    training_type: str,
    num_envs: int,
    num_transitions_per_env: int,
    obs,
    actions_shape: tuple[int, ...] | list[int],
    target_obs_group: str,
    velocity_obs_group: str,
    device: str = "cpu",
    rollout_chunks: int = 1,
  ) -> None:
    if isinstance(rollout_chunks, bool) or type(rollout_chunks) is not int or rollout_chunks < 1:
      raise ValueError(f"rollout_chunks must be a positive int, got {rollout_chunks!r}")
    super().__init__(training_type, num_envs, num_transitions_per_env, obs, actions_shape, device)

    if target_obs_group not in obs:
      raise KeyError(f"Target observation group '{target_obs_group}' is not present in {list(obs.keys())}")
    if velocity_obs_group not in obs:
      raise KeyError(f"Velocity observation group '{velocity_obs_group}' is not present in {list(obs.keys())}")

    target = obs[target_obs_group]
    velocity = obs[velocity_obs_group]
    self.next_target_observations = torch.zeros(
      num_transitions_per_env,
      *target.shape,
      dtype=target.dtype,
      device=device,
    )
    self.velocity_targets = torch.zeros(
      num_transitions_per_env,
      *velocity.shape,
      dtype=velocity.dtype,
      device=device,
    )
    self.rollout_chunks = rollout_chunks
    self.chunk_samples = num_envs * num_transitions_per_env
    self.total_samples = rollout_chunks * self.chunk_samples
    self._committed_chunks = 0

    if rollout_chunks > 1:
      total = self.total_samples
      self._cpu_obs: dict[str, torch.Tensor] = {
        key: torch.empty(total, *value.shape[1:], dtype=value.dtype, device="cpu")
        for key, value in obs.items()
      }
      self._cpu_next_target_obs = torch.empty(total, *target.shape[1:], dtype=target.dtype, device="cpu")
      self._cpu_velocity_targets = torch.empty(total, *velocity.shape[1:], dtype=velocity.dtype, device="cpu")
      self._cpu_dones = torch.empty(total, 1, dtype=self.dones.dtype, device="cpu")
      self._cpu_actions = torch.empty(total, *actions_shape, dtype=self.actions.dtype, device="cpu")
      self._cpu_values = torch.empty(total, 1, dtype=self.values.dtype, device="cpu")
      self._cpu_returns = torch.empty(total, 1, dtype=self.returns.dtype, device="cpu")
      self._cpu_advantages = torch.empty(total, 1, dtype=self.advantages.dtype, device="cpu")
      self._cpu_actions_log_prob = torch.empty(total, 1, dtype=self.actions_log_prob.dtype, device="cpu")
      self._cpu_old_dist_params: tuple[torch.Tensor, ...] | None = None

  def add_transition(self, transition: Transition) -> None:
    super().add_transition(transition)
    assert transition.next_target_observation is not None
    assert transition.velocity_target is not None
    self.next_target_observations[self.step - 1].copy_(transition.next_target_observation)
    self.velocity_targets[self.step - 1].copy_(transition.velocity_target)

  def clear(self) -> None:
    self._committed_chunks = 0
    super().clear()

  def commit_chunk(self) -> None:
    """Copy a completed GPU rollout chunk into host RAM staging and reset chunk cursor."""
    if self.rollout_chunks <= 1:
      raise RuntimeError("commit_chunk() is only valid when rollout_chunks > 1")
    if self._committed_chunks >= self.rollout_chunks:
      raise RuntimeError(f"All {self.rollout_chunks} rollout chunks were already committed")
    if self.step != self.num_transitions_per_env:
      raise RuntimeError(
        f"Cannot commit incomplete rollout chunk: step={self.step}, expected={self.num_transitions_per_env}"
      )
    if self.distribution_params is None:
      raise RuntimeError("Cannot commit rollout chunk without distribution_params")

    lo = self._committed_chunks * self.chunk_samples
    hi = lo + self.chunk_samples
    for key, buf in self._cpu_obs.items():
      buf[lo:hi].copy_(self.observations[key].flatten(0, 1).detach().to("cpu"))
    self._cpu_next_target_obs[lo:hi].copy_(self.next_target_observations.flatten(0, 1).detach().to("cpu"))
    self._cpu_velocity_targets[lo:hi].copy_(self.velocity_targets.flatten(0, 1).detach().to("cpu"))
    self._cpu_dones[lo:hi].copy_(self.dones.flatten(0, 1).detach().to("cpu"))
    self._cpu_actions[lo:hi].copy_(self.actions.flatten(0, 1).detach().to("cpu"))
    self._cpu_values[lo:hi].copy_(self.values.flatten(0, 1).detach().to("cpu"))
    self._cpu_returns[lo:hi].copy_(self.returns.flatten(0, 1).detach().to("cpu"))
    self._cpu_advantages[lo:hi].copy_(self.advantages.flatten(0, 1).detach().to("cpu"))
    self._cpu_actions_log_prob[lo:hi].copy_(self.actions_log_prob.flatten(0, 1).detach().to("cpu"))

    flat_dist = tuple(p.flatten(0, 1).detach().to("cpu") for p in self.distribution_params)
    if self._cpu_old_dist_params is None:
      self._cpu_old_dist_params = tuple(
        torch.empty(self.total_samples, *p.shape[1:], dtype=p.dtype, device="cpu")
        for p in flat_dist
      )
    for dst, src in zip(self._cpu_old_dist_params, flat_dist, strict=True):
      dst[lo:hi].copy_(src)

    self._committed_chunks += 1
    super().clear()

  def finalize_chunks(self, *, normalize_advantages: bool = True) -> None:
    """Validate all rollout chunks arrived and globally standardize advantages if enabled."""
    if self.rollout_chunks <= 1:
      return
    if self._committed_chunks != self.rollout_chunks:
      raise RuntimeError(
        f"Expected {self.rollout_chunks} committed rollout chunks, got {self._committed_chunks}"
      )
    if normalize_advantages:
      mean = self._cpu_advantages.mean()
      std = self._cpu_advantages.std()
      self._cpu_advantages = (self._cpu_advantages - mean) / (std + 1e-8)

  def mini_batch_generator(
    self,
    num_mini_batches: int,
    num_epochs: int = 8,
    gradient_accumulation_steps: int = 1,
  ) -> Generator[RolloutStorage.Batch, None, None]:
    if self.training_type != "rl":
      raise ValueError("This function is only available for reinforcement learning training.")
    if (
      isinstance(gradient_accumulation_steps, bool)
      or type(gradient_accumulation_steps) is not int
      or gradient_accumulation_steps < 1
    ):
      raise ValueError(
        f"gradient_accumulation_steps must be a positive int, got {gradient_accumulation_steps!r}"
      )

    total_micro_batches = num_mini_batches * gradient_accumulation_steps

    if self.rollout_chunks > 1:
      if self._committed_chunks != self.rollout_chunks:
        raise RuntimeError(
          f"Rollout chunks must be finalized before mini_batch_generator "
          f"({self._committed_chunks}/{self.rollout_chunks})"
        )
      if self.total_samples % total_micro_batches != 0:
        raise ValueError(
          f"total_samples={self.total_samples} is not divisible by "
          f"num_mini_batches*gradient_accumulation_steps={total_micro_batches}"
        )
      assert self._cpu_old_dist_params is not None
      micro_batch_size = self.total_samples // total_micro_batches
      indices = torch.randperm(total_micro_batches * micro_batch_size, requires_grad=False, device="cpu")

      for _ in range(num_epochs):
        for i in range(total_micro_batches):
          start = i * micro_batch_size
          stop = (i + 1) * micro_batch_size
          batch_idx = indices[start:stop]
          obs_td = TensorDict(
            {
              key: tensor[batch_idx].to(self.device, non_blocking=True)
              for key, tensor in self._cpu_obs.items()
            },
            batch_size=[micro_batch_size],
            device=self.device,
          )
          batch = RolloutStorage.Batch(
            observations=obs_td,
            actions=self._cpu_actions[batch_idx].to(self.device, non_blocking=True),
            values=self._cpu_values[batch_idx].to(self.device, non_blocking=True),
            advantages=self._cpu_advantages[batch_idx].to(self.device, non_blocking=True),
            returns=self._cpu_returns[batch_idx].to(self.device, non_blocking=True),
            old_actions_log_prob=self._cpu_actions_log_prob[batch_idx].to(self.device, non_blocking=True),
            old_distribution_params=tuple(
              p[batch_idx].to(self.device, non_blocking=True) for p in self._cpu_old_dist_params
            ),
            dones=self._cpu_dones[batch_idx].to(self.device, non_blocking=True),
          )
          batch.next_target_observations = self._cpu_next_target_obs[batch_idx].to(self.device, non_blocking=True)
          batch.velocity_targets = self._cpu_velocity_targets[batch_idx].to(self.device, non_blocking=True)
          yield batch
      return

    batch_size = self.num_envs * self.num_transitions_per_env
    if gradient_accumulation_steps > 1 and batch_size % total_micro_batches != 0:
      raise ValueError(
        f"batch_size={batch_size} is not divisible by "
        f"num_mini_batches*gradient_accumulation_steps={total_micro_batches}"
      )
    micro_batch_size = batch_size // total_micro_batches
    indices = torch.randperm(total_micro_batches * micro_batch_size, requires_grad=False, device=self.device)

    observations = self.observations.flatten(0, 1)
    next_target_observations = self.next_target_observations.flatten(0, 1)
    velocity_targets = self.velocity_targets.flatten(0, 1)
    dones = self.dones.flatten(0, 1)
    actions = self.actions.flatten(0, 1)
    values = self.values.flatten(0, 1)
    returns = self.returns.flatten(0, 1)
    old_actions_log_prob = self.actions_log_prob.flatten(0, 1)
    advantages = self.advantages.flatten(0, 1)
    old_distribution_params = tuple(p.flatten(0, 1) for p in self.distribution_params)  # type: ignore

    for _ in range(num_epochs):
      for i in range(total_micro_batches):
        start = i * micro_batch_size
        stop = (i + 1) * micro_batch_size
        batch_idx = indices[start:stop]
        batch = RolloutStorage.Batch(
          observations=observations[batch_idx],
          actions=actions[batch_idx],
          values=values[batch_idx],
          advantages=advantages[batch_idx],
          returns=returns[batch_idx],
          old_actions_log_prob=old_actions_log_prob[batch_idx],
          old_distribution_params=tuple(p[batch_idx] for p in old_distribution_params),
          dones=dones[batch_idx],
        )
        batch.next_target_observations = next_target_observations[batch_idx]
        batch.velocity_targets = velocity_targets[batch_idx]
        yield batch
