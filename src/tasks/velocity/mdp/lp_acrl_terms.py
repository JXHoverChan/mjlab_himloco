"""mjlab lifecycle adapters for the independent HIM LP-ACRL task."""
from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
import math

import torch

from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand, UniformVelocityCommandCfg

from .epte import EpteAccumulator
from .lp_acrl import LearningProgressSampler, terrain_names, episode_score


def _contract_value(value):
  if is_dataclass(value):
    return {"type": type(value).__module__ + "." + type(value).__qualname__,
            **{f.name: _contract_value(getattr(value, f.name)) for f in fields(value)}}
  if isinstance(value, slice):
    return {"slice": [_contract_value(x) for x in (value.start, value.stop, value.step)]}
  if callable(value):
    return value.__module__ + "." + value.__qualname__
  if isinstance(value, dict):
    return {str(k): _contract_value(v) for k, v in value.items()}
  if isinstance(value, (tuple, list)):
    return [_contract_value(x) for x in value]
  if value is None or isinstance(value, (bool, int, str)):
    return value
  if isinstance(value, float) and math.isfinite(value):
    return value
  raise TypeError(f"Unsupported value in LP task contract: {type(value)}")


def controller(env):
  return env.curriculum_manager.get_term_cfg("lp_acrl").func


class LpAcrlCurriculum:
  def __init__(self, cfg, env):
    self.env = env
    self.settings = env.cfg.lp_acrl
    env.cfg.validate_task_geometry()
    if not env.cfg.auto_reset:
      raise ValueError("LP training requires the normal automatic reset lifecycle")
    generator = env.cfg.scene.terrain.terrain_generator
    if tuple(generator.sub_terrains) != terrain_names(self.settings):
      raise ValueError("LP task terrain column order does not match catalogue")
    if generator.size != (self.settings.patch_size, self.settings.patch_size):
      raise ValueError("LP patch size and generated map differ")
    self.terrain_bank = None
    if self.settings.terrain_representation == "bank":
      from src.terrain_bank import TaskTerrainBank
      if generator.num_rows != 1 or not generator.curriculum:
        raise ValueError("Bank terrain requires one physical row and logical difficulty resources")
      self.terrain_bank = TaskTerrainBank(env, ray_bvh_leaf_size=env.cfg.terrain_ray_bvh_leaf_size)
      env._task_terrain_bank = self.terrain_bank
    elif generator.num_rows != self.settings.levels or not generator.curriculum:
      raise ValueError("Atlas tasks require one static terrain column per type and one row per level")
    self.initial_states = None
    if self.settings.initial_state_profile == "terrain_poses_v1":
      from src.terrain_initial_states import TerrainInitialStates
      self.initial_states = TerrainInitialStates(env, self.terrain_bank)
    context = {"generator": _contract_value(generator), "step_dt": env.step_dt,
               "planned_steps": env.max_episode_length,
               "scale_rewards_by_dt": env.cfg.scale_rewards_by_dt,
               "rewards": _contract_value(env.cfg.rewards),
               "commands": _contract_value(env.cfg.commands),
               "events": _contract_value(env.cfg.events),
               "terminations": _contract_value(env.cfg.terminations),
               "critic_observations": _contract_value(env.cfg.observations["critic"]),
               "actor_history": env.cfg.observations["actor"].history_length}
    if self.terrain_bank is not None:
      context["terrain_bank"] = self.terrain_bank.provenance()
    if self.initial_states is not None:
      context["initial_states"] = self.initial_states.signature
    self.sampler = LearningProgressSampler(self.settings, seed=env.cfg.seed or 0, context=context)
    self.stats = EpteAccumulator(env.num_envs, env.max_episode_length, env.device, self.settings.epte)
    self.task_ids = torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device)
    self.commands = torch.zeros(env.num_envs, 3, device=env.device)
    self.axis_error_sum = torch.zeros(env.num_envs, 2, device=env.device)
    self._levels = torch.tensor([t.level for t in self.sampler.tasks], device=env.device)
    self._types = torch.tensor([terrain_names(self.settings).index(t.terrain) for t in self.sampler.tasks], device=env.device)
    print(f"[LP-ACRL] {len(self.sampler.tasks)} joint tasks; "
          f"all tasks eligible from startup; score="
          f"{'1-EPTE-SP' if self.settings.use_epte_sp else 'episode_return/scale'}; "
          f"{env.max_episode_length} steps/episode; patch={generator.size}")

  def record_step(self):
    robot = self.env.scene["robot"]
    self.stats.update(robot.data.root_link_lin_vel_b[:, :2], robot.data.root_link_ang_vel_b[:, 2],
                      self.env.command_manager.get_command("twist"),
                      self.env.termination_manager.terminated, self.env.reward_buf)
    term = self.env.command_manager.get_term("twist")
    axis_error = (robot.data.root_link_lin_vel_b[:, :2] - self.env.command_manager.get_command("twist")[:, :2]).abs()
    valid = self.stats.active & ~self.env.termination_manager.terminated
    self.axis_error_sum += torch.where(valid[:, None], axis_error, 0)
    for axis, name in enumerate(("error_vel_x", "error_vel_y")):
      if name not in term.metrics:
        term.metrics[name] = torch.zeros(self.env.num_envs, device=self.env.device)
      term.metrics[name][:] = self.axis_error_sum[:, axis] / self.stats.valid_steps.clamp(min=1)
    count = self.stats.valid_steps.clamp(min=1)
    term.metrics["error_vel_xy"][:] = (self.stats.raw_sum[:, 0] / count).float()
    term.metrics["error_vel_yaw"][:] = (self.stats.raw_sum[:, 1] / count).float()
    return self.stats.errors().mean(-1).float()

  def __call__(self, env, env_ids):
    settings = self.settings
    if env_ids is None or isinstance(env_ids, slice):
      env_ids = torch.arange(env.num_envs, device=env.device)
    # Initial/manual resets allocate a task but are not episodes in the windows.
    complete = self.stats.active[env_ids] & (env.termination_manager.terminated[env_ids] |
                env.termination_manager.time_outs[env_ids]) & (self.stats.elapsed[env_ids] > 0)
    ended = env_ids[complete]
    summary = {}
    if len(ended):
      result = self.stats.finish(ended, env.termination_manager.terminated[ended])
      scores = episode_score(result, settings)
      self.sampler.submit(self.task_ids[ended].cpu(), scores.cpu())
      summary = {"episode_score": float(scores.mean()), "epte_sp": float(result["joint"].mean()),
                 "episode_return": float(result["episode_return"].mean())}
    ids, commands = self.sampler.sample(len(env_ids))
    self.task_ids[env_ids] = ids.to(env.device)
    self.commands[env_ids] = commands.to(env.device)
    selected = self.task_ids[env_ids]
    terrain = env.scene.terrain
    levels, types = self._levels[selected], self._types[selected]
    if self.terrain_bank is not None:
      self.terrain_bank.activate(env_ids, levels, types)
    else:
      terrain.terrain_levels[env_ids], terrain.terrain_types[env_ids] = levels, types
      terrain.env_origins[env_ids] = terrain.terrain_origins[levels, types]
    self.stats.clear(env_ids)
    self.axis_error_sum[env_ids] = 0
    return {**summary, "use_epte_sp": float(settings.use_epte_sp),
            "ready": float(self.sampler.ready), "complete_episodes": float(self.sampler.clock),
            "active_tasks": float(len(self.sampler.tasks)),
            "tasks_with_progress_estimate": float(
              (self.sampler.windows >= 2).sum()
            ),
            **self.sampler.sampling_diagnostics()}

  def reset(self, env_ids=None):
    # Curriculum.compute already settled old episodes and allocated new tasks.
    # Metrics/reset hooks must not wipe that identity or submit a second score.
    pass

  def state_dict(self):
    return self.sampler.state_dict()

  def load_state_dict(self, state):
    self.sampler.load_state_dict(state)
    self.stats.clear(slice(None), activate=False)
    self.task_ids.fill_(-1)
    self.axis_error_sum.zero_()


def record_lp_acrl_step(env):
  return controller(env).record_step()


def lp_episode_return(env):
  return controller(env).stats.episode_return.float()


def out_of_task_patch(env):
  cfg = env.cfg.lp_acrl
  delta = env.scene["robot"].data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
  return (delta.abs() >= cfg.patch_size / 2 - cfg.border_margin).any(-1)


class LpTaskVelocityCommand(UniformVelocityCommand):
  def compute(self, dt, env_ids=None):
    # Commands are episode-scoped: only CommandManager.reset samples a task.
    # Do not approximate this by a very long resampling timer.
    self._update_command(env_ids)

  def _update_metrics(self):
    # The pre-reset metric callback records true episode averages. The base
    # command divides by timer duration, which is deliberately not an episode.
    pass

  def _resample_command(self, env_ids):
    state = controller(self._env)
    self.vel_command_b[env_ids] = state.commands[env_ids]
    self.is_standing_env[env_ids] = (state.commands[env_ids] == 0).all(-1)
    for flag in (self.is_heading_env, self.is_world_env, self.is_forward_env):
      flag[env_ids] = False


@dataclass(kw_only=True)
class LpTaskVelocityCommandCfg(UniformVelocityCommandCfg):
  def build(self, env):
    return LpTaskVelocityCommand(self, env)


class LpPreparedStartVelocityCommand(LpTaskVelocityCommand):
  """An episode's sampled body-frame target, after a zero-command interval."""

  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    lower, upper = cfg.preparation_seconds
    self._first_step = math.ceil(lower / env.step_dt)
    self._last_step = math.floor(upper / env.step_dt)
    if not 0 <= self._first_step <= self._last_step < env.max_episode_length:
      raise ValueError("Preparation must contain a control tick and leave time for motion")
    self._onset_steps = torch.zeros_like(env.episode_length_buf)
    self._target = torch.zeros_like(self.vel_command_b)
    self._target_standing = torch.ones_like(self.is_standing_env)
    self._generator = torch.Generator(device=self.device).manual_seed(env.cfg.seed or 0)

  def _resample_command(self, env_ids):
    super()._resample_command(env_ids)
    self._target[env_ids] = self.vel_command_b[env_ids]
    self._target_standing[env_ids] = self.is_standing_env[env_ids]
    onset = torch.randint(self._first_step, self._last_step + 1, (len(env_ids),),
                          generator=self._generator, device=self.device)
    self._onset_steps[env_ids] = onset
    # Manager reset calls this before clearing the old episode's tick counter.
    self._publish_target(env_ids, onset == 0)

  def _publish_target(self, ids, started):
    self.vel_command_b[ids] = torch.where(started.unsqueeze(-1), self._target[ids], 0.)
    self.is_standing_env[ids] = ~started | self._target_standing[ids]

  def _update_command(self, env_ids=None):
    ids = slice(None) if env_ids is None else env_ids
    self._publish_target(ids, self._env.episode_length_buf[ids] >= self._onset_steps[ids])


@dataclass(kw_only=True)
class LpPreparedStartVelocityCommandCfg(LpTaskVelocityCommandCfg):
  preparation_seconds: tuple[float, float]

  def __post_init__(self):
    super().__post_init__()
    lower, upper = self.preparation_seconds
    if not (math.isfinite(lower) and math.isfinite(upper) and 0 <= lower <= upper):
      raise ValueError("Preparation seconds must be finite, nonnegative and ordered")

  def build(self, env):
    return LpPreparedStartVelocityCommand(self, env)


def reset_root_from_terrain_poses(env, env_ids, pose_range, velocity_range):
  """All commands share the same terrain-aware initial distribution."""
  del pose_range
  if velocity_range:
    raise ValueError("terrain_poses_v1 uses the configured default root velocity")
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  state = controller(env)
  if state.initial_states is None:
    raise RuntimeError("Terrain initial-state distribution was not authored")
  state.initial_states.reset(env_ids, state.sampler)
