"""LP training must not reward states the fixed locomotion test calls failures.

Contact history also retains transient substep impacts. Pure-HIM configuration is
not silently redefined by changing this independent LP experiment family.
"""
from copy import deepcopy
import math
from types import SimpleNamespace

import pytest
import torch

from src.tasks.velocity.config.go2.env_cfgs import (
  HIMloco_Go2_env_cfg, HIMloco_Go2_LPACRL_env_cfg,
)
from src.tasks.velocity.mdp.lp_acrl import LearningProgressSampler
from src.tasks.velocity.mdp.lp_acrl_terms import _contract_value


class Scene(dict):
  pass


def failure_fixture(cfg, angles, latest_force):
  n = len(angles)
  angles = torch.deg2rad(torch.tensor(angles))
  gravity = torch.zeros(n, 3)
  gravity[:, 1], gravity[:, 2] = torch.sin(angles), -torch.cos(angles)
  force = torch.zeros(n, 4, 1, 3)
  force[:, 0, 0, 2] = torch.tensor(latest_force)
  history = force.squeeze(2).unsqueeze(2).repeat(1, 1, cfg.decimation, 1)
  scene = Scene(robot=SimpleNamespace(data=SimpleNamespace(
    projected_gravity_b=gravity, root_link_pos_w=torch.zeros(n, 3))),
    thigh_ground_touch=SimpleNamespace(data=SimpleNamespace(
      force=force, force_history=history, found=force.squeeze(2).norm(dim=-1)>0)),
    leg_self_contact=SimpleNamespace(data=SimpleNamespace(
      force=torch.zeros_like(force), force_history=torch.zeros_like(history),
      found=torch.zeros(n, 4, dtype=torch.bool))))
  scene.env_origins = torch.zeros(n, 3)
  return SimpleNamespace(cfg=cfg, scene=scene, num_envs=n, device='cpu',
                         episode_length_buf=torch.zeros(n), max_episode_length=1000)


def training_failures(env):
  return torch.stack([term.func(env, **term.params)
                      for term in env.cfg.terminations.values() if not term.time_out]).any(0)


@pytest.mark.parametrize('play', [False, True])
def test_lp_explicit_failure_limits_and_pure_him_separation(play):
  cfg = HIMloco_Go2_LPACRL_env_cfg(play=play)
  tilt = cfg.terminations['fell_over']
  assert not tilt.time_out
  assert tilt.params['limit_angle'] == math.radians(70.)
  contact = cfg.terminations['illegal_contact_1']
  assert not contact.time_out
  assert contact.params['force_threshold'] == 1.
  # Preserve the historical pure-HIM task, rather than globally changing it.
  pure = HIMloco_Go2_env_cfg(play=play)
  assert 'fell_over' not in pure.terminations
  assert 'force_threshold' not in pure.terminations['illegal_contact_1'].params
  assert cfg.terminations['leg_self_collision'].params['force_threshold'] == 0.


def test_actual_lp_term_functions_reject_benchmark_failure_counterexamples():
  cfg = HIMloco_Go2_LPACRL_env_cfg()
  env = failure_fixture(cfg, [0., 69.9, 70.1, 180., 0., 0., 0., 71.],
                        [0., 0., 0., 0., 1., 2., 11., 2.])
  # Independent specification: >70 degrees or >1 N fails, exactly 1 N does not.
  assert training_failures(env).tolist() == [False, False, True, True, False, True, True, True]


def test_transient_thigh_contact_is_not_lost_at_control_boundary():
  cfg = HIMloco_Go2_LPACRL_env_cfg()
  env = failure_fixture(cfg, [0., 0.], [0., 0.])
  env.scene['thigh_ground_touch'].data.force_history[0, 0, 0, 2] = 2.
  assert training_failures(env).tolist() == [True, False]


def test_corrected_failure_contract_rejects_old_course_state():
  cfg = HIMloco_Go2_LPACRL_env_cfg()
  assert 'fell_over' in cfg.terminations
  corrected = {'terminations': _contract_value(cfg.terminations)}
  previous_terms = deepcopy(cfg.terminations)
  previous_terms.pop('fell_over')
  previous_terms['illegal_contact_1'].params.pop('force_threshold')
  previous = {'terminations': _contract_value(previous_terms)}
  saved = LearningProgressSampler(cfg.lp_acrl, context=previous).state_dict()
  new = LearningProgressSampler(cfg.lp_acrl, context=corrected)
  with pytest.raises(ValueError, match='contract mismatch'):
    new.load_state_dict(saved)


def test_real_failure_flag_reaches_terminal_reward_and_lp_failure_tail():
  from src.tasks.velocity.mdp.epte import EpteAccumulator
  cfg = HIMloco_Go2_LPACRL_env_cfg()
  env = failure_fixture(cfg, [71., 0.], [0., 0.])
  failed = training_failures(env)
  env.termination_manager = SimpleNamespace(
    terminated=failed, time_outs=torch.zeros_like(failed))
  reward = cfg.rewards['is_terminated']
  assert reward.weight < 0.
  assert reward.func(env, **reward.params).tolist() == [True, False]
  stats = EpteAccumulator(2, planned_steps=4)
  stats.clear(slice(None))
  stats.update(torch.zeros(2, 2), torch.zeros(2), torch.zeros(2, 3), failed)
  for _ in range(3):
    stats.update(torch.zeros(2, 2), torch.zeros(2), torch.zeros(2, 3),
                 torch.zeros_like(failed), mask=~failed)
  result = stats.finish(torch.arange(2), failed)
  # Perfect velocity on the failure frame must not disguise the fallen state.
  assert result['joint'].tolist() == [1., 0.]


def test_opt_in_lp_body_ground_contact_uses_whole_substep_history():
  from dataclasses import replace

  old = HIMloco_Go2_LPACRL_env_cfg()
  cfg = replace(old, terminate_body_ground_contact=True)
  # Only the three trunk collision shapes; hip, calf, foot, and leg-on-leg
  # contact are not included in this new failure rule.
  sensor = next(s for s in cfg.scene.sensors if s.name == 'body_ground_touch')
  assert sensor.primary.mode == 'geom' and sensor.primary.entity == 'robot'
  assert sensor.primary.pattern == ('base1_collision', 'base2_collision', 'base3_collision')
  assert sensor.secondary.mode == 'body' and sensor.secondary.pattern == 'terrain'
  assert sensor.history_length == cfg.decimation
  term = cfg.terminations['body_ground_contact']
  assert not term.time_out
  env = failure_fixture(cfg, [0., 0., 0., 0.], [0., 0., 0., 0.])
  forces = torch.zeros(4, 3, cfg.decimation, 3)
  forces[0, 2, -1, 2] = 2.  # Gone by the most recent physics substep.
  forces[2, 1, 0, 1] = -3.
  env.scene[sensor.name] = SimpleNamespace(data=SimpleNamespace(force_history=forces))
  assert training_failures(env).tolist() == [True, False, True, False]
  for legacy in (old, replace(cfg, terminate_body_ground_contact=False), HIMloco_Go2_env_cfg()):
    assert 'body_ground_contact' not in legacy.terminations
    assert 'body_ground_touch' not in {s.name for s in legacy.scene.sensors}
  assert sum(s.name == sensor.name for s in replace(cfg).scene.sensors) == 1
  assert set(cfg.terminations) - {'body_ground_contact'} == set(old.terminations)
  assert _contract_value(cfg.observations['actor']) == _contract_value(old.observations['actor'])


def test_body_ground_failure_rule_does_not_load_legacy_course_statistics():
  from dataclasses import replace

  old = HIMloco_Go2_LPACRL_env_cfg()
  cfg = replace(old, terminate_body_ground_contact=True)
  state = LearningProgressSampler(old.lp_acrl, context={
    'terminations': _contract_value(old.terminations)}).state_dict()
  sampler = LearningProgressSampler(cfg.lp_acrl, context={
    'terminations': _contract_value(cfg.terminations)})
  with pytest.raises(ValueError, match='contract mismatch'):
    sampler.load_state_dict(state)
