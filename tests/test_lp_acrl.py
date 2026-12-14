"""Pure metric/sampler contracts and separation from the existing HIM task."""
from dataclasses import asdict, replace
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from src.tasks.velocity.mdp.epte import EpteAccumulator, EpteConfig, tracking_errors
from src.tasks.velocity.mdp.lp_acrl import (
  COMMAND_TASKS, LearningProgressSampler, LpAcrlConfig, digest, sample_commands, task_catalogue,
)


def test_lp_train_does_not_randomize_initial_physical_episode_length():
  from scripts.train import _randomize_initial_episode_lengths
  from src.tasks.velocity.config.go2.env_cfgs import (
    HIMloco_Go2_env_cfg, HIMloco_Go2_LPACRL_env_cfg,
  )

  assert _randomize_initial_episode_lengths(HIMloco_Go2_env_cfg()) is True
  assert _randomize_initial_episode_lengths(HIMloco_Go2_LPACRL_env_cfg()) is False


def test_pure_import_has_no_mjlab_or_task_registration():
  subprocess.run([sys.executable, '-c',
    "import sys; from src.tasks.velocity.mdp.epte import EpteConfig; "
    "from src.tasks.velocity.mdp.lp_acrl import LearningProgressSampler; "
    "assert 'mjlab' not in sys.modules; assert 'src.tasks.velocity.config.go2' not in sys.modules"], check=True)


def test_error_normalization_zero_commands_and_cap():
  raw, relative, capped = tracking_errors(torch.tensor([[.1, 0], [0., 0.]]),
                                         torch.tensor([.1, 2.]), torch.tensor([[0., 0., 0.], [2., 0., 1.]]))
  torch.testing.assert_close(relative, torch.tensor([[.5, .5], [1., 1.]]))
  _, relative, capped = tracking_errors(torch.tensor([[9., 0.]]), torch.tensor([5.]), torch.zeros(1, 3))
  assert relative.min() > 1 and (capped == 1).all()


def test_failure_tail_and_terminal_frame_not_reset_state():
  acc = EpteAccumulator(2, 4)
  acc.clear(slice(None))
  for step in range(4):
    active = torch.tensor([step < 2, True])
    acc.update(torch.zeros(2, 2), torch.zeros(2), torch.zeros(2, 3),
               torch.tensor([step == 1, False]), torch.ones(2), mask=active)
  result = acc.finish(torch.arange(2), torch.tensor([True, False]))
  torch.testing.assert_close(result['joint'], torch.tensor([.75, 0.], dtype=torch.float64))
  assert result['valid_steps'].tolist() == [1, 4]
  assert result['episode_return'].tolist() == [2., 4.]
  acc.clear(torch.tensor([0]))
  with pytest.raises(ValueError):
    acc.finish(torch.tensor([0]), torch.tensor([True]))


def test_numerical_errors_are_invalid_not_replaced():
  acc = EpteAccumulator(1, 2)
  acc.clear(slice(None))
  acc.update(torch.tensor([[float('nan'), 0.]]), torch.zeros(1), torch.zeros(1, 3), torch.ones(1, dtype=torch.bool))
  with pytest.raises(FloatingPointError):
    acc.finish(torch.tensor([0]), torch.tensor([True]))


def test_no_partial_timeout_scoring_and_no_rollout_resets():
  acc = EpteAccumulator(1, 1000)
  acc.clear(slice(None))
  for _ in range(48):
    acc.update(torch.zeros(1, 2), torch.zeros(1), torch.zeros(1, 3), torch.zeros(1, dtype=torch.bool))
  assert acc.valid_steps.item() == 48
  with pytest.raises(ValueError):
    acc.finish(torch.tensor([0]), torch.tensor([False]))


def test_catalogue_and_command_shells():
  assert len(task_catalogue()) == 854
  tasks = task_catalogue()
  assert len(set(tasks)) == 854
  assert all(t.level == 0 for t in tasks if t.terrain == 'flat')
  ids = torch.arange(14).repeat_interleave(200)
  values = sample_commands(ids, torch.Generator().manual_seed(42))
  for i, (mode, lo, hi) in enumerate(COMMAND_TASKS):
    selected = values[ids == i]
    if mode == 'standing':
      assert not selected.any()
    elif mode == 'combined':
      caps = torch.stack((torch.where(selected[:, 0] >= 0, 2.5, 1.5),
                          torch.full((len(selected),), 1.5), torch.full((len(selected),), 1.5)), -1)
      rho = (selected.abs() / caps).amax(-1)
      assert ((rho > lo) & (rho <= hi)).all()
    else:
      axis = {'forward': 0, 'backward': 0, 'lateral': 1, 'yaw': 2}[mode]
      speed = selected[:, axis]
      assert ((speed.abs() >= lo) & (speed.abs() <= hi)).all()
      assert (selected != 0).sum() == len(selected)
      if mode == 'forward':
        assert (speed > 0).all()
      elif mode == 'backward':
        assert (speed < 0).all()
      else:
        assert (speed > 0).any() and (speed < 0).any()


def test_progress_cold_start_windows_direction_and_async_update():
  sampler = LearningProgressSampler(LpAcrlConfig(
    window_size=2,
    levels=2,
  ))
  n = len(sampler.tasks)
  sampler.submit(torch.arange(n).repeat_interleave(2), torch.full((n * 2,), .4))
  assert not sampler.ready
  torch.testing.assert_close(sampler.probabilities, torch.full((n,), 1/n, dtype=torch.float64))
  sampler.submit(torch.arange(n).repeat_interleave(2), torch.full((n * 2,), .6))
  assert sampler.ready
  sampler.submit([0, 0, 1, 1], [.9, .9, .1, .1])
  assert sampler.progress[0] > 0 and sampler.progress[1] < 0
  assert sampler.probabilities[0] > sampler.probabilities[1]
  previous = sampler.progress.clone()
  sampler.submit([0], [.5])
  torch.testing.assert_close(previous, sampler.progress)
  assert sampler.partial_count[0] == 1


def test_checkpoint_roundtrip_and_mismatched_signal_rejected():
  cfg = LpAcrlConfig(
    window_size=2,
  )
  a = LearningProgressSampler(cfg)
  a.submit([0, 1, 0, 0, 1], [.1, .5, .2, .7, .8])
  state = a.state_dict()
  b = LearningProgressSampler(cfg, seed=999)
  b.load_state_dict(state)
  for left, right in zip(a.sample(99), b.sample(99)):
    torch.testing.assert_close(left, right)
  with pytest.raises(ValueError):
    LearningProgressSampler(replace(cfg, use_epte_sp=False)).load_state_dict(state)


def test_uniform_control_keeps_equal_sampling():
  sampler = LearningProgressSampler(LpAcrlConfig(
    sampling='uniform',
    window_size=1,
  ))
  n = len(sampler.tasks)
  sampler.submit(torch.arange(n).repeat(2), torch.cat((torch.zeros(n), torch.linspace(0, 1, n))))
  assert sampler.ready
  torch.testing.assert_close(sampler.probabilities, torch.full((n,), 1/n, dtype=torch.float64))


def test_all_catalogue_tasks_are_uniformly_sampleable_from_cold_start():
  production = LearningProgressSampler()
  assert len(production.tasks) == 854
  assert production.active_mask.all()
  torch.testing.assert_close(
    production.probabilities,
    torch.full((854,), 1 / 854, dtype=torch.float64),
  )

  sampler = LearningProgressSampler(LpAcrlConfig(levels=3, window_size=2), seed=7)
  n = len(sampler.tasks)
  assert n == 266
  assert not sampler.ready
  assert sampler.active_mask.all()
  torch.testing.assert_close(sampler.probabilities, torch.full((n,), 1 / n, dtype=torch.float64))

  # Sampling is supported on every terrain, level, and command task immediately;
  # no task is held at zero probability waiting for a hand-designed unlock.
  ids, _ = sampler.sample(8192)
  assert set(ids.tolist()) == set(range(n))
  assert {sampler.tasks[i].terrain for i in ids.tolist()} == {
    "flat", "pyramid_stairs", "pyramid_stairs_inv", "hf_pyramid_slope",
    "hf_pyramid_slope_inv", "random_rough", "wave_terrain",
  }

  # Partial cold-start data cannot make unobserved tasks ineligible or distort
  # the distribution before every task has two complete score windows.
  sampler.submit([0, 0], [.1, .1])
  assert not sampler.ready
  torch.testing.assert_close(sampler.probabilities, torch.full((n,), 1 / n, dtype=torch.float64))


def test_adaptive_probabilities_use_full_catalogue_after_all_progress_is_observed():
  sampler = LearningProgressSampler(LpAcrlConfig(levels=3, window_size=2))
  all_ids = torch.arange(len(sampler.tasks))
  n = len(all_ids)
  sampler.submit(all_ids.repeat_interleave(2), torch.full((2 * n,), .4))
  assert not sampler.ready
  torch.testing.assert_close(sampler.probabilities, torch.full((n,), 1 / n, dtype=torch.float64))

  sampler.submit(all_ids.repeat_interleave(2), torch.full((2 * n,), .6))
  assert sampler.ready
  sampler.submit([0, 0, 1, 1], [.9, .9, .1, .1])
  assert sampler.progress[0] > 0 and sampler.progress[1] < 0
  assert sampler.probabilities[0] > sampler.probabilities[1]
  assert torch.all(sampler.probabilities > 0)
  torch.testing.assert_close(sampler.probabilities.sum(), torch.tensor(1., dtype=torch.float64))
  assert sampler.probabilities[sampler.active_mask].sum() == sampler.probabilities.sum()


def test_v2_staged_checkpoint_migrates_to_full_catalogue():
  cfg = LpAcrlConfig(window_size=2)
  sampler = LearningProgressSampler(cfg)
  sampler.submit([0, 0], [.2, .2])
  state = sampler.state_dict()

  legacy_cfg = asdict(cfg)
  legacy_cfg.pop("command_profile", None)
  legacy_cfg.pop("terrain_profile", None)
  legacy_cfg.pop("command_reference", None)
  legacy_cfg.update(bootstrap_terrain_level=-1, bootstrap_command_band=0,
                    promotion_windows=2, promotion_min_progress=.02)
  legacy_contract = {
    "version": 2,
    "cfg": legacy_cfg,
    "context": None,
    "tasks": [asdict(task) for task in sampler.tasks],
    "commands": COMMAND_TASKS,
    "command_bands": (0, 1, 2, 3, 1, 2, 1, 2, 1, 2, 3, 2, 3, 3),
  }
  state["contract"] = legacy_contract
  state["contract_sha256"] = digest(legacy_contract)
  active = torch.zeros(len(sampler.tasks), dtype=torch.bool)
  active[0] = True  # v2 default opened only flat standing.
  state["active_mask"] = active
  state["stage"] = 0
  state["terrain_level"] = -1
  state["command_band"] = 0
  state["probabilities"] = active.to(torch.float64)

  restored = LearningProgressSampler(cfg, seed=123)
  assert restored.load_state_dict(state) is True
  assert restored.clock == 2
  assert restored.samples[0] == 2
  assert restored.active_mask.all()
  assert restored.probabilities.shape == (len(restored.tasks),)
  torch.testing.assert_close(
    restored.probabilities,
    torch.full((len(restored.tasks),), 1 / len(restored.tasks), dtype=torch.float64),
  )


def test_v3_checkpoint_roundtrip_and_mismatched_signal_rejected():
  cfg = LpAcrlConfig(window_size=2)
  a = LearningProgressSampler(cfg)
  a.submit([0, 1, 0, 0, 1], [.1, .5, .2, .7, .8])
  state = a.state_dict()
  b = LearningProgressSampler(cfg, seed=999)
  assert b.load_state_dict(state) is False
  for left, right in zip(a.sample(99), b.sample(99)):
    torch.testing.assert_close(left, right)
  with pytest.raises(ValueError):
    LearningProgressSampler(replace(cfg, use_epte_sp=False)).load_state_dict(state)


def test_uniform_control_keeps_equal_sampling_over_full_catalogue():
  sampler = LearningProgressSampler(LpAcrlConfig(sampling="uniform", window_size=1, levels=2))
  n = len(sampler.tasks)
  assert torch.all(sampler.probabilities > 0)
  sampler.submit(torch.arange(n).repeat(2), torch.cat((torch.zeros(n), torch.linspace(0, 1, n))))
  assert sampler.ready
  torch.testing.assert_close(sampler.probabilities, torch.full((n,), 1 / n, dtype=torch.float64))


def test_independent_configuration_and_switch_do_not_mutate_pure_him():
  from src.tasks.velocity.config.go2.env_cfgs import (
    HIMloco_Go2_env_cfg, HIMloco_Go2_LPACRL_env_cfg, HIMLpAcrlGo2EnvCfg,
  )
  pure = HIMloco_Go2_env_cfg()
  lp = HIMloco_Go2_LPACRL_env_cfg()
  lp_play = HIMloco_Go2_LPACRL_env_cfg(play=True)
  assert type(pure) is not HIMLpAcrlGo2EnvCfg
  assert not hasattr(pure, 'lp_acrl')
  assert pure.sim.broadphase is None
  assert lp.sim.broadphase == lp_play.sim.broadphase == 'nxn'
  assert list(pure.curriculum) == ['terrain_levels', 'command_vel']
  assert pure.observations['actor'].history_length == 6
  assert lp.observations['actor'].history_length == 5
  assert set(lp.curriculum) == {'lp_acrl'}
  assert lp.scene.terrain.terrain_generator.size == (128., 128.)
  assert 'leg_self_collision' in lp.terminations
  disabled = replace(lp, lp_acrl=replace(lp.lp_acrl, use_epte_sp=False))
  assert disabled.lp_acrl.use_epte_sp is False
  assert disabled.curriculum['lp_acrl'].params == {}
  for name, term in pure.rewards.items():
    for config in (lp, disabled):
      assert config.rewards[name].func is term.func
      assert config.rewards[name].weight == term.weight
      assert config.rewards[name].params == term.params
  assert pure.scene.terrain.terrain_generator.size == (8., 8.)


def test_lazy_environment_exports_keep_local_module_identity():
  from src.tasks.velocity.mdp import rewards
  from src.tasks.velocity.mdp import track_planar_velocity_anisotropic
  assert rewards.__name__ == 'src.tasks.velocity.mdp.rewards'
  assert rewards.track_planar_velocity_anisotropic is track_planar_velocity_anisotropic


def test_lp_cli_reconstructs_authoritative_configuration():
  import mjlab
  import tyro
  from scripts.train import TrainConfig
  from src.tasks import register_tasks
  register_tasks()
  args = tyro.cli(TrainConfig, default=TrainConfig.from_task('Unitree-Go2-HIM-LP-ACRL'),
                  args=['--env.lp-acrl.use-epte-sp', 'False', '--env.lp-acrl.patch-size', '8',
                        '--env.lp-acrl.levels', '2', '--env.sim.broadphase', 'sap_segmented'],
                  config=mjlab.TYRO_FLAGS)
  assert not args.env.lp_acrl.use_epte_sp
  assert args.env.curriculum['lp_acrl'].params == {}
  assert args.env.scene.terrain.terrain_generator.size == (8., 8.)
  assert args.env.sim.broadphase == 'sap_segmented'


def test_score_switch_has_corresponding_actual_return_and_same_direction():
  from src.tasks.velocity.mdp.lp_acrl import episode_score
  result = {'joint': torch.tensor([.8, .2]), 'episode_return': torch.tensor([8., 32.])}
  a = episode_score(result, LpAcrlConfig())
  b = episode_score(result, LpAcrlConfig(use_epte_sp=False))
  torch.testing.assert_close(a, b)
  assert a[1] > a[0]


def test_go2_lp_critic_foot_height_uses_local_terrain_clearance():
  from mjlab.sensor.terrain_height_sensor import TerrainHeightSensor
  from src.tasks.velocity.config.go2.env_cfgs import HIMloco_Go2_LPACRL_env_cfg
  from src.tasks.velocity.mdp.observations import foot_height

  class FakeTerrainHeightSensor(TerrainHeightSensor):
    @property
    def data(self):
      return SimpleNamespace(heights=self.heights)

  sensor = object.__new__(FakeTerrainHeightSensor)
  sensor.heights = torch.tensor([[.12, .08, .11, .09]])
  env = SimpleNamespace(scene={"foot_height_scan": sensor})
  torch.testing.assert_close(foot_height(env, sensor_name="foot_height_scan"), sensor.heights)

  cfg = HIMloco_Go2_LPACRL_env_cfg()
  term = cfg.observations["critic"].terms["foot_height"]
  assert term.params == {"sensor_name": "foot_height_scan"}


@pytest.mark.parametrize('patch_size', [8., 32.])
def test_infeasible_20s_lp_task_is_rejected_before_training(patch_size, monkeypatch):
  from src.tasks.velocity.config.go2.env_cfgs import HIMloco_Go2_LPACRL_env_cfg
  from scripts import train
  cfg = HIMloco_Go2_LPACRL_env_cfg()
  cfg = replace(cfg, lp_acrl=replace(cfg.lp_acrl, patch_size=patch_size))
  with pytest.raises(ValueError, match='LP task geometry'):
    cfg.validate_task_geometry()
  # The entry must reject before GPU selection, log creation, or simulation.
  monkeypatch.setattr(train, 'select_gpus', lambda *_: pytest.fail('GPU selection reached'))
  with pytest.raises(ValueError, match='LP task geometry'):
    train.launch_training('Unitree-Go2-HIM-LP-ACRL', SimpleNamespace(env=cfg))


def test_lp_geometry_uses_explicit_horizon_and_complete_command_envelope():
  from src.tasks.velocity.config.go2.env_cfgs import HIMloco_Go2_LPACRL_env_cfg
  cfg = HIMloco_Go2_LPACRL_env_cfg()
  geometry = cfg.validate_task_geometry()
  assert geometry['required_patch_size_m'] == pytest.approx(119.61903789690601)
  short = replace(cfg, episode_length_s=4.8, lp_acrl=replace(cfg.lp_acrl, patch_size=32.))
  assert short.episode_length_s == 4.8
  assert short.validate_task_geometry()['episode_steps'] == 240
  # A small map is not silently shortened; duration is part of the task.
  assert cfg.episode_length_s == 20.
  too_long = replace(short, episode_length_s=5.)
  with pytest.raises(ValueError, match='LP task geometry'):
    too_long.validate_task_geometry()


def test_feasible_lp_map_keeps_perfect_tracking_eligible_for_full_score():
  from src.tasks.velocity.config.go2.env_cfgs import HIMloco_Go2_LPACRL_env_cfg
  from src.tasks.velocity.mdp.lp_acrl_terms import out_of_task_patch
  cfg = HIMloco_Go2_LPACRL_env_cfg()
  steps = cfg.validate_task_geometry()['episode_steps']
  class Scene(dict):
    env_origins = torch.zeros(2, 3)
  env = SimpleNamespace(cfg=cfg, scene=Scene(robot=SimpleNamespace(data=SimpleNamespace(
    root_link_pos_w=torch.zeros(2, 3)))))
  # Same real scorer/termination as training, for ideal 2 m/s and 0.7 m/s paths.
  # On the accepted 128 m map, correct tracking must no longer lose to underspeed.
  acc = EpteAccumulator(2, steps)
  acc.clear(slice(None))
  velocities = torch.tensor([[2., 0.], [.7, 0.]])
  commands = torch.tensor([[2., 0., 0.], [2., 0., 0.]])
  for step in range(steps):
    env.scene['robot'].data.root_link_pos_w[:, :2] = velocities * ((step + 1) * .02)
    failed = out_of_task_patch(env)
    assert not failed.any()
    acc.update(velocities, torch.zeros(2), commands, failed)
  from src.tasks.velocity.mdp.lp_acrl import episode_score
  scores = episode_score(acc.finish(torch.arange(2), torch.zeros(2, dtype=torch.bool)), cfg.lp_acrl)
  torch.testing.assert_close(scores, torch.tensor([1., .675], dtype=torch.float64))


def test_sampling_diagnostics_expose_uniformity_and_temperature_effect_without_changing_progress():
  samplers = [LearningProgressSampler(LpAcrlConfig(levels=2, window_size=2, temperature=t))
              for t in (.2, .05)]
  for sampler in samplers:
    n = len(sampler.tasks)
    # Cold start remains uniform even with a low temperature.
    assert sampler.sampling_diagnostics()['effective_tasks'] == pytest.approx(n)
    assert sampler.sampling_diagnostics()['effective_task_fraction'] == pytest.approx(1.)
    ids = torch.arange(n).repeat_interleave(2)
    sampler.submit(ids, torch.full((2 * n,), .4))
    sampler.submit(ids, torch.full((2 * n,), .4))
    sampler.submit([0, 0, 1, 1], [.6, .6, .2, .2])
  warm, cold = samplers
  torch.testing.assert_close(warm.progress, cold.progress)
  assert cold.probabilities[0] > warm.probabilities[0]
  assert cold.probabilities[1] < warm.probabilities[1]
  assert cold.sampling_diagnostics()['effective_tasks'] < warm.sampling_diagnostics()['effective_tasks']
  assert cold.sampling_diagnostics()['progress_std'] == warm.sampling_diagnostics()['progress_std']
  assert (cold.probabilities > 0).all()
  # Diagnostics are read-only: they neither consume the RNG nor advance scores.
  before = cold.state_dict()
  cold.sampling_diagnostics()
  after = cold.state_dict()
  assert before['clock'] == after['clock']
  for key in ('progress', 'probabilities', 'rng'):
    assert torch.equal(before[key], after[key])


def test_cli_honors_explicit_episode_duration_and_default_him_lr_schedule():
  import mjlab
  import tyro
  from scripts.train import TrainConfig
  from src.tasks import register_tasks
  register_tasks()
  args = tyro.cli(TrainConfig, default=TrainConfig.from_task('Unitree-Go2-HIM-LP-ACRL'),
                  args=['--env.lp-acrl.patch-size', '32', '--env.episode-length-s', '4.8',
                        '--env.lp-acrl.temperature', '.05'], config=mjlab.TYRO_FLAGS)
  assert args.env.validate_task_geometry()['episode_steps'] == 240
  assert args.env.lp_acrl.temperature == .05
  assert args.agent.algorithm.encoder_learning_rate is None
  explicit = tyro.cli(TrainConfig, default=TrainConfig.from_task('Unitree-Go2-HIM-LP-ACRL'),
                      args=['--agent.algorithm.encoder-learning-rate', '0.0004'],
                      config=mjlab.TYRO_FLAGS)
  assert explicit.agent.algorithm.encoder_learning_rate == .0004


def test_collection_benchmark_uses_explicit_duration_and_rejects_infeasible_task(tmp_path):
  from scripts.benchmark_lp_collection import configure_case
  args = SimpleNamespace(task='Unitree-Go2-HIM-LP-ACRL', patch_sizes=[8.],
                         episode_length_s=.8, num_envs=2, seed=42,
                         reward_profile='baseline_v2', sensor_modes=['all'], steps_per_rollout=None,
                         terrain_representation='bank', output_dir=tmp_path)
  cfg, _, _ = configure_case(args)
  assert cfg.episode_length_s == .8
  assert cfg.validate_task_geometry()['episode_steps'] == 40
  args.episode_length_s = 20.
  with pytest.raises(ValueError, match='LP task geometry'):
    configure_case(args)


def test_tracking_profile_covers_acceptance_commands_without_changing_legacy():
  from src.tasks.velocity.mdp.lp_acrl import command_tasks, command_box
  cfg = LpAcrlConfig(command_profile='tracking_v1_1')
  commands = command_tasks(cfg)
  assert commands[5] == ('backward', .8, 2.)
  assert commands[10] == ('yaw', 1., 2.)
  assert command_box(cfg) == ((-2., -1.5, -2.), (2.5, 1.5, 2.))
  assert command_tasks(LpAcrlConfig()) == COMMAND_TASKS
  assert command_box(LpAcrlConfig()) == ((-1.5, -1.5, -1.5),(2.5,1.5,1.5))
  samples = sample_commands([5]*2000+[10]*2000+[13]*2000,
                           torch.Generator().manual_seed(42), cfg)
  assert samples[:2000,0].min() < -1.9
  assert samples[2000:4000,2].max() > 1.9
  assert samples[2000:4000,2].min() < -1.9
  assert samples[4000:,0].min() < -1.9
  assert samples[4000:,2].max() > 1.9
  assert (samples >= torch.tensor(command_box(cfg)[0])).all()
  assert (samples <= torch.tensor(command_box(cfg)[1])).all()


def test_planar_profile_partitions_existing_xy_box_by_equal_area_at_zero_yaw():
  cfg = LpAcrlConfig(command_profile='tracking_v1_1_planar')
  ids = torch.arange(1, 8).repeat_interleave(4096)
  samples = sample_commands(ids, torch.Generator().manual_seed(20261111), cfg)
  vx, vy, yaw = samples.unbind(-1)
  assert torch.count_nonzero(yaw) == 0
  assert torch.count_nonzero(vx) == torch.count_nonzero(vy) == len(ids)
  radius = torch.maximum(vx.abs() / torch.where(vx > 0, 2.5, 2.), vy.abs() / 1.5)
  area_rank = radius.square()
  assert (area_rank >= (ids - 1) / 7 - 2e-7).all()
  assert (area_rank <= ids / 7 + 2e-7).all()
  torch.testing.assert_close(area_rank.reshape(7, -1).mean(1), (torch.arange(7) + .5) / 7,
                             atol=.003, rtol=0.)
  # Across equally selected tasks, a rectangle has mass proportional to its
  # physical area (the asymmetric forward/backward caps are not equiprobable).
  assert (vx > 0).float().mean().item() == pytest.approx(2.5 / 4.5, abs=.013)
  region = ((vx.abs() >= .2) & (vx.abs() <= 1.) & (vy.abs() >= .2) & (vy.abs() <= 1.))
  assert region.float().mean().item() == pytest.approx(2.56 / 13.5, abs=.01)


def test_planar_profile_preserves_other_command_families_but_changes_checkpoint_identity():
  old = LearningProgressSampler(LpAcrlConfig(command_profile='tracking_v1_1'))
  cfg = replace(old.cfg, command_profile='tracking_v1_1_planar')
  new = LearningProgressSampler(cfg)
  assert old.tasks == new.tasks
  assert len(new.tasks) == 854
  torch.testing.assert_close(new.probabilities, old.probabilities, atol=0., rtol=0.)
  assert new.command_tasks[:1] == old.command_tasks[:1]
  assert new.command_tasks[8:] == old.command_tasks[8:]
  ids = torch.tensor([0, 8, 9, 10, 11, 12, 13]).repeat(128)
  torch.testing.assert_close(sample_commands(ids, torch.Generator().manual_seed(3), cfg),
                             sample_commands(ids, torch.Generator().manual_seed(3), old.cfg),
                             atol=0., rtol=0.)
  new.sample(100)
  new.submit([1, 2, 3], [.2, .3, .4])
  state = new.state_dict()
  with pytest.raises(ValueError, match='contract mismatch'):
    old.load_state_dict(state)
  with pytest.raises(ValueError, match='contract mismatch'):
    new.load_state_dict(old.state_dict())
  resumed = LearningProgressSampler(cfg, seed=97)
  resumed.load_state_dict(state)
  assert resumed.clock == 3
  ids, commands = new.sample(100)
  ids_resumed, commands_resumed = resumed.sample(100)
  assert torch.equal(ids, ids_resumed)
  assert torch.equal(commands, commands_resumed)


def test_planar_profile_reaches_registered_training_cli_without_changing_task_geometry():
  import mjlab
  import tyro
  from scripts.train import TrainConfig
  from src.tasks import register_tasks

  register_tasks()
  default = TrainConfig.from_task('Unitree-Go2-HIM-LP-ACRL')
  common = ['--env.lp-acrl.patch-size', '128', '--env.lp-acrl.initial-state-profile', 'terrain_poses_v1']
  old, planar = [tyro.cli(TrainConfig, default=default, config=mjlab.TYRO_FLAGS,
                         args=common + ['--env.lp-acrl.command-profile', profile]).env
                 for profile in ('tracking_v1_1', 'tracking_v1_1_planar')]
  assert planar.lp_acrl.command_profile == 'tracking_v1_1_planar'
  assert planar.validate_task_geometry() == old.validate_task_geometry()
  assert planar.commands['twist'].ranges == old.commands['twist'].ranges


def test_v3_default_contract_migrates_but_cannot_change_command_support():
  from copy import deepcopy
  a = LearningProgressSampler(LpAcrlConfig(window_size=2))
  a.submit([0,0],[.2,.3])
  state = a.state_dict()
  # Exact historical v3 representation, not a permissive dictionary upgrade.
  old = deepcopy(state['contract']); old['version'] = 3
  old['cfg'].pop('command_profile',None)
  old.pop('command_box_min',None); old.pop('command_box_max',None)
  state['contract'] = old;state['contract_sha256'] = digest(old)
  restored = LearningProgressSampler(a.cfg)
  assert restored.load_state_dict(state) is False  # Not a staged-v2 migration.
  assert restored.clock == 2
  torch.testing.assert_close(restored.generator.get_state(), state['rng'])
  incompatible = LearningProgressSampler(replace(a.cfg,command_profile='tracking_v1_1'))
  with pytest.raises(ValueError,match='contract mismatch'):
    incompatible.load_state_dict(state)
  assert incompatible.clock == 0


def test_tracking_profile_is_used_by_sampler_and_actual_environment_config():
  from dataclasses import replace as dataclass_replace
  from src.tasks.velocity.config.go2.env_cfgs import HIMloco_Go2_LPACRL_env_cfg
  cfg = LpAcrlConfig(command_profile='tracking_v1_1')
  sampler = LearningProgressSampler(cfg)
  assert sampler.contract['version'] == 4
  assert sampler.contract['commands'][5][2] == 2.
  assert sampler.contract['command_box_min'][0] == -2.
  env = HIMloco_Go2_LPACRL_env_cfg()
  updated = dataclass_replace(env,lp_acrl=cfg)
  assert updated.commands['twist'].ranges.lin_vel_x == (-2.,2.5)
  assert updated.commands['twist'].ranges.ang_vel_z == (-2.,2.)
  assert updated.validate_task_geometry()['required_patch_size_m'] < 128.
