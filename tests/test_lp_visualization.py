"""TensorBoard images show exact curriculum probabilities, not altered sampling."""
from types import SimpleNamespace

import pytest
import torch

from src.tasks.velocity.mdp.lp_acrl import LearningProgressSampler, LpAcrlConfig


def test_probability_tables_preserve_mass_and_do_not_invent_flat_levels():
  from src.tasks.velocity.rl.lp_visualization import task_probability_tables
  sampler = LearningProgressSampler()
  joint, row_labels, marginal, terrain_labels = task_probability_tables(sampler)
  assert joint.shape == (61, 14) and marginal.shape == (7, 14)
  assert len([label for label in row_labels if label.startswith('flat /')]) == 1
  assert row_labels[0] == 'flat / L0'
  torch.testing.assert_close(joint.sum(), torch.tensor(1., dtype=torch.float64))
  torch.testing.assert_close(marginal.sum(), torch.tensor(1., dtype=torch.float64))
  assert marginal[terrain_labels.index('flat')].sum() == pytest.approx(1 / 61)
  assert marginal[terrain_labels.index('pyramid_stairs')].sum() == pytest.approx(10 / 61)
  # One completed task changes its true probability; figures must reflect that.
  cfg = LpAcrlConfig(levels=2, window_size=1, temperature=.1)
  sampler = LearningProgressSampler(cfg)
  ids = torch.arange(len(sampler.tasks))
  sampler.submit(ids, torch.full((len(ids),), .4))
  sampler.submit(ids, torch.full((len(ids),), .4))
  sampler.submit([0], [.6])
  joint, _, marginal, _ = task_probability_tables(sampler)
  assert joint[0, 0] == sampler.probabilities[0]
  assert joint[0, 0] > joint[0, 1]
  torch.testing.assert_close(marginal.sum(), torch.tensor(1., dtype=torch.float64))


def test_tensorboard_heatmaps_roundtrip_and_leave_sampler_unchanged(tmp_path):
  from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
  from torch.utils.tensorboard import SummaryWriter
  from src.tasks.velocity.rl.lp_visualization import write_lp_probability_heatmaps
  sampler = LearningProgressSampler()
  state = sampler.state_dict()
  with SummaryWriter(str(tmp_path)) as writer:
    write_lp_probability_heatmaps(writer, sampler, iteration=100)
  events = EventAccumulator(str(tmp_path))
  events.Reload()
  tags = ('LP-ACRL/joint_task_probability', 'LP-ACRL/terrain_command_probability')
  for tag in tags:
    image = events.Images(tag)[0]
    assert image.step == 100
    assert image.width > 500 and image.height > 200
    assert image.encoded_image_string.startswith(b'\x89PNG')
  assert sampler.clock == state['clock']
  for key in ('progress', 'probabilities', 'rng'):
    assert torch.equal(sampler.state_dict()[key], state[key])


def test_runner_save_writes_heatmaps_and_checkpoint_together(tmp_path, monkeypatch):
  from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
  from torch.utils.tensorboard import SummaryWriter
  import src.tasks.velocity.rl.runner as runner_module
  from src.tasks.velocity.rl.runner import VelocityOnPolicyRunner
  sampler = LearningProgressSampler(LpAcrlConfig(levels=2))
  course = SimpleNamespace(sampler=sampler, state_dict=sampler.state_dict)
  raw_env = SimpleNamespace(cfg=SimpleNamespace(lp_acrl=sampler.cfg), common_step_counter=2400,
    curriculum_manager=SimpleNamespace(get_term_cfg=lambda name: SimpleNamespace(func=course)))
  runner = object.__new__(VelocityOnPolicyRunner)
  runner.env = SimpleNamespace(unwrapped=raw_env)
  runner.alg = SimpleNamespace(save=lambda: {'actor_state_dict': {'weights': torch.ones(2)}})
  runner.cfg = {'upload_model': False}
  runner.current_learning_iteration = 100
  # ONNX I/O is not the feature under test; real torch.save, CSV, and TB remain.
  monkeypatch.setattr(runner, 'export_policy_to_onnx', lambda *args: None)
  monkeypatch.setattr(runner_module, 'get_base_metadata', lambda *args: {})
  monkeypatch.setattr(runner_module, 'attach_metadata_to_onnx', lambda *args: None)
  with SummaryWriter(str(tmp_path)) as writer:
    runner.logger = SimpleNamespace(logger_type='tensorboard', writer=writer)
    runner.save(str(tmp_path / 'model_100.pt'))
  checkpoint = torch.load(tmp_path / 'model_100.pt', map_location='cpu', weights_only=True)
  assert checkpoint['iter'] == 100
  assert checkpoint['infos']['lp_acrl']['contract_sha256'] == sampler.contract_sha256
  assert (tmp_path / 'lp_acrl_tasks.csv').is_file()
  events = EventAccumulator(str(tmp_path))
  events.Reload()
  assert events.Images('LP-ACRL/joint_task_probability')[0].step == 100


def test_heatmap_labels_use_the_actual_selected_command_profile():
  from src.tasks.velocity.rl.lp_visualization import _probability_figure, task_probability_tables
  sampler = LearningProgressSampler(LpAcrlConfig(command_profile='tracking_v1_1'))
  _,_,marginal,labels = task_probability_tables(sampler)
  figure = _probability_figure(marginal,labels,title='test',command_tasks=sampler.command_tasks)
  texts = [tick.get_text() for tick in figure.axes[0].get_xticklabels()]
  assert texts[5] == 'backward 0.8:2'
  assert texts[10] == 'yaw 1:2'
  figure.clear()


def test_planar_profile_heatmap_labels_distinguish_area_shells_from_speed_bands():
  from src.tasks.velocity.rl.lp_visualization import _probability_figure, task_probability_tables
  sampler = LearningProgressSampler(LpAcrlConfig(command_profile='tracking_v1_1_planar'))
  _, _, marginal, labels = task_probability_tables(sampler)
  figure = _probability_figure(marginal, labels, title='test', command_tasks=sampler.command_tasks)
  texts = [tick.get_text() for tick in figure.axes[0].get_xticklabels()]
  assert len(texts) == 14
  assert all(text.startswith('planar ') for text in texts[1:8])
  assert texts[10] == 'yaw 1:2'
  assert 'normalized shell radii' in figure.axes[0].get_xlabel()
  figure.clear()


def test_new_initial_state_recipe_writes_durable_verified_checkpoint_event(tmp_path,monkeypatch):
  import json,hashlib
  import src.tasks.velocity.rl.runner as module
  sampler=LearningProgressSampler(LpAcrlConfig(levels=2,initial_state_profile='terrain_poses_v1'))
  course=SimpleNamespace(sampler=sampler,state_dict=sampler.state_dict,
                         initial_states=SimpleNamespace(signature={'key':'tested-pose-content'}))
  guard=type('TrainingNanGuard',(),{})()
  env=SimpleNamespace(cfg=SimpleNamespace(lp_acrl=sampler.cfg,sim=SimpleNamespace(nan_guard=SimpleNamespace(enabled=True))),
      sim=SimpleNamespace(nan_guard=guard),common_step_counter=24,
      curriculum_manager=SimpleNamespace(get_term_cfg=lambda name:SimpleNamespace(func=course)))
  runner=object.__new__(module.VelocityOnPolicyRunner)
  runner.env=SimpleNamespace(unwrapped=env)
  runner.alg=SimpleNamespace(save=lambda:{'actor_state_dict':{'w':torch.ones(1)}},completed_learning_iterations=1)
  runner.cfg={'upload_model':False};runner.current_learning_iteration=0
  runner.logger=SimpleNamespace(logger_type='tensorboard',writer=None)
  monkeypatch.setattr(runner,'export_policy_to_onnx',lambda *a:None)
  monkeypatch.setattr(module,'get_base_metadata',lambda *a:{})
  monkeypatch.setattr(module,'attach_metadata_to_onnx',lambda *a:None)
  path=tmp_path/'model_0.pt';runner.save(str(path))
  event=json.loads((tmp_path/'checkpoint_complete.json').read_text())
  assert event['completed_updates']==1 and event['guard_class']=='TrainingNanGuard'
  assert event['sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
  assert event['initial_state_key']=='tested-pose-content'
