"""CPU-only fixed-state sensitivity; the analyzer must never train or edit inputs."""
import json
import subprocess
import sys

import pytest
import torch

from scripts.analyze_lp_sampling import analyze_states, read_states
from src.tasks.velocity.mdp.lp_acrl import LearningProgressSampler, LpAcrlConfig


def test_checkpoint_and_archived_snapshot_give_same_read_only_analysis(tmp_path):
  sampler = LearningProgressSampler(LpAcrlConfig(levels=2, window_size=1))
  ids = torch.arange(len(sampler.tasks))
  sampler.submit(ids, torch.full((len(ids),), .4))
  sampler.submit(ids, torch.full((len(ids),), .4))
  sampler.submit([0, 1], [.6, .2])
  state = sampler.state_dict()
  checkpoint = tmp_path / 'model_100.pt'
  torch.save({'iter': 100, 'infos': {'lp_acrl': state}}, checkpoint)
  archived_state = {k: v.tolist() if isinstance(v, torch.Tensor) else v for k, v in state.items()}
  snapshot = tmp_path / 'snapshot.json'
  snapshot.write_text(json.dumps({'checkpoints': [{'iter': 100, 'lp_acrl': archived_state}]}))
  checkpoint_bytes = checkpoint.read_bytes()
  expected, _ = analyze_states(read_states(checkpoint), [.2, .05])
  archived, _ = analyze_states(read_states(snapshot), [.2, .05])
  assert expected == archived
  assert expected[1]['effective_tasks'] < expected[0]['effective_tasks']
  output = tmp_path / 'analysis'
  subprocess.run([sys.executable, '-m', 'scripts.analyze_lp_sampling', '--input', str(checkpoint),
                  '--temperatures', '.2', '.05', '--output-dir', str(output)], check=True, timeout=30)
  assert json.loads((output / 'sampling.json').read_text())['rows'] == expected
  assert (output / 'report.md').is_file() and (output / 'sampling.csv').is_file()
  assert checkpoint.read_bytes() == checkpoint_bytes


@pytest.mark.parametrize('sampling', ['adaptive', 'uniform'])
def test_temperature_does_not_override_cold_start_or_uniform_control(sampling):
  sampler = LearningProgressSampler(LpAcrlConfig(levels=2, window_size=1, sampling=sampling))
  rows, stability = analyze_states([(0, sampler.state_dict())], [.2, .01])
  for row in rows:
    assert row['effective_task_fraction'] == pytest.approx(1.)
  assert stability == []


def test_invalid_statistics_are_rejected_not_replaced():
  sampler = LearningProgressSampler(LpAcrlConfig(levels=2))
  state = sampler.state_dict()
  state['progress'][0] = float('nan')
  with pytest.raises(ValueError, match='Invalid LP statistics'):
    analyze_states([(0, state)], [.2])


def test_importing_analyzer_does_not_import_the_simulator():
  subprocess.run([sys.executable, '-c',
                  "import sys; import scripts.analyze_lp_sampling; assert 'mjlab' not in sys.modules"],
                 check=True, timeout=30)
