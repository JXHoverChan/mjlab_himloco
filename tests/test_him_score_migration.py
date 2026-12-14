from dataclasses import replace

import pytest
import torch

from src.experiment_control.him_score_migration import reset_return_windows_for_epte
from src.tasks.velocity.mdp.lp_acrl import LearningProgressSampler, LpAcrlConfig, episode_score


def damaged_return_sampler():
    cfg = LpAcrlConfig(levels=2, window_size=2, temperature=.1, use_epte_sp=False)
    sampler = LearningProgressSampler(cfg, context={'terrain_identity': 'unchanged'})
    n = len(sampler.tasks)
    # Every task has two complete windows; this exercises the actual ready path.
    ids = torch.arange(n).repeat_interleave(4)
    sampler.submit(ids, torch.ones(len(ids)))
    bad = episode_score({'episode_return': torch.full((2,), -90000.),
                         'joint': torch.full((2,), .25)}, cfg)
    sampler.submit(torch.zeros(2, dtype=torch.long), bad)
    assert sampler.ready and sampler.probabilities[0] == 0
    return sampler


def test_score_change_explicitly_discards_incompatible_windows_and_preserves_rng():
    old = damaged_return_sampler()
    before = old.state_dict()
    migrated, receipt = reset_return_windows_for_epte(before)
    expected = LearningProgressSampler(replace(old.cfg, use_epte_sp=True), context=old.contract['context'])
    expected.load_state_dict(migrated)
    assert expected.clock == 0 and not expected.ready
    assert expected.probabilities.gt(0).all()
    for name in ('samples', 'windows', 'previous_mean', 'partial_sum', 'partial_count', 'progress', 'last_update'):
        assert not getattr(expected, name).any()
        assert torch.equal(before[name], old.state_dict()[name])
    assert torch.equal(migrated['rng'], before['rng'])
    assert migrated['contract']['tasks'] == before['contract']['tasks']
    assert migrated['contract']['context'] == before['contract']['context']
    assert receipt['discarded_completed_episode_scores'] == before['clock']
    assert receipt['learned_policy_critic_encoder_and_optimizers_modified'] is False


def test_actual_episodic_action_penalty_no_longer_changes_epte_task_sampling():
    old = damaged_return_sampler()
    migrated, _ = reset_return_windows_for_epte(old.state_dict())
    cfg = replace(old.cfg, use_epte_sp=True)
    new = LearningProgressSampler(cfg, context=old.contract['context'])
    new.load_state_dict(migrated)
    n = len(new.tasks)
    ids = torch.arange(n).repeat_interleave(4)
    result = {'episode_return': torch.full((len(ids),), -90000.),
              'joint': torch.full((len(ids),), .25)}
    scores = episode_score(result, cfg)
    assert torch.equal(scores, torch.full_like(scores, .75))
    new.submit(ids, scores)
    new.submit(torch.zeros(2, dtype=torch.long),
               episode_score({'episode_return': torch.full((2,), -1e20),
                              'joint': torch.ones(2)}, cfg))
    assert new.ready and new.probabilities.gt(0).all()
    assert new.progress.abs().max() <= 1
    # Extreme PPO reward is still available to the learner; no reward clipping.
    assert float(result['episode_return'][0]) == -90000.


def test_migration_rejects_wrong_direction_and_corrupted_parent_identity():
    old = damaged_return_sampler()
    migrated, _ = reset_return_windows_for_epte(old.state_dict())
    with pytest.raises(ValueError, match='only converts return'):
        reset_return_windows_for_epte(migrated)
    bad = old.state_dict()
    bad['contract_sha256'] = 'wrong'
    with pytest.raises(ValueError):
        reset_return_windows_for_epte(bad)


def test_serialized_warm_start_preserves_learned_state_and_rejects_weight_tampering(tmp_path, monkeypatch):
    import copy
    import hashlib
    import json
    from scripts import migrate_him_curriculum_score as command
    from src.experiment_control.him_score_migration import admit_migrated_checkpoint
    old = damaged_return_sampler()
    source, output, receipt = (tmp_path / n for n in ('parent.pt', 'epterestart.pt', 'migration.json'))
    package = {'actor_state_dict': {'weight': torch.tensor([2., 3.])},
               'critic_state_dict': {'weight': torch.tensor([4., 5.])},
               'optimizer_state_dict': {'state': {0: {'step': torch.tensor(400040.)}}},
               'iter': 10000, 'infos': {'lp_acrl': old.state_dict(), 'other_info': 'preserve'}}
    torch.save(package, source)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    monkeypatch.setattr('sys.argv', ['migrate', '--source-checkpoint', str(source),
        '--expected-sha256', digest, '--output-checkpoint', str(output),
        '--receipt', str(receipt), '--new-version', '2.14'])
    command.main()
    admission = admit_migrated_checkpoint(output, receipt, version='2.14')
    assert admission['status'] == 'passed'
    restored = torch.load(output, map_location='cpu', weights_only=False)
    assert restored['iter'] == 10000 and restored['infos']['other_info'] == 'preserve'
    assert torch.equal(restored['actor_state_dict']['weight'], package['actor_state_dict']['weight'])
    assert torch.equal(restored['optimizer_state_dict']['state'][0]['step'], torch.tensor(400040.))
    tampered = copy.deepcopy(restored)
    tampered['critic_state_dict']['weight'][0] += 1
    torch.save(tampered, output)
    proof = json.loads(receipt.read_text())
    proof['output_checkpoint_sha256'] = hashlib.sha256(output.read_bytes()).hexdigest()
    receipt.write_text(json.dumps(proof))
    with pytest.raises(ValueError, match='learned state'):
        admit_migrated_checkpoint(output, receipt, version='2.14')
