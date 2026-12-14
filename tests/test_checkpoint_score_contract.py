"""Checkpoint score units are declared by the caller, independently of geometry."""
import json
import pytest
import torch
from scripts.run_lp_acrl_cycle import validate_checkpoint


def checkpoint_and_proof(tmp_path, use_epte_sp):
    signature = {'profile': 'terrain_poses_v1', 'model_sha256': 'model',
                 'bank': 'bank', 'content_sha256': 'poses', 'clearance': [0., 0.]}
    path = tmp_path / 'model_1.pt'
    torch.save({'completed_learning_iterations': 2, 'iter': 1,
                'ppo_optimizer_state_dict': {'state': {0: {'step': torch.tensor(80.)}}},
                'infos': {'env_state': {'common_step_counter': 48}, 'lp_acrl': {'contract': {
                    'cfg': {'initial_state_profile': 'terrain_poses_v1', 'use_epte_sp': use_epte_sp},
                    'context': {'initial_states': signature, 'terminations': {'body_ground_contact': {}}}}}}}, path)
    proof = tmp_path / 'proof.json'
    proof.write_text(json.dumps({'initial_states': signature, 'terminations': {'body_ground_contact': {}}}))
    return path, proof


@pytest.mark.parametrize('use_epte_sp,score', [(True, 'epte_sp'), (False, 'episode_return')])
def test_declared_score_accepts_identical_geometry_and_successful_updates(tmp_path, use_epte_sp, score):
    path, proof = checkpoint_and_proof(tmp_path, use_epte_sp)
    result = validate_checkpoint(path, 2, mini_batches=8, initial_state_proof=proof, curriculum_score=score)
    assert result['completed_learning_iterations'] == 2
    assert result['curriculum_score'] == score


@pytest.mark.parametrize('use_epte_sp,wrong', [(True, 'episode_return'), (False, 'epte_sp')])
def test_score_mismatch_is_rejected_even_with_identical_geometry(tmp_path, use_epte_sp, wrong):
    path, proof = checkpoint_and_proof(tmp_path, use_epte_sp)
    with pytest.raises(ValueError, match='curriculum score'):
        validate_checkpoint(path, 2, mini_batches=8, initial_state_proof=proof, curriculum_score=wrong)


@pytest.mark.parametrize('field', ['initial_states', 'terminations'])
def test_matching_epte_never_bypasses_geometry_or_failure_contract(tmp_path, field):
    path, proof = checkpoint_and_proof(tmp_path, True)
    value = json.loads(proof.read_text()); value[field] = {'changed': True}; proof.write_text(json.dumps(value))
    with pytest.raises(ValueError, match='reproducible|failure contract'):
        validate_checkpoint(path, 2, mini_batches=8, initial_state_proof=proof, curriculum_score='epte_sp')


def test_campaign_declares_score_for_migrated_and_future_checkpoint_checks(tmp_path):
    from argparse import Namespace
    from scripts.run_blind_locomotion_campaign import Campaign
    campaign = Campaign(Namespace(output_dir=tmp_path, seed=42, env_counts=[16384]))
    for updates in (10001, 12001, 16001):
        command = campaign.checkpoint_validation_command('/checkpoint.pt', updates)
        assert command[command.index('--curriculum-score')+1] == 'epte_sp'
        assert command[command.index('--expected')+1] == str(updates)
        assert command[command.index('--initial-state-proof')+1] == str(tmp_path/'admission/result.json')
