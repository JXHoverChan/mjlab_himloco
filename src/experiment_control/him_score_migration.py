"""Explicit conversion of curriculum score units, without touching learned state.

A return-window mean is not an EPTE-window mean. Switching between them requires
new windows. This is an offline, reviewed checkpoint migration, never an implicit
resume path or a response to a failed checkpoint load.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

from src.tasks.velocity.mdp.epte import EpteConfig
from src.tasks.velocity.mdp.lp_acrl import LearningProgressSampler, LpAcrlConfig


def reset_return_windows_for_epte(state):
    """Validate the old sampler and explicitly start EPTE windows in the same tasks.

    Preserve task/terrain/context semantics and the sampler RNG. Counts, windows,
    progress and score timestamps restart together because their score units have
    changed. The caller must persist the returned receipt with the new checkpoint.
    """
    if state.get('contract', {}).get('version') != 4:
        raise ValueError('Require an explicit current sampler contract')
    cfg_values = deepcopy(state['contract']['cfg'])
    cfg_values['epte'] = EpteConfig(**cfg_values['epte'])
    old_cfg = LpAcrlConfig(**cfg_values)
    if old_cfg.use_epte_sp is not False:
        raise ValueError('This migration only converts return scores to EPTE scores')
    context = deepcopy(state['contract']['context'])
    old = LearningProgressSampler(old_cfg, context=context)
    old.load_state_dict(state)
    new = LearningProgressSampler(replace(old_cfg, use_epte_sp=True), context=context)
    new.generator.set_state(old.generator.get_state())
    result = new.state_dict()
    check = LearningProgressSampler(new.cfg, context=context)
    check.load_state_dict(result)
    receipt = {'schema': 'explicit-him-return-to-epte-score-migration-v1',
               'old_contract_sha256': old.contract_sha256,
               'new_contract_sha256': new.contract_sha256,
               'changed_configuration': {'use_epte_sp': [False, True]},
               'discarded_completed_episode_scores': old.clock,
               'new_completed_episode_scores': 0,
               'tasks_preserved': len(new.tasks), 'sampler_rng_preserved': True,
               'score_windows_rebuilt': True,
               'learned_policy_critic_encoder_and_optimizers_modified': False}
    return result, receipt


def admit_migrated_checkpoint(checkpoint, receipt_path, *, version):
    """Recompute an offline migration's parent and learned-state proof before GPU use."""
    import hashlib
    import json
    from pathlib import Path
    import torch
    from scripts.migrate_him_curriculum_score import learned_state_digest

    checkpoint, receipt_path = Path(checkpoint).resolve(), Path(receipt_path).resolve()
    receipt = json.loads(receipt_path.read_text())
    if (receipt.get('status') != 'passed' or receipt.get('new_version') != version
            or receipt.get('schema') != 'explicit-him-return-to-epte-score-migration-v1'
            or Path(receipt['output_checkpoint']).resolve() != checkpoint
            or receipt.get('cuda_initialized') is not False):
        raise ValueError('Explicit score migration receipt differs from this training candidate')
    parent = Path(receipt['parent_checkpoint']).resolve()
    identities = {checkpoint: receipt['output_checkpoint_sha256'],
                  parent: receipt['parent_checkpoint_sha256']}
    for path, expected in identities.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError('Migrated checkpoint or parent identity differs: ' + str(path))
    old = torch.load(parent, map_location='cpu', weights_only=False)
    new = torch.load(checkpoint, map_location='cpu', weights_only=False)
    before, after = learned_state_digest(old), learned_state_digest(new)
    if (before != after or before != receipt['learned_state_before_sha256']
            or after != receipt['learned_state_after_sha256']):
        raise ValueError('Score migration changed learned state or successful update counters')
    expected, _ = reset_return_windows_for_epte(old['infos']['lp_acrl'])
    actual = new['infos']['lp_acrl']
    if expected.keys() != actual.keys():
        raise ValueError('Migrated curriculum fields differ')
    for key, value in expected.items():
        equal = torch.equal(value, actual[key]) if isinstance(value, torch.Tensor) else value == actual[key]
        if not equal:
            raise ValueError('Migrated curriculum differs: ' + key)
    identities[receipt_path] = hashlib.sha256(receipt_path.read_bytes()).hexdigest()
    return {'status': 'passed', 'parent': str(parent), 'learned_state_sha256': before,
            'old_score_windows_discarded': receipt['discarded_completed_episode_scores'],
            'new_score_windows': 0, 'immutable_artifacts_sha256': {str(p): d for p, d in identities.items()}}
