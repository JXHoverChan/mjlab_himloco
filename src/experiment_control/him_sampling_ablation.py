"""One-variable task-sampling ablation, not a policy or numerical stabilization.

Uniform task selection is an existing sampler algorithm. Its explicit offline
conversion keeps the complete score history, RNG and all learned state; unlike a
score-unit change, there is no justification to rebuild the curriculum windows.
"""
from __future__ import annotations

from src.experiment_control.server_runtime import candidate_capacity_available

from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path


def uniform_sampling_state(state):
    from src.tasks.velocity.mdp.epte import EpteConfig
    from src.tasks.velocity.mdp.lp_acrl import LearningProgressSampler, LpAcrlConfig
    if state.get('contract', {}).get('version') != 4:
        raise ValueError('Require the current explicit sampler contract')
    values = deepcopy(state['contract']['cfg'])
    if values.get('sampling') != 'adaptive' or values.get('use_epte_sp') is not True:
        raise ValueError('Only the reviewed adaptive EPTE parent can enter this ablation')
    values['epte'] = EpteConfig(**values['epte'])
    cfg = LpAcrlConfig(**values)
    old = LearningProgressSampler(cfg, context=state['contract']['context'])
    old.load_state_dict(state)
    if not old.ready:
        raise ValueError('A mature same-parent comparison requires every task to be active')
    new = LearningProgressSampler(replace(cfg, sampling='uniform'), context=old.contract['context'])
    result = deepcopy(state)
    result.update(contract=deepcopy(new.contract), contract_sha256=new.contract_sha256,
                  probabilities=new.probabilities.clone())
    new.load_state_dict(result)
    return result


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _equal(a, b):
    import torch
    if type(a) is not type(b): return False
    if isinstance(a, torch.Tensor): return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, dict): return a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)): return len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b))
    return a == b


def verify_sampling_checkpoint(parent, output, receipt):
    """Recompute the conversion, rather than trusting a reissued output hash."""
    import torch
    from scripts.migrate_him_curriculum_score import learned_state_digest
    if (receipt.get('schema') != 'explicit-him-adaptive-to-uniform-v1'
            or receipt.get('status') != 'passed' or receipt.get('cuda_initialized') is not False
            or Path(receipt['parent_checkpoint']).resolve() != Path(parent).resolve()
            or Path(receipt['output_checkpoint']).resolve() != Path(output).resolve()
            or _sha(parent) != receipt.get('parent_checkpoint_sha256')
            or _sha(output) != receipt.get('output_checkpoint_sha256')):
        raise ValueError('Sampling conversion receipt or checkpoint identity differs')
    old = torch.load(parent, map_location='cpu', weights_only=False)
    new = torch.load(output, map_location='cpu', weights_only=False)
    before, after = learned_state_digest(old), learned_state_digest(new)
    if before != after or before != receipt.get('learned_state_sha256'):
        raise ValueError('Sampling experiment changed learned state, counters or unrelated metadata')
    if not _equal(uniform_sampling_state(old['infos']['lp_acrl']), new['infos']['lp_acrl']):
        raise ValueError('Sampling experiment changed score windows, RNG or other curriculum fields')
    return {'status': 'passed', 'learned_state_preserved': True, 'score_windows_and_rng_preserved': True,
            'parent_checkpoint_sha256': receipt['parent_checkpoint_sha256'],
            'output_checkpoint_sha256': receipt['output_checkpoint_sha256']}


def migrate_sampling_checkpoint(parent, expected_sha256, output, receipt_path, *, version):
    import torch
    from scripts.migrate_him_curriculum_score import learned_state_digest
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or torch.cuda.is_initialized():
        raise ValueError('Sampling conversion must run in a separate CPU-only process')
    parent, output, receipt_path = map(Path, (parent, output, receipt_path))
    if output.exists() or receipt_path.exists():
        raise FileExistsError('Never overwrite a conversion or receipt')
    if _sha(parent) != expected_sha256:
        raise ValueError('Reviewed parent checkpoint changed')
    old = torch.load(parent, map_location='cpu', weights_only=False)
    new = deepcopy(old)
    new['infos']['lp_acrl'] = uniform_sampling_state(old['infos']['lp_acrl'])
    if learned_state_digest(new) != learned_state_digest(old):
        raise ValueError('Conversion changed learned state')
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix+'.tmp')
    if temporary.exists(): raise FileExistsError(temporary)
    torch.save(new, temporary); temporary.replace(output)
    receipt = {'schema': 'explicit-him-adaptive-to-uniform-v1', 'status': 'passed', 'version': version,
               'parent_checkpoint': str(parent.resolve()), 'parent_checkpoint_sha256': expected_sha256,
               'output_checkpoint': str(output.resolve()), 'output_checkpoint_sha256': _sha(output),
               'learned_state_sha256': learned_state_digest(old), 'cuda_initialized': torch.cuda.is_initialized(),
               'changed_configuration': {'sampling': ['adaptive', 'uniform']},
               'score_windows_rebuilt': False, 'sampler_rng_preserved': True,
               'successful_updates': old.get('completed_learning_iterations')}
    verify_sampling_checkpoint(parent, output, receipt)
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(receipt, indent=2)+'\n')
    return receipt


def sampling_training_command(*, sampling, **kwargs):
    from src.experiment_control.blind_campaign import training_command
    if sampling not in ('adaptive', 'uniform'):
        raise ValueError('Only the two prespecified task-selection algorithms are allowed')
    command = training_command(**kwargs)
    flag = '--env.lp-acrl.sampling'
    if command.count(flag) != 1 or command[command.index(flag)+1] != 'adaptive':
        raise ValueError('The unchanged command recipe no longer has its reviewed adaptive sampler')
    command[command.index(flag)+1] = sampling
    return command


def validate_ablation_bounds(*, start, target, max_wall_hours, remaining_gpu_hours,
                             candidate_count, candidate_cap):
    if (type(start) is not int or type(target) is not int or start < 10001
            or target-start != 2000 or target > 30001):
        raise ValueError('Each arm must add exactly 2000 mature successful updates, below the original cap')
    if (not math.isfinite(max_wall_hours) or not 0 < max_wall_hours <= 9
            or not math.isfinite(remaining_gpu_hours) or remaining_gpu_hours < max_wall_hours):
        raise ValueError('The full prespecified pair must fit inside the remaining unchanged GPU budget')
    if type(candidate_count) is not int or candidate_count < 1 or not candidate_capacity_available(candidate_count, candidate_cap):
        raise ValueError('No new main candidate may be added beyond the original candidate cap')
