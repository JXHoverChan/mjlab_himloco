"""One-shot evidence collection from a dedicated, restored HIM learner.

Not a training hook: the dedicated runner stops before its first optimizer
step. It uses the unchanged runner/algorithm for rollout, returns, KL scheduling
and LR synchronization. Never attach this to an active training process.
"""
from __future__ import annotations

import json
from pathlib import Path

from .him_auxiliary_audit import CORE_FILES, capture_auxiliary_snapshot
from .server_runtime import require_supervised_job


class _CapturedAuxiliaryInput(BaseException):
    """Private diagnostic control flow, deliberately not a training failure."""

    def __init__(self, manifest):
        self.manifest = manifest


def capture_next_runner_auxiliary(runner, agent_cfg, output_dir, *, context):
    """Run one real rollout and stop at its first full auxiliary minibatch.

    A pre-filled synthetic CPU learner may be supplied by interface tests only;
    the evidence_kind must then say so. LR changes before the capture belong to
    the actual production KL scheduler. No PPO/HIM optimizer step is performed.
    Any numerical, I/O or rollout error propagates without a success marker.
    """
    algorithm = runner.alg
    if '_update_encoders' in vars(algorithm):
        raise RuntimeError('Refusing to replace an existing auxiliary instrumentation hook')

    def capture(batch):
        manifest = capture_auxiliary_snapshot(algorithm, batch, agent_cfg,
                                              output_dir, context=context)
        raise _CapturedAuxiliaryInput(manifest)

    algorithm._update_encoders = capture
    try:
        try:
            runner.learn(num_learning_iterations=1, init_at_random_ep_len=False)
        except _CapturedAuxiliaryInput as event:
            return event.manifest
    finally:
        del algorithm._update_encoders
    raise RuntimeError('The production auxiliary boundary was not reached')


def validate_production_capture(manifest, *, num_envs, rollout_steps, mini_batches):
    """Distinguish full production batches from small diagnostic proxies."""
    values = (num_envs, rollout_steps, mini_batches)
    if any(type(value) is not int or value <= 0 for value in values):
        raise ValueError('Positive integer production dimensions required')
    size, remainder = divmod(num_envs * rollout_steps, mini_batches)
    if remainder:
        raise ValueError('Production rollout would silently drop samples')
    if type(manifest.get('batch_size')) is not int or manifest['batch_size'] != size:
        raise ValueError('Captured minibatch differs from the actual production scale')
    valid = manifest.get('valid_nonterminal_pairs')
    if type(valid) is not int or not 0 <= valid <= size:
        raise ValueError('Invalid nonterminal pair count')
    context = manifest['context']
    if (context.get('evidence_kind') != 'real_rollout'
            or context.get('scope') != 'new_rollout_after_full_checkpoint_restore'):
        raise ValueError('Real restored-learner rollout evidence is required')


def validate_supervised_job(ledger_path, stage, *, root, parent_pid=None):
    """This worker must be accounted by the existing serialized GPU driver.

    It does not acquire a second lock, allocate its own budget or start a driver.
    Parent/ledger/source identities are checked before constructing a simulator.
    """
    required = CORE_FILES + ('scripts/capture_him_auxiliary.py',
                'src/experiment_control/him_auxiliary_capture.py',
                'src/experiment_control/him_auxiliary_audit.py',
                'src/experiment_control/blind_training.py')
    return require_supervised_job(ledger_path, stage, root=root, required_files=required, parent_pid=parent_pid)


def read_checkpoint_num_envs(env_path):
    """Read only scene.num_envs; do not construct training YAML Python objects."""
    import yaml
    node = yaml.compose(Path(env_path).read_text(), Loader=yaml.SafeLoader)
    for key in ('scene', 'num_envs'):
        if not isinstance(node, yaml.MappingNode):
            raise ValueError('Missing/ambiguous original scene.num_envs')
        values = [value for name, value in node.value
                  if isinstance(name, yaml.ScalarNode) and name.value == key]
        if len(values) != 1:
            raise ValueError('Missing/ambiguous original scene.num_envs')
        node = values[0]
    if not isinstance(node, yaml.ScalarNode) or node.tag != 'tag:yaml.org,2002:int':
        raise ValueError('Original scene.num_envs must be an integer')
    value = int(node.value)
    if value <= 0:
        raise ValueError('Original scene.num_envs must be a positive integer')
    return value
