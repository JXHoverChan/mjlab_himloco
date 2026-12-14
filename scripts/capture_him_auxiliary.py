"""服务器受控诊断：完整恢复权重后采样，在首次HIM辅助更新前保存并结束。

仅供记入全局GPU账本的流水线子阶段调用，不是独立训练入口。它不对
正在训练的进程安装回调；新采样不能称为原训练失败前的同一批轨迹。
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--num-envs', type=int, required=True)
    parser.add_argument('--ledger', type=Path, required=True)
    parser.add_argument('--stage', required=True)
    args = parser.parse_args(argv)
    # No simulator, torch CUDA operation, output or checkpoint read on local hosts.
    from src.experiment_control.server_runtime import require_server_workspace
    require_server_workspace(ROOT)
    from src.experiment_control.him_auxiliary_capture import (
        capture_next_runner_auxiliary, validate_production_capture, validate_supervised_job,
        read_checkpoint_num_envs)
    supervision = validate_supervised_job(args.ledger, args.stage, root=ROOT)
    from src.benchmarks.blind_loco.policy import TupleSafeLoader, sha_file
    from src.experiment_control.him_auxiliary_audit import _same, _finite, _cpu_tree
    from src.experiment_control.blind_training import create_runner
    import torch
    import yaml

    checkpoint = args.checkpoint.resolve()
    agent_path = checkpoint.parent/'params/agent.yaml'
    env_path = checkpoint.parent/'params/env.yaml'
    if args.num_envs != read_checkpoint_num_envs(env_path):
        raise ValueError('Capture environment count differs from the original production run')
    with agent_path.open() as stream:
        agent_cfg = yaml.load(stream, Loader=TupleSafeLoader)
    if args.num_envs < 12288:
        raise ValueError('Do not substitute a small parallel rollout for production Sinkhorn inputs')
    if agent_cfg['num_steps_per_env'] != 24 or agent_cfg['algorithm']['num_mini_batches'] != 8:
        raise ValueError('This diagnostic worker is for the current 24-step/8-minibatch recipe')
    if agent_cfg['algorithm']['num_learning_epochs'] != 5 or agent_cfg['clip_actions'] is not None:
        raise ValueError('The production update/action contract differs')
    package = torch.load(checkpoint, map_location='cpu', weights_only=False)
    required = ('actor_state_dict', 'critic_state_dict', 'target_encoder_state_dict',
                'prototypes', 'ppo_optimizer_state_dict', 'encoder_optimizer_state_dict',
                'completed_learning_iterations')
    if any(key not in package for key in required) or not (package.get('infos') or {}).get('lp_acrl'):
        raise ValueError('Full learner and LP state are required; actor-only loading is not this audit')
    _finite({key: package[key] for key in required})
    completed = package['completed_learning_iterations']
    if type(completed) is not int or completed < 0:
        raise ValueError('Invalid successful-update counter')
    context = {**supervision, 'evidence_kind': 'real_rollout',
               'capture_boundary': 'after_lr_sync_before_auxiliary_step',
               'scope': 'new_rollout_after_full_checkpoint_restore',
               'checkpoint': str(checkpoint), 'checkpoint_sha256': sha_file(checkpoint),
               'agent_config_sha256': sha_file(agent_path), 'env_config_sha256': sha_file(env_path),
               'restored_completed_updates': completed,
               'num_envs': args.num_envs, 'rollout_steps': 24, 'mini_batches': 8,
               'collector_source_sha256': {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
                   for p in ('scripts/capture_him_auxiliary.py',
                             'src/experiment_control/him_auxiliary_capture.py')}}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    def write(value):
        dest = args.output_dir/'result.json'; temp = dest.with_suffix('.json.tmp')
        temp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n'); temp.replace(dest)
    started = time.time()
    record = {'status': 'initializing', 'started_unix': started, 'context': context}
    write(record)
    env = None
    try:
        env, wrapped, runner, actor_inputs = create_runner(args.num_envs, args.output_dir,
                                                          seed=agent_cfg['seed'], agent_cfg=agent_cfg,
                                                          runtime_role='blind_him_full_auxiliary_capture')
        # Standard runner load restores both optimizers, all networks, prototypes,
        # normalization and LP state, and explicitly resets uncheckpointed physics.
        runner.load(str(checkpoint), strict=True)
        restored = _cpu_tree(runner.alg.save())
        if any(not _same(restored[key], package[key]) for key in required):
            raise RuntimeError('Full learner restore differs from the original checkpoint')
        del package, restored
        manifest = capture_next_runner_auxiliary(runner, deepcopy(agent_cfg), args.output_dir/'snapshot',
                                                 context=context)
        validate_production_capture(manifest, num_envs=env.num_envs, rollout_steps=24, mini_batches=8)
        if runner.alg.completed_learning_iterations != completed:
            raise RuntimeError('Dedicated diagnostic unexpectedly completed a learning update')
        record.update(status='captured_not_evaluated', finished_unix=time.time(),
                      full_learner_restore_verified=True, actor_input_contract=actor_inputs,
                      batch_size=manifest['batch_size'], valid_nonterminal_pairs=manifest['valid_nonterminal_pairs'],
                      no_successful_learning_update=True, no_ppo_or_him_optimizer_step=True,
                      original_checkpoint_unchanged=sha_file(checkpoint)==context['checkpoint_sha256'])
        if not record['original_checkpoint_unchanged']:
            raise RuntimeError('Source checkpoint changed during capture')
        write(record); print(json.dumps(record, indent=2), flush=True)
    except BaseException as error:
        record.update(status='failed', finished_unix=time.time(), error=repr(error))
        write(record)
        raise
    finally:
        if env is not None:
            env.close()


if __name__ == '__main__':
    main()
