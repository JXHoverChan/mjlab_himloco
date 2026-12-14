"""Server-only frozen-policy probe of the original HIM action interface.

The author uses a 100-unit action boundary. This diagnostic stops before applying
an excursion beyond that boundary; it never clips or changes actions, rewards,
observations, weights, normalizers, or curriculum scores. It is not an evaluation.
"""
from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys

from scripts.run_blind_locomotion_campaign import Campaign
from scripts.run_lp_acrl_cycle import now, sha, source_paths, validate_selected_runtime, write_json
from src.experiment_control.server_runtime import GPU_LOCK, require_server_workspace, require_supervised_job

ROOT = Path(__file__).resolve().parents[1]
STAGE = 'frozen_stochastic_action_probe'
FILES = ('scripts/diagnose_him_action_contract.py', 'scripts/run_blind_locomotion_campaign.py',
         'scripts/run_lp_acrl_cycle.py', 'src/experiment_control/blind_training.py',
         'src/experiment_control/server_runtime.py', 'src/nan_diagnostics.py',
         'src/mujoco_warp_runtime.py', 'mujoco_warp.runtime.local.json')
AUTHOR_ACTION_BOUND = 100.0


def read(path):
    return json.loads(Path(path).read_text())


def worker(args):
    scope = require_supervised_job(args.ledger, STAGE, root=ROOT, required_files=FILES)
    parent = Path(scope['campaign'])
    if args.output_dir != parent / STAGE:
        raise ValueError('Worker output differs from its supervised stage')
    inputs = read(parent / 'probe_inputs.json')
    if inputs['checkpoint_sha256'] != sha(args.checkpoint):
        raise RuntimeError('Frozen probe checkpoint changed')
    from src.mujoco_warp_runtime import configure_runtime
    configure_runtime()
    from src.experiment_control.blind_training import create_runner
    import numpy as np
    import torch
    from rsl_rl.utils import check_nan

    args.output_dir.mkdir()
    env = None
    try:
        torch.manual_seed(42)
        env, wrapped, runner, _ = create_runner(args.num_envs, args.output_dir, 42,
                                                runtime_role='frozen_stochastic_action_contract_diagnosis')
        runner.load(str(args.checkpoint))
        runner.alg.eval_mode()
        actor = runner.alg.get_policy()
        original = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}
        obs = wrapped.get_observations()
        stats = []
        peak = -1.0
        result = {'status': 'no_reproduction', 'optimizer_updates': 0,
                  'diagnostic_only_not_tracking_evaluation': True,
                  'author_action_boundary': AUTHOR_ACTION_BOUND, 'actions_modified': False,
                  'num_envs': args.num_envs, 'checkpoint_sha256': inputs['checkpoint_sha256']}
        with torch.inference_mode():
            for step in range(args.steps):
                history = obs[actor.source_obs_group]
                actions = actor(obs, stochastic_output=True)
                mean = actor.output_mean
                maximum = float(actions.abs().max())
                current = {'step': step, 'action_abs_max': maximum,
                           'mean_abs_max': float(mean.abs().max()),
                           'std_max': float(actor.output_std.max()),
                           'history_abs_max': float(history.abs().max())}
                stats.append(current)
                if maximum > peak:
                    peak = maximum
                    ids = actions.abs().amax(1).topk(8).indices
                    velocity, latent = actor.source_encoder.policy_features(history)
                    data = {'env_ids': ids, 'history': history[ids],
                            'actor_normalized': actor.obs_normalizer(history[ids, -1]),
                            'source_normalized': actor.source_encoder.obs_normalizer(history[ids].flatten(1)),
                            'velocity_estimated': velocity[ids], 'latent': latent[ids],
                            'velocity_true': env.scene['robot'].data.root_link_lin_vel_b[ids],
                            'raw_action': actions[ids], 'mean': mean[ids],
                            'std': actor.output_std[ids], 'qpos': env.sim.data.qpos[ids],
                            'qvel': env.sim.data.qvel[ids], 'ctrl': env.sim.data.ctrl[ids],
                            'previous_action': env.action_manager.action[ids]}
                    np.savez_compressed(args.output_dir / 'highest_action_inputs.npz',
                                        step=np.array(step), **{k: v.cpu().numpy().copy() for k, v in data.items()})
                if maximum > AUTHOR_ACTION_BOUND:
                    result.update(status='captured_action_contract_excursion', first_excursion=current,
                                  stopped_before_applying_excursion=True)
                    break
                obs, rewards, dones, _ = wrapped.step(actions)
                check_nan(obs, rewards, dones)
                if (step + 1) % 48 == 0:
                    print(json.dumps({'probe_progress': step + 1, 'peak_action': peak}), flush=True)
        for k, v in actor.state_dict().items():
            torch.testing.assert_close(v.cpu(), original[k], rtol=0, atol=0)
        result.update(steps_observed=len(stats), max_action=peak, policy_and_normalizers_unchanged=True,
                      raw_reward_and_physics_unchanged=True, finished=now())
        write_json(args.output_dir / 'step_statistics.json', stats)
        write_json(args.output_dir / 'result.json', result)
        write_json(args.output_dir / 'artifact_manifest.json',
                   {str(p.relative_to(args.output_dir)): sha(p) for p in args.output_dir.rglob('*') if p.is_file()})
        print(json.dumps(result), flush=True)
    finally:
        if env is not None:
            env.close()


def supervise(args):
    with GPU_LOCK.open('a') as gpu, args.ledger.with_suffix('.lock').open('a') as budget:
        fcntl.flock(gpu, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(budget, fcntl.LOCK_EX | fcntl.LOCK_NB)
        contract = read(args.contract)
        ledger = read(args.ledger)
        if (ledger['contract_sha256'] != sha(args.contract)
                or ledger['limit_gpu_seconds'] != contract['limits']['server_gpu_hours'] * 3600
                or any(j['status'] == 'running' for j in ledger['jobs'])):
            raise RuntimeError('Budget identity or ownership not clear')
        state = read(args.campaign_state)
        if (state['status'] != 'needs_diagnosis' or state['completed_updates'] != 16001
                or state['training_continuation_admitted'] is not False
                or state['selected_num_envs'] != args.num_envs):
            raise ValueError('This bounded diagnosis requires the reviewed mature 2.12 pause and unchanged world count')
        parent = Path(state['source_root'])
        original = read(args.campaign_state.parent / 'source_hashes.json')
        for name, digest in original.items():
            if sha(parent / name) != digest:
                raise RuntimeError('Frozen parent source changed: ' + name)
            if name.startswith(('src/tasks/', 'src/benchmarks/')) or name in (
                    'src/experiment_control/blind_training.py', 'scripts/train.py', 'mujoco_warp.runtime.local.json'):
                if sha(ROOT / name) != digest:
                    raise RuntimeError('Probe changed training/evaluation semantics: ' + name)
        validate_selected_runtime(ROOT / 'mujoco_warp.runtime.local.json')
        campaign = Campaign(args)
        campaign.contract, campaign.contract_sha, campaign.ledger = contract, sha(args.contract), ledger
        files = set(source_paths()) | set((ROOT / 'src/experiment_control').glob('*.py')) | {ROOT / p for p in FILES}
        campaign.fingerprints = {str(p.relative_to(ROOT)): sha(p) for p in sorted(files)}
        campaign.reused_artifacts = {str(args.checkpoint): sha(args.checkpoint),
                                    str(args.campaign_state): sha(args.campaign_state),
                                    str(args.campaign_state.parent / 'source_hashes.json'): sha(args.campaign_state.parent / 'source_hashes.json')}
        campaign.guard()
        campaign.output.mkdir(parents=True, exist_ok=False)
        campaign.owns_output = campaign.owns_ledger = True
        campaign.state.update(workflow=STAGE, training_started=False, checkpoint=str(args.checkpoint))
        write_json(campaign.output / 'source_hashes.json', campaign.fingerprints)
        write_json(campaign.output / 'probe_inputs.json', {'checkpoint_sha256': sha(args.checkpoint),
                   'checkpoint': str(args.checkpoint), 'reference_state': str(args.campaign_state),
                   'steps': args.steps, 'num_envs': args.num_envs,
                   'scope': 'Stochastic frozen policy on the actual training task distribution; no optimizer updates.'})
        campaign.publish()
        try:
            command = [sys.executable, '-u', '-m', 'scripts.diagnose_him_action_contract', '--worker',
                       '--ledger', str(args.ledger), '--campaign-state', str(args.campaign_state),
                       '--checkpoint', str(args.checkpoint), '--output-dir', str(campaign.output / STAGE),
                       '--steps', str(args.steps), '--num-envs', str(args.num_envs)]
            campaign.run(STAGE, command, timeout_seconds=1100)
            campaign.guard()
            result = read(campaign.output / STAGE / 'result.json')
            if (result['optimizer_updates'] != 0 or not result['policy_and_normalizers_unchanged']
                    or result['actions_modified']):
                raise RuntimeError('Probe intervened in the frozen policy')
            campaign.state.update(status='complete', stage='diagnosis_captured', result=result, finished=now())
        except BaseException as error:
            campaign.state.update(status='failed', stage='diagnosis_failed', error=repr(error), finished=now())
            raise
        finally:
            campaign.stop_child()
            campaign.publish()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ledger', type=Path, required=True)
    p.add_argument('--campaign-state', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--num-envs', type=int, default=16384)
    p.add_argument('--steps', type=int, default=1100)
    p.add_argument('--worker', action='store_true')
    args = p.parse_args()
    require_server_workspace(ROOT)
    if args.num_envs != 16384 or not 1 <= args.steps <= 1100:
        p.error('Retain the actual world count and bounded diagnostic horizon')
    args.contract = args.ledger.parent / 'goal_contract.json'
    args.max_wall_hours, args.seed = 0.4, 42
    for name in ('ledger', 'campaign_state', 'checkpoint', 'contract'):
        setattr(args, name, getattr(args, name).resolve(strict=True))
    args.output_dir = args.output_dir.resolve()
    (worker if args.worker else supervise)(args)


if __name__ == '__main__':
    main()
