"""Server-only, same-parent 2000-update adaptive versus uniform sampling pair.

This is an explicitly reviewed experiment, not a permissive continuation path.
Every pre-existing numerical source byte must match the verified parent release
(except its version label). The sole training-command intervention is sampling.
Both arms keep the original resource, source, NaN, provenance and budget gates.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
ADDITIONS = ('scripts/run_him_sampling_ablation.py', 'src/experiment_control/him_sampling_ablation.py')


def validate_sampling_review(review, root, *, process_alive):
    from scripts.continue_blind_locomotion_campaign import validate_review, digest
    from src.experiment_control.him_sampling_ablation import validate_ablation_bounds
    from src.experiment_control.him_interface_recipe import VERSION
    from src.experiment_control.blind_training import REWARD_PROFILE
    if (review.get('schema') != 'reviewed-him-sampling-ablation-v1'
            or review.get('version') != VERSION or str(root) != review.get('source_root')
            or review.get('arms') != ['adaptive', 'uniform']
            or review.get('only_training_intervention') != 'env.lp_acrl.sampling'):
        raise ValueError('Require the exact prespecified two-arm sampling experiment')
    parent_review = review['parent_review']
    previous = json.loads(Path(parent_review['previous_state']).read_text())
    ledger = json.loads(Path(parent_review['ledger']).read_text())
    targets = validate_review(parent_review, previous, version=previous['version'],
        reward_profile=REWARD_PROFILE, source_root=Path(previous['source_root']),
        candidate_configurations=ledger['candidate_configurations'], process_alive=process_alive)
    if len(targets) != 1 or any(j['status'] == 'running' for j in ledger['jobs']):
        raise ValueError('Exactly one bounded node per arm and no unresolved GPU reservation required')
    expected_candidate = f'{VERSION}-uniform-epte-sampling-env{parent_review["num_envs"]}-mb8'
    if (review.get('uniform_configuration_id') != expected_candidate
            or expected_candidate in ledger['candidate_configurations']):
        raise ValueError('The one new uniform candidate must have its exact uncharged configuration identity')
    contract = json.loads(Path(parent_review['contract']).read_text())
    if (digest(parent_review['contract']) != parent_review['contract_sha256']
            or ledger['contract_sha256'] != parent_review['contract_sha256']
            or ledger['limit_gpu_seconds'] != contract['limits']['server_gpu_hours'] * 3600):
        raise ValueError('Original goal or GPU ledger identity differs')
    validate_ablation_bounds(start=parent_review['completed_updates'], target=targets[0],
        max_wall_hours=review['max_wall_hours'],
        remaining_gpu_hours=(ledger['limit_gpu_seconds']-ledger['consumed_gpu_seconds'])/3600,
        candidate_count=len(ledger['candidate_configurations']),
        candidate_cap=contract['limits']['major_candidate_training_configurations'])
    old_version = tuple(map(int, previous['version'].split('.')))
    new_version = tuple(map(int, VERSION.split('.')))
    if len(new_version) != 2 or new_version[0] != old_version[0]+1 or new_version[1] < 0:
        raise ValueError('Replacing the curriculum module requires the next major version')
    label = 'src/experiment_control/him_interface_recipe.py'
    old_root = Path(previous['source_root'])
    hashes = json.loads(Path(parent_review['previous_source_manifest']).read_text())
    for relative, expected in hashes.items():
        if relative == label:
            expected_text = (old_root/relative).read_text().replace(
                f"VERSION = '{previous['version']}'", f"VERSION = '{VERSION}'", 1)
            if (root/relative).read_text() != expected_text:
                raise ValueError('Sampling ablation may not alter the established numerical recipe')
        elif digest(root/relative) != expected:
            raise ValueError('Pre-existing numerical or supervision source changed: '+relative)
    if label not in hashes or set(review.get('additional_source_sha256', {})) != set(ADDITIONS):
        raise ValueError('Complete old source closure and both new experiment files are required')
    for relative, expected in review['additional_source_sha256'].items():
        if digest(root/relative) != expected:
            raise ValueError('New experiment source differs from its reviewed bytes: '+relative)
    for marker in ('PAUSE', 'STOP'):
        if (Path(parent_review['previous_state']).parent/marker).exists():
            raise ValueError('Predecessor has an explicit manual hold')
    return parent_review, previous, targets[0]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    migrate = sub.add_parser('migrate')
    for name in ('parent', 'output', 'receipt'): migrate.add_argument('--'+name, type=Path, required=True)
    migrate.add_argument('--parent-sha256', required=True)
    run = sub.add_parser('run')
    run.add_argument('--review', type=Path, required=True)
    run.add_argument('--output-dir', type=Path, required=True)
    run.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args(argv)
    from src.experiment_control.him_interface_recipe import VERSION
    if args.command == 'migrate':
        from src.experiment_control.him_sampling_ablation import migrate_sampling_checkpoint
        print(json.dumps(migrate_sampling_checkpoint(args.parent, args.parent_sha256, args.output,
            args.receipt, version=VERSION)), flush=True)
        return

    import fcntl
    from scripts.run_blind_locomotion_campaign import Campaign, BudgetExceeded, UserHold
    from scripts.continue_blind_locomotion_campaign import checkpoint_validation_command
    from scripts.run_lp_acrl_cycle import now, sha, write_json, validate_runtime_provenance
    from src.experiment_control.him_sampling_ablation import sampling_training_command, verify_sampling_checkpoint
    from src.experiment_control.server_runtime import GPU_LOCK, require_server_workspace
    from src.experiment_control.posture_probe import admitted_posture_env_counts
    require_server_workspace(ROOT)
    review = json.loads(args.review.read_text())
    parent, previous, target = validate_sampling_review(review, ROOT,
        process_alive=lambda pid: Path(f'/proc/{pid}').exists())
    if args.preflight_only:
        print(json.dumps({'status': 'passed', 'gpu_used': False, 'version': VERSION,
            'start': parent['completed_updates'], 'target_each_arm': target,
            'arms': review['arms'], 'new_main_candidates': 1,
            'unchanged_parent_source_files': len(json.loads(Path(parent['previous_source_manifest']).read_text()))}))
        return
    top = args.output_dir.resolve()
    if top.exists(): raise FileExistsError('Never retry or overwrite an unreviewed experiment')
    # Base Campaign owns all GPU jobs and the original ledger. Locks cover both arms.
    args.contract, args.ledger = Path(parent['contract']), Path(parent['ledger'])
    args.seed, args.env_counts = parent['seed'], [parent['num_envs']]
    args.posture_reference = None
    args.capture_auxiliary_at = args.capture_actuation_at = []
    args.max_wall_hours = review['max_wall_hours']
    args.baseline, args.reference = Path(parent['baseline']), Path(parent['reference'])
    args.initial_checkpoint = args.initial_checkpoint_receipt = None
    deadline = time.monotonic()+review['max_wall_hours']*3600
    outer = {'version': VERSION, 'status': 'running', 'stage': 'initializing', 'started': now(),
        'driver_pid': os.getpid(), 'child_pid': None, 'source_root': str(ROOT), 'seed': args.seed,
        'completed_updates': parent['completed_updates'], 'stages': [], 'arm_summaries': {},
        'no_local_gpu': True, 'all_failures_retained': True, 'preflight_complete': True,
        'startup_verified': False, 'sampling_ablation': True, 'review': str(args.review),
        'target_each_arm': target, 'initial_checkpoint': parent['checkpoint']}

    def publish_outer():
        outer['heartbeat'] = now()
        write_json(top/'state.json', outer)

    class SamplingArm(Campaign):
        def publish(self):
            super().publish()
            if self.owns_output:
                outer.update(active_arm=self.mode, stage=self.mode+'/'+self.state['stage'],
                    child_pid=self.state['child_pid'], active_arm_completed_updates=self.state['completed_updates'])
                outer['arm_summaries'][self.mode] = {k: self.state.get(k) for k in
                    ('status', 'stage', 'completed_updates', 'checkpoint', 'heartbeat')}
                publish_outer()

        def guard(self):
            super().guard()
            if time.monotonic() >= deadline: raise BudgetExceeded('Prespecified complete pair wall limit reached')
            for marker in ('PAUSE', 'STOP'):
                if (top/marker).exists(): raise UserHold('Explicit '+str(top/marker))

        def execute_arm(self, mode):
            self.mode = mode
            self.initialize()
            # The new supervisor is frozen in addition to every inherited numerical source.
            for relative in ADDITIONS:
                self.fingerprints[relative] = sha(ROOT/relative)
                path = self.output/'source_at_launch'/relative
                path.parent.mkdir(parents=True, exist_ok=True);path.write_bytes((ROOT/relative).read_bytes())
            # Include inherited diagnostic-only files: the base initializer did
            # not load a new physical admission, so its optional posture list is
            # not otherwise included. Worker membership checks must stay intact.
            inherited = json.loads(Path(parent['previous_source_manifest']).read_text())
            old_root = Path(previous['source_root'])
            for relative, expected in inherited.items():
                self.reused_artifacts[str(old_root/relative)] = expected
                self.fingerprints[relative] = sha(ROOT/relative)
                snapshot = self.output/'source_at_launch'/relative
                snapshot.parent.mkdir(parents=True, exist_ok=True)
                if not snapshot.exists(): snapshot.write_bytes((ROOT/relative).read_bytes())
            write_json(self.output/'source_hashes.json', self.fingerprints)
            self.reused_artifacts.update(parent['artifacts_sha256'])
            self.reused_artifacts[str(args.review.resolve())] = sha(args.review)
            self.posture_reference = json.loads(Path(parent['posture_reference']).read_text())
            self.reused_artifacts.update(self.posture_reference['immutable_artifacts_sha256'])
            if parent['num_envs'] not in admitted_posture_env_counts(self.posture_reference):
                raise ValueError('The original posture admission does not include this parallel scale')
            self.state.update(sampling_algorithm=mode, completed_updates=parent['completed_updates'],
                inherited_successful_updates=parent['completed_updates'], selected_num_envs=parent['num_envs'],
                preflight_complete=True, startup_verified=True, source_identical_preflight_reused=True,
                previous_verified_state=parent['previous_state'], sampler_windows_rebuilt=False,
                configuration_id=parent['configuration_id'] if mode=='adaptive' else review['uniform_configuration_id'])
            outer['startup_verified'] = True
            plan = json.loads((self.output/'plan.json').read_text())
            plan.update(milestones=[target], sampling_algorithm=mode,
                parent_checkpoint=parent['checkpoint'], parent_checkpoint_sha256=parent['checkpoint_sha256'],
                initial_completed_updates=parent['completed_updates'], new_updates=2000,
                environment_transitions=2000*parent['num_envs']*24,
                configuration_id=self.state['configuration_id'], review=str(args.review),
                equal_parent_learned_state=True, score_windows_and_rng_preserved=True,
                review_required_after_last_milestone=True, independent_evaluation_seeds=[20261010, 20261110])
            write_json(self.output/'plan.json', plan)
            self.publish();self.guard();self.validate_cli_contract()
            conversion, receipt = top/'uniform_parent/model_16000.pt', top/'uniform_parent/migration.json'
            # Canonical label is derived from the reviewed successful-update count.
            conversion = conversion.with_name(f'model_{parent["completed_updates"]-1}.pt')
            if mode == 'adaptive':
                self.run('prepare_uniform_parent', [sys.executable, '-m', 'scripts.run_him_sampling_ablation',
                    'migrate', '--parent', parent['checkpoint'], '--parent-sha256', parent['checkpoint_sha256'],
                    '--output', str(conversion), '--receipt', str(receipt)], gpu=False)
            migration = json.loads(receipt.read_text())
            # Worker conversion replays this proof before GPU use; keep its output immutable thereafter.
            verify_sampling_checkpoint(parent['checkpoint'], conversion, migration)
            self.reused_artifacts.update({str(conversion): migration['output_checkpoint_sha256'], str(receipt): sha(receipt)})
            checkpoint = Path(parent['checkpoint']) if mode == 'adaptive' else conversion
            self.state['initial_checkpoint'] = str(checkpoint)
            self.run('initial_checkpoint_validation', checkpoint_validation_command(sys.executable,
                checkpoint, parent['completed_updates'], parent['initial_state_proof'], use_epte_score=True), gpu=False)
            stage = self.output/f'train_{target}';stage.mkdir()
            name = f'Go2-HIM-{VERSION}-sampling-{mode}-env{parent["num_envs"]}-seed{args.seed}'
            command = sampling_training_command(python=sys.executable, root=ROOT, stage=stage, target=target,
                name=name, num_envs=parent['num_envs'], seed=args.seed, checkpoint=checkpoint, sampling=mode)
            self.run(f'train_{target}', command, timeout_seconds=review['max_wall_hours']*3600)
            directory = Path(json.loads((stage/'run_directory.json').read_text())['run_dir'])
            validate_runtime_provenance(json.loads((directory/'params/runtime_rank0.json').read_text()))
            checkpoint = directory/f'model_{target-1}.pt'
            self.run(f'checkpoint_{target}', checkpoint_validation_command(sys.executable,
                checkpoint, target, parent['initial_state_proof'], use_epte_score=True), gpu=False)
            complete = json.loads((directory/'checkpoint_complete.json').read_text())
            if (complete['completed_updates'] != target or complete['sha256'] != sha(checkpoint)
                    or complete['nan_guard_enabled'] is not True or complete['guard_class'] != 'TrainingNanGuard'):
                raise RuntimeError('Successful-update or numerical guard completion event differs')
            resume = json.loads((directory/'params/resume.json').read_text())
            expected = parent['checkpoint_sha256'] if mode=='adaptive' else migration['output_checkpoint_sha256']
            if (resume['checkpoint_sha256'] != expected or resume['completed_iterations'] != parent['completed_updates']
                    or resume['total_iterations'] != target or resume['physical_state_restored'] is not False):
                raise RuntimeError('Arm did not resume its exact same-parent learned state')
            self.state.update(completed_updates=target, checkpoint=str(checkpoint));self.publish()
            first = self.benchmark(target, checkpoint, 20261010)
            posture = self.state['posture_assessments'][str(target)]
            second = self.benchmark(target, checkpoint, 20261110)
            entry = {'completed_updates': target, 'checkpoint': str(checkpoint), 'assessment': first,
                'second_evaluation_seed': second, 'posture_assessment': posture, 'sampling_algorithm': mode}
            self.state.update(stages=[entry], status='needs_diagnosis', stage='sampling_arm_complete', finished=now())
            self.publish()
            return entry

    current = None
    def interrupted(signum, frame):
        raise RuntimeError(f'Signal {signum}; preserve the original failure without automatic retry')
    signal.signal(signal.SIGTERM, interrupted);signal.signal(signal.SIGINT, interrupted)
    with GPU_LOCK.open('a') as gpu, args.ledger.with_suffix('.lock').open('a') as budget:
        fcntl.flock(gpu, fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(budget, fcntl.LOCK_EX|fcntl.LOCK_NB)
        # Recheck after owning both locks; preflight cannot reserve a resource.
        validate_sampling_review(review, ROOT, process_alive=lambda pid: Path(f'/proc/{pid}').exists())
        top.mkdir(parents=True);write_json(top/'review_at_launch.json', review);publish_outer()
        try:
            for mode in review['arms']:
                args.output_dir = top/mode
                current = SamplingArm(args)
                if mode == 'adaptive':
                    # Charge the one genuinely new algorithm candidate before any compute.
                    ledger = json.loads(args.ledger.read_text())
                    if review['uniform_configuration_id'] in ledger['candidate_configurations']:
                        raise ValueError('This candidate was already attempted; explicit diagnosis is required')
                    ledger['candidate_configurations'].append(review['uniform_configuration_id'])
                    write_json(args.ledger, ledger)
                entry = current.execute_arm(mode)
                outer.setdefault('completed_arms', {})[mode] = entry
                publish_outer()
                if not entry['posture_assessment']['accepted']:
                    outer.update(status='needs_diagnosis', stage='posture_admission_review',
                        reason=mode+' onset-inclusive posture failed; diagnose before any further arm', finished=now())
                    publish_outer();return
            uniform = outer['completed_arms']['uniform']
            outer.update(status='needs_diagnosis', stage='sampling_ablation_review', stages=[uniform],
                completed_updates=target, checkpoint=uniform['checkpoint'],
                posture_assessments={str(target): uniform['posture_assessment']},
                paired_control=outer['completed_arms']['adaptive'], training_continuation_admitted=False,
                reason='Both equal-parent equal-sample arms complete; independently review before another iteration',
                finished=now(), active_arm=None, child_pid=None)
            publish_outer()
        except BaseException as error:
            if current is not None: current.stop_child();current.publish()
            outer.update(status='paused_user' if isinstance(error, UserHold) else
                'stopped_budget' if isinstance(error, BudgetExceeded) else 'failed',
                error=repr(error), child_pid=None, finished=now())
            publish_outer();raise


if __name__ == '__main__':
    main()
