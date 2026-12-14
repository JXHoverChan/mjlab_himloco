"""Continue an explicitly reviewed frozen campaign, without changing its algorithm.

Freeze this supervisor with its release before launch. The review binds the completed
checkpoint, raw assessments, unchanged preflight and source files, existing budget,
and finite next milestones. All GPU jobs still use the original Campaign gates.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import sys


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_review(review, previous, *, version, reward_profile, source_root,
                    candidate_configurations, process_alive):
    """CPU-only admission; neither metrics nor a state label authorize a restart."""
    if (review.get('schema') != 'reviewed-blind-continuation-v1'
        or review.get('decision') != 'continue_unchanged_configuration'
        or review.get('version') != version
        or review.get('reward_profile') != reward_profile
        or Path(review['source_root']).resolve() != Path(source_root).resolve()):
        raise ValueError('Reviewed configuration or frozen source differs')
    same_source = (Path(previous['source_root']).resolve() == Path(source_root).resolve()
                   and previous.get('version') == version)
    transition = review.get('source_transition')
    if not same_source and (not isinstance(transition, dict)
            or transition.get('kind') != 'version-label-and-supervisor-only'
            or transition.get('previous_version') != previous['version']
            or transition.get('new_version') != version):
        raise ValueError('Reviewed configuration or frozen source differs')
    assessment_terminal = (previous.get('stage') == 'assessment_recovery_review'
        and previous.get('assessment_only_recovery') is True
        and previous.get('new_successful_updates') == 0)
    if (previous.get('status') != 'needs_diagnosis'
        or (previous.get('stage') != 'posture_admission_review' and not assessment_terminal)
        or previous.get('child_pid') is not None
        or previous.get('preflight_complete') is not True
        or previous.get('startup_verified') is not True
        or process_alive(previous['driver_pid'])):
        raise ValueError('Require reviewed terminal predecessor with no live driver/child')
    start = review.get('completed_updates')
    if (type(start) is not int or start < 1 or start != previous.get('completed_updates')
        or review.get('seed') != previous.get('seed')
        or review.get('num_envs') != previous.get('selected_num_envs')
        or type(review.get('num_envs')) is not int or review['num_envs'] < 12288):
        raise ValueError('Successful update, seed, or original parallel count differs')
    if not math.isfinite(review['max_wall_hours']) or review['max_wall_hours'] <= 0:
        raise ValueError('Require a finite positive wall-time bound')
    targets = review.get('milestones')
    if (not isinstance(targets, list) or not targets
        or any(type(t) is not int or not start < t <= 30001 for t in targets)
        or targets != sorted(set(targets))):
        raise ValueError('Require explicit increasing successful-update milestones <=30001')
    if review.get('configuration_id') not in candidate_configurations:
        raise ValueError('Continuation must retain an already charged candidate')
    checkpoint = Path(review['checkpoint'])
    if (checkpoint != Path(previous['checkpoint'])
        or checkpoint.name != f'model_{start-1}.pt'
        or digest(checkpoint) != review.get('checkpoint_sha256')):
        raise ValueError('Completed checkpoint identity differs')
    quality = previous.get('posture_assessments', {}).get(str(start), {})
    if (quality.get('assessment_schema') != 'original-backend-nominal-posture-v2-onset'
        or quality.get('accepted') is not True or quality.get('accepted_runs') != 28
        or quality.get('total_runs') != 28):
        raise ValueError('All onset-inclusive posture cases must pass')
    verified = review.get('independent_cpu_verification', {})
    if (verified.get('status') != 'passed'
        or verified.get('completed_updates') != start
        or verified.get('checkpoint_sha256') != review['checkpoint_sha256']
        or verified.get('all_28_raw_posture_recomputed_exactly') is not True
        or verified.get('runtime_and_dependency_verified') is not True
        or verified.get('tracking_conditions') != 18 or verified.get('tracking_trials') != 9216):
        raise ValueError('Complete independent tracking/posture/runtime verification required')
    artifacts = review.get('artifacts_sha256', {})
    required = {review['previous_state'], str(checkpoint), review['posture_reference'],
                review['initial_state_proof'], review['previous_source_manifest'],
                review['cpu_verification_receipt'], review['tracking_assessment']}
    if not required <= artifacts.keys():
        raise ValueError('Review does not bind every required immutable artifact')
    for name, expected in artifacts.items():
        if digest(name) != expected:
            raise ValueError('Reviewed artifact changed: ' + name)
    receipt = json.loads(Path(review['cpu_verification_receipt']).read_text())
    if any(receipt.get(key) != value for key, value in verified.items()):
        raise ValueError('Independent verification receipt differs from review')
    old_hashes = json.loads(Path(review['previous_source_manifest']).read_text())
    if not old_hashes:
        raise ValueError('Missing frozen predecessor source identity')
    old_root = Path(previous['source_root'])
    label = 'src/experiment_control/him_interface_recipe.py'
    for relative, expected in old_hashes.items():
        if Path(relative).is_absolute() or '..' in Path(relative).parts:
            raise ValueError('Invalid frozen source path')
        if digest(old_root / relative) != expected:
            raise ValueError('Frozen predecessor source changed: ' + relative)
        if same_source or relative != label:
            if digest(Path(source_root) / relative) != expected:
                raise ValueError('Unreviewed numerical/control source changed: ' + relative)
    if not same_source:
        if label not in old_hashes:
            raise ValueError('Version transition requires the frozen complete recipe')
        before = (old_root / label).read_text()
        if (Path(source_root) / label).read_text() != before.replace(
                f"VERSION = '{previous['version']}'", f"VERSION = '{version}'", 1):
            raise ValueError('Version transition cannot change the training recipe')
        old_version = tuple(map(int, previous['version'].split('.')))
        new_version = tuple(map(int, version.split('.')))
        if len(old_version) != 2 or len(new_version) != 2 or old_version[0] != new_version[0] or new_version <= old_version:
            raise ValueError('Infrastructure-only continuation requires a later minor version')
        supervisor = Path(source_root) / 'scripts/continue_blind_locomotion_campaign.py'
        if (str(supervisor) not in artifacts
                or digest(supervisor) != transition.get('supervisor_sha256')):
            raise ValueError('Reviewed continuation supervisor identity differs')
    return targets


def checkpoint_validation_command(python, checkpoint, target, initial_state_proof, *, use_epte_score):
    """Use the same explicit score contract as the regular campaign supervisor."""
    return [str(python), '-m', 'scripts.run_lp_acrl_cycle', 'validate-checkpoint', str(checkpoint),
            '--expected', str(target), '--mini-batches', '8',
            '--initial-state-proof', str(initial_state_proof),
            '--curriculum-score', 'epte_sp' if use_epte_score else 'episode_return']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--review', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    source_root = args.source_root.resolve()
    sys.path.insert(0, str(source_root))
    from scripts.run_blind_locomotion_campaign import Campaign, BudgetExceeded, UserHold
    from scripts.run_lp_acrl_cycle import now, sha, write_json, validate_runtime_provenance
    from src.experiment_control.blind_campaign import VERSION, training_command, plateau_review
    from src.experiment_control.blind_training import REWARD_PROFILE
    from src.experiment_control.him_interface_recipe import USE_EPTE_SCORE
    from src.experiment_control.server_runtime import GPU_LOCK, require_server_workspace
    from src.experiment_control.posture_probe import admitted_posture_env_counts
    import fcntl

    require_server_workspace(source_root)
    review = json.loads(args.review.read_text())
    # The imported initialize() inventories the unchanged source and budget.
    # Posture admission is supplied below by this exact reviewed continuation.
    args.contract = Path(review['contract'])
    args.ledger = Path(review['ledger'])
    args.seed = review['seed']
    args.env_counts = [review['num_envs']]
    args.posture_reference = None
    args.capture_actuation_at = []
    args.capture_auxiliary_at = []
    args.max_wall_hours = review['max_wall_hours']
    args.baseline = Path(review['baseline'])
    args.reference = Path(review['reference'])
    if args.preflight_only:
        previous = json.loads(Path(review['previous_state']).read_text())
        ledger = json.loads(args.ledger.read_text())
        validate_review(review, previous, version=VERSION, reward_profile=REWARD_PROFILE,
            source_root=source_root, candidate_configurations=ledger['candidate_configurations'],
            process_alive=lambda pid: Path(f'/proc/{pid}').exists())
        if any(job['status'] == 'running' for job in ledger['jobs']):
            raise ValueError('Unresolved GPU reservation')
        if sha(args.contract) != review['contract_sha256']:
            raise ValueError('Frozen goal contract differs')
        print(json.dumps({'status':'passed','gpu_used':False,'version':VERSION,
                         'completed_updates':review['completed_updates'],'milestones':review['milestones']}))
        return

    class ReviewedContinuation(Campaign):
        def execute(self):
            self.initialize()
            previous = json.loads(Path(review['previous_state']).read_text())
            targets = validate_review(review, previous, version=VERSION, reward_profile=REWARD_PROFILE,
                source_root=source_root, candidate_configurations=self.ledger['candidate_configurations'],
                process_alive=lambda pid: Path(f'/proc/{pid}').exists())
            if sha(args.contract) != review['contract_sha256']:
                raise ValueError('Frozen goal contract differs')
            if any((Path(review['previous_state']).parent / marker).exists() for marker in ('PAUSE', 'STOP')):
                raise ValueError('Explicit predecessor pause/stop prevents continuation')
            self.reused_artifacts.update(review['artifacts_sha256'])
            old_hashes = json.loads(Path(review['previous_source_manifest']).read_text())
            old_root = Path(previous['source_root'])
            self.reused_artifacts.update({str(old_root / name): value for name, value in old_hashes.items()})
            # Diagnostic workers validate membership in this manifest as well as hashes.
            for name, value in old_hashes.items():
                self.fingerprints[name] = sha(source_root / name)
                snapshot = self.output / 'source_at_launch' / name
                snapshot.parent.mkdir(parents=True, exist_ok=True)
                if not snapshot.exists():
                    snapshot.write_bytes((source_root / name).read_bytes())
            write_json(self.output / 'source_hashes.json', self.fingerprints)
            self.reused_artifacts[str(args.review.resolve())] = sha(args.review)
            self.reused_artifacts[str(Path(__file__).resolve())] = sha(__file__)
            self.posture_reference = json.loads(Path(review['posture_reference']).read_text())
            self.reused_artifacts.update(self.posture_reference['immutable_artifacts_sha256'])
            if review['num_envs'] not in admitted_posture_env_counts(self.posture_reference):
                raise ValueError('Reviewed original posture batch differs')
            self.state.update(completed_updates=previous['completed_updates'], checkpoint=previous['checkpoint'],
                stages=previous['stages'], selected_num_envs=review['num_envs'],
                preflight_complete=True, startup_verified=True,
                reused_verified_preflight=review['previous_state'],
                reviewed_continuation=str(args.review), training_continuation_admitted=True)
            plan = json.loads((self.output / 'plan.json').read_text())
            plan.update(milestones=targets, previous_state=review['previous_state'],
                initial_completed_updates=review['completed_updates'],
                checkpoint=review['checkpoint'], checkpoint_sha256=review['checkpoint_sha256'],
                configuration_id=review['configuration_id'], new_candidate_charged=False,
                preflight_reused_with_exact_source_and_artifact_hashes=True,
                review_required_after_last_milestone=True, independent_evaluation_seeds=[20261010, 20261110])
            write_json(self.output / 'plan.json', plan)
            self.guard()
            self.validate_cli_contract()
            checkpoint = Path(review['checkpoint'])
            for target in targets:
                stage = self.output / f'train_{target}'
                stage.mkdir()
                name = f'Go2-HIM-LP-ACRL-{VERSION}-paper-aligned-cont-env{review["num_envs"]}-seed{args.seed}'
                command = training_command(sys.executable, source_root, stage, target, name,
                    num_envs=review['num_envs'], seed=args.seed, checkpoint=checkpoint)
                self.run(f'train_{target}', command, timeout_seconds=args.max_wall_hours * 3600)
                directory = Path(json.loads((stage / 'run_directory.json').read_text())['run_dir'])
                validate_runtime_provenance(json.loads((directory / 'params/runtime_rank0.json').read_text()))
                checkpoint = directory / f'model_{target-1}.pt'
                self.run(f'checkpoint_{target}', checkpoint_validation_command(sys.executable,
                    checkpoint, target, review['initial_state_proof'], use_epte_score=USE_EPTE_SCORE), gpu=False)
                complete = json.loads((directory / 'checkpoint_complete.json').read_text())
                if (complete['completed_updates'] != target or complete['sha256'] != sha(checkpoint)
                    or not complete['nan_guard_enabled'] or complete['guard_class'] != 'TrainingNanGuard'):
                    raise RuntimeError('Checkpoint counters or numerical diagnosis event differs')
                self.state.update(completed_updates=target, checkpoint=str(checkpoint))
                self.publish()
                result = self.benchmark(target, checkpoint, 20261010)
                record = self.state['posture_assessments'][str(target)]
                entry = dict(completed_updates=target, checkpoint=str(checkpoint), assessment=result,
                    posture_assessment=record)
                self.state['stages'].append(entry)
                if not record['accepted']:
                    self.state.update(status='needs_diagnosis', stage='posture_admission_review',
                        training_continuation_admitted=False, finished=now(),
                        reason='Onset-inclusive posture failed; diagnose before further training')
                    self.publish()
                    return
                entry['second_evaluation_seed'] = self.benchmark(target, checkpoint, 20261110)
                self.publish()
                plateau = plateau_review(self.state['stages'])
                if plateau is not None:
                    self.state.update(plateau, training_continuation_admitted=False, finished=now())
                    self.publish()
                    return
            self.state.update(status='needs_diagnosis', stage='posture_admission_review',
                training_continuation_admitted=False, posture_review_completed_updates=targets[-1],
                reason='Reviewed unchanged continuation complete; review both tracking seeds and posture', finished=now())
            self.publish()

    campaign = ReviewedContinuation(args)
    def interrupted(signum, frame):
        raise RuntimeError(f'Signal {signum}; preserve evidence, no automatic retry')
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    with GPU_LOCK.open('a') as gpu, args.ledger.with_suffix('.lock').open('a') as budget:
        fcntl.flock(gpu, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(budget, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            campaign.execute()
        except BaseException as error:
            campaign.stop_child()
            status = ('paused_user' if isinstance(error, UserHold) else
                      'stopped_budget' if isinstance(error, BudgetExceeded) else 'failed')
            campaign.state.update(status=status, error=repr(error), finished=now())
            campaign.publish()
            raise


if __name__ == '__main__':
    main()
