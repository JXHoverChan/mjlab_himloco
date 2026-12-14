"""Finish the unrun nominal posture stage of the frozen 5.1 campaign.

Keep the original failure and the frozen training/evaluation sources unchanged.
The only executable GPU stage is the already-admitted posture assessment.
"""
from __future__ import annotations

from src.experiment_control.server_runtime import candidate_capacity_available

import argparse
import fcntl
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import signal
import sys

from scripts.run_blind_locomotion_campaign import Campaign, UserHold
from scripts.run_him_objective_candidate import (
    CANDIDATE, ENVS, ROOT, SEEDS, TARGET, VERSION, closure, read, review_screen, training_receipt,
)
from scripts.run_lp_acrl_cycle import now, sha, validate_runtime_provenance, write_json
from src.experiment_control.paper_tracking_goal import assess_benchmark
from src.experiment_control.server_runtime import GPU_LOCK, require_server_workspace, validate_gpu_ledger_binding


def require_no_hold(paths):
    for path in paths:
        for marker in ('PAUSE', 'STOP', 'MANUAL_GOAL_HOLD'):
            if (path/marker).exists():
                raise UserHold(f'Explicit hold: {path/marker}')


class PostureRecovery(Campaign):
    def guard(self):
        require_no_hold((self.origin, self.args.contract.parent/'event_driven_wait'))
        super().guard()


def collect_posture(campaign, target, checkpoint):
    """Complete the admitted native worker independently of the broken dispatcher.

    This is assessment recovery, not an alternative policy/physics implementation.
    The original worker, physical reference, batch, guard and output schema stay
    unchanged. The frozen failing dispatcher and its manifest remain untouched.
    """
    from src.experiment_control.posture_probe import admitted_posture_env_counts
    reference = campaign.posture_reference
    if campaign.state['selected_num_envs'] not in admitted_posture_env_counts(reference):
        raise RuntimeError('Posture training batch differs from reviewed admission')
    stage = f'posture_{target}'
    directory = campaign.output / stage
    campaign.run(stage, [sys.executable, '-u', '-m', 'scripts.diagnose_flat_posture',
        '--checkpoint', str(checkpoint), '--cpu-reference', reference['cpu_reference_directory'],
        '--physical-reference-only', '--output-dir', str(directory),
        '--ledger', str(campaign.args.ledger), '--stage', stage,
        '--num-envs', str(campaign.state['selected_num_envs'])], timeout_seconds=1200)
    result = read(directory / 'posture_quality.json')
    if (result.get('schema') != 'original-backend-nominal-posture-v2-onset'
            or result['status'] != 'collected' or result['checkpoint_sha256'] != sha(checkpoint)
            or result['nan_guard_class'] != 'TrainingNanGuard' or result['policy_unchanged'] is not True
            or result['groups'] != 28 or len(result['runs']) != 28
            or result['num_envs'] != campaign.state['selected_num_envs']
            or result['robot_drive_solver_check']['status'] != 'passed'
            or result['initial_state_check']['status'] != 'passed'
            or result['cpu_reference_role'] != 'physical_model_and_reset_only'):
        raise RuntimeError('Posture numerical/source/checkpoint evidence is incomplete')
    record = dict(directory=str(directory), sha256=sha(directory / 'posture_quality.json'),
        assessment_schema=result['schema'], accepted=result['accepted'],
        accepted_runs=result['accepted_runs'], total_runs=28)
    campaign.state.setdefault('posture_assessments', {})[str(target)] = record
    campaign.publish()


def prepare(args, origin, output):
    base = origin.parent
    state_path = origin/'state.json'
    state = read(state_path)
    plan_path = origin/'plan_at_launch.json'
    plan = read(plan_path)
    pointer = read(base/'current_campaign.json')
    if (ROOT.name != VERSION or plan['source_root'] != str(ROOT) or plan['output'] != str(origin)
            or pointer['remote_state'] != str(state_path) or pointer['plan_sha256'] != sha(plan_path)
            or args.failed_state_sha256 != sha(state_path) or output.exists()):
        raise ValueError('Recovery does not match the active failed campaign and original launch plan')
    require_no_hold((base, base/'event_driven_wait', origin))
    stages = {f'eval_{TARGET}_seed{s}' for s in SEEDS}
    verified = {f'train_{TARGET}', 'verify_checkpoint'} | stages | {s+'_compare' for s in stages}
    if (state['status'] != 'failed' or state['stage'] != 'engineering_candidate_stopped'
            or state['error'] != "name 'admitted_posture_env_counts' is not defined" or state['candidate'] != CANDIDATE
            or state['completed_updates'] != TARGET or state['selected_num_envs'] != ENVS
            or state['startup_verified'] is not True or state['child_pid'] is not None
            or state['exit_codes'] != dict.fromkeys(verified, 0)
            or Path(f'/proc/{state["driver_pid"]}').exists() or (origin/f'posture_{TARGET}').exists()):
        raise ValueError('Expected verified training and both evaluations, with no prior posture job')
    contract = read(args.contract)
    ledger = read(args.ledger)
    if sha(args.contract) != plan['contract_sha256']:
        raise ValueError('Goal contract changed')
    validate_gpu_ledger_binding(ledger, contract, plan['contract_sha256'])
    original_jobs = [job for job in ledger['jobs'] if job.get('campaign') == str(origin)]
    if (ledger['candidate_configurations'].count(CANDIDATE) != 1
            or not candidate_capacity_available(len(ledger['candidate_configurations']), contract['limits']['major_candidate_training_configurations'], additional=0)
            or any(job['status'] == 'running' or job.get('campaign') == str(output) for job in ledger['jobs'])
            or len(original_jobs) != len(stages)+1
            or {j['name'] for j in original_jobs if j['status'] == 'complete'} != {f'train_{TARGET}'} | stages):
        raise ValueError('Existing jobs or candidate accounting do not match the recovery scope')
    source = read(plan['source_manifest'])
    if set(source) != closure(ROOT) or source != read(origin/'source_hashes.json'):
        raise ValueError('Frozen original release manifest differs')
    driver = Path(__file__).resolve()
    source[str(driver.relative_to(ROOT))] = args.driver_sha256
    checkpoint = Path(state['checkpoint'])
    run = checkpoint.parent
    completion_path = run/'checkpoint_complete.json'
    completion = read(completion_path)
    verified_checkpoint = read(origin/'verify_checkpoint.log')
    training_receipt(run, plan)
    h = sha(checkpoint)
    if (checkpoint.name != f'model_{TARGET-1}.pt' or str(run) != state['run_dir']
            or h != state['checkpoint_sha256'] or h != completion['sha256']
            or completion['checkpoint'] != str(checkpoint) or completion['completed_updates'] != TARGET
            or completion['nan_guard_enabled'] is not True or completion['guard_class'] != 'TrainingNanGuard'
            or verified_checkpoint['checkpoint_sha256'] != h
            or verified_checkpoint['completed_learning_iterations'] != TARGET):
        raise ValueError('Checkpoint identity or numerical verification differs')
    reused = dict(plan['immutable'])
    reused.update({str(state_path): args.failed_state_sha256, str(plan_path): pointer['plan_sha256'], str(checkpoint): h})
    pinned = [completion_path, origin/'verify_checkpoint.log', origin/'source_hashes.json',
              run/'params/runtime_rank0.json', run/'params/resume.json', run/'params/env.yaml', run/'params/agent.yaml']
    control = read(plan['control_result'])['arms']['control']
    current, references = {}, {}
    for seed in SEEDS:
        stage, key = f'eval_{TARGET}_seed{seed}', str(seed)
        directory = origin/stage
        reference = Path(control['tracking'][key]['directory'])
        for directory_, identity in ((directory, h), (reference, control['identity']['sha256'])):
            validate_runtime_provenance(read(directory_/'runtime.json'))
            assessment = assess_benchmark(contract, directory_)
            if (assessment['checkpoint']['sha256'] != identity or assessment['evaluation_seed'] != seed
                    or assessment['tests_per_condition'] != 512 or assessment['repeats'] != 1
                    or assessment['total_trials'] != 18*512 or read(directory_/'manifest.json')['batch_size'] != 512):
                raise ValueError('Tracking evidence population or weights differ')
            pinned += [directory_/n for n in ('artifact_manifest.json', 'runtime.json')]
            if directory_ == directory:
                saved = origin/(stage+'_assessment.json')
                if assessment != read(saved):
                    raise ValueError('Persisted tracking assessment differs from the verified trials')
                current[key] = assessment
                pinned.append(saved)
            else:
                references[key] = assessment
    cpu = Path(plan['posture_cpu_reference'])
    pinned += [cpu/n for n in ('posture_quality_16001.json', 'native_posture_16001/manifest.json',
                              'native_posture_16001/SHA256.json', 'native_posture_16001/model.mjb',
                              'diagnostic_bundle_16001/manifest.json')]
    reused.update({str(f): sha(f) for f in pinned})
    deadline = datetime.fromisoformat(state['started']) + timedelta(hours=8.5)
    remaining = (deadline - datetime.now(timezone.utc)).total_seconds()
    if remaining <= 1200:
        raise RuntimeError('The original campaign window cannot accommodate the admitted posture stage')
    args.max_wall_hours = remaining/3600
    args.output_dir, args.seed = output, state['seed']
    campaign = PostureRecovery(args)
    campaign.origin = origin
    campaign.ledger, campaign.contract, campaign.contract_sha = ledger, contract, plan['contract_sha256']
    campaign.fingerprints, campaign.reused_artifacts = source, reused
    campaign.state.update(version=VERSION, workflow='command_coverage_posture_recovery', candidate=CANDIDATE,
        completed_updates=TARGET, selected_num_envs=state['selected_num_envs'], training_started=False,
        preflight_complete=True, startup_verified=True, formal_goal_complete=False,
        checkpoint=str(checkpoint), checkpoint_sha256=h, recovered_from=str(state_path),
        original_campaign_deadline=deadline.isoformat())
    # The original frozen worker accepts the historical nominal count together with
    # the explicit admission list. Both encode the verified original batch size.
    campaign.posture_reference = dict(cpu_reference_directory=str(cpu),
        num_envs=state['selected_num_envs'], admitted_num_envs=[ENVS])
    campaign.guard()
    return campaign, checkpoint, current, references


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--failed-state', type=Path, required=True)
    parser.add_argument('--failed-state-sha256', required=True)
    parser.add_argument('--driver-sha256', required=True)
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    require_server_workspace(ROOT)
    origin = args.failed_state.resolve().parent
    if args.failed_state.resolve() != origin/'state.json':
        raise ValueError('Use the preserved original state.json')
    base = origin.parent
    args.contract, args.ledger = base/'goal_contract.json', base/'gpu_ledger.json'
    output = base/'campaign_5_1_assessment_recovery'

    def interrupt(signum, _frame):
        raise RuntimeError(f'Signal {signum}; no retry')

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, interrupt)
    with GPU_LOCK.open('a') as gpu_lock, (base/'gpu_ledger.lock').open('a') as ledger_lock:
        for lock in (gpu_lock, ledger_lock):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        c, checkpoint, current, references = prepare(args, origin, output)
        if args.preflight_only:
            if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
                raise RuntimeError('Preflight requires CUDA_VISIBLE_DEVICES empty')
            print('Verified frozen sources, checkpoint, both assessment layouts, budget and 16384-env posture admission.')
            return
        output.mkdir()
        c.owns_output = c.owns_ledger = True
        write_json(output/'source_hashes.json', c.fingerprints)
        write_json(output/'recovery_manifest.json', {'original_artifacts': c.reused_artifacts,
            'scope': 'only posture_22001; no training or tracking reruns', 'reference': c.posture_reference})
        try:
            c.publish()
            collect_posture(c, TARGET, checkpoint)
            posture = c.state['posture_assessments'][str(TARGET)]
            dest = Path(posture['directory'])
            validate_runtime_provenance(read(dest/'runtime.json'))
            if sha(dest/'runtime.json') != read(dest/'posture_quality.json')['runtime_sha256']:
                raise ValueError('Posture runtime receipt differs')
            c.guard()
            batch = dict(completed_updates=TARGET, assessment=current[str(SEEDS[0])],
                         second_evaluation_seed=current[str(SEEDS[1])], posture=posture)
            result = output/'result.json'
            write_json(result, dict(batch=batch, control=references,
                                     screen=review_screen(current, references, posture)))
            c.state.update(stages=[batch], status='needs_diagnosis', stage='engineering_review',
                           result=str(result), result_sha256=sha(result), finished=now())
        except BaseException as exc:
            c.stop_child()
            c.state.update(status='paused_user' if isinstance(exc, UserHold) else 'failed',
                           stage='engineering_assessment_recovery_stopped', error=str(exc), finished=now())
            raise
        finally:
            c.publish()


if __name__ == '__main__':
    main()
