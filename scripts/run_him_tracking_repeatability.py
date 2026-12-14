"""Re-run the frozen 4.1 tracking batch unchanged, before adding any probe.

Run this controller from beside its plan, with the frozen checkout as cwd.
Only Campaign reserves GPU time; neither the benchmark nor its release changes.
"""
from __future__ import annotations


import argparse
from collections import Counter
import fcntl
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
import signal
import sys


ARMS = ('mirror', 'control')
SEEDS = (20261010, 20261110)
SCHEMA = 'him-frozen-tracking-repeatability-v1'
TESTS = 512
TIMEOUT_SECONDS = 300
# Allow the supervisor's 10 s polling and 45 s process-group termination.
STAGE_RESERVATION_SECONDS = TIMEOUT_SECONDS + 60
GPU_RESERVATION_SECONDS = len(ARMS) * len(SEEDS) * STAGE_RESERVATION_SECONDS
WALL_LIMIT_SECONDS = 1800
RUNTIME_NAME = 'mujoco_warp.runtime.local.json'


def read(path):
    return json.loads(Path(path).read_text())


def replace_output(argv, original, replacement):
    if argv.count('--output-dir') != 1:
        raise ValueError('Expected one explicit benchmark output destination')
    index = argv.index('--output-dir') + 1
    if index >= len(argv) or argv[index] != str(original):
        raise ValueError('Archived command does not identify its own output directory')
    changed = list(argv)
    changed[index] = str(replacement)
    return changed


def compare_condition(reference, replay, *, expected_count=TESTS):
    from src.experiment_control.him_tracking_diagnosis import IDENTITY

    metrics = ('linear_error', 'angular_error')
    keys = [tuple(row[k] for k in IDENTITY) for row in reference]
    if (len(keys) != expected_count or len({k[:3] for k in keys}) != expected_count
            or keys != [tuple(row[k] for k in IDENTITY) for row in replay]):
        raise ValueError('Initial-state, terrain, command or logical trial identity differs')

    def summarize(rows):
        if any(row['survival'] not in (0, 1) for row in rows):
            raise ValueError('Invalid survival outcome')
        if any('numerical' in row['failure'].split(',') for row in rows):
            raise FloatingPointError('Numerical failure in the frozen tracking comparison')
        values = [[row[m] for row in rows] for m in metrics]
        if not all(v is not None and math.isfinite(v) and v >= 0 for xs in values for v in xs):
            raise ValueError('Every planned trial must have both finite errors')
        return {**{m: math.fsum(xs) / expected_count for m, xs in zip(metrics, values, strict=True)},
                'survived': sum(row['survival'] for row in rows),
                'failures': dict(Counter(row['failure'] for row in rows if not row['survival']))}

    changed = [{'repeat': a['repeat'], 'test': a['test'], 'level': a['level'],
                'reference': a['survival'], 'replay': b['survival'],
                'reference_failure': a['failure'], 'replay_failure': b['failure']}
               for a, b in zip(reference, replay, strict=True) if a['survival'] != b['survival']]
    return {'trials': expected_count, 'reference': summarize(reference), 'native': summarize(replay),
            'native_reference_failed_trial_id_changes': len(changed), 'changed_survival_trials': changed,
            'matched_identity_trials': expected_count}


def verify_reference(directory, contract):
    from src.benchmarks.him_tracking.results import verify_run
    from src.experiment_control.paper_tracking_goal import assess_benchmark
    from scripts.run_lp_acrl_cycle import validate_runtime_provenance

    verify = verify_run(directory)
    assessment = assess_benchmark(contract, directory)
    runtime = read(directory / 'runtime.json')
    validate_runtime_provenance(runtime)
    if (verify['conditions'] != 18 or verify['trials'] != 18 * TESTS
            or assessment['tests_per_condition'] != TESTS or assessment['repeats'] != 1
            or any(directory.rglob('*nonfinite*.npz'))):
        raise ValueError(f'Incomplete population or saved numerical failure: {directory}')
    return read(directory / 'manifest.json'), runtime, assessment


def check_holds(base, parent, output):
    from scripts.run_blind_locomotion_campaign import UserHold

    if any((p / m).exists() for p in (base, base / 'event_driven_wait', parent, output)
           for m in ('PAUSE', 'STOP', 'MANUAL_GOAL_HOLD')):
        raise UserHold('User hold exists; do not launch or continue this diagnostic')


def make_plan(args, root):
    from scripts.diagnose_him_tracking_velocity import reference_rows
    from scripts.run_lp_acrl_cycle import sha, validate_selected_runtime

    parent = args.parent_state.parent
    base = parent.parent
    if (root.name != '4.1' or args.output_dir.parent != base or args.output_dir.exists()
            or parent.name != 'campaign_4_1_mirror_pair' or sys.executable != '/opt/venv/bin/python'):
        raise ValueError('Expected an independent unused output beside the frozen 4.1 pair')
    check_holds(base, parent, args.output_dir)
    state = read(args.parent_state)
    result_path = Path(state['result'])
    if (state['source_root'] != str(root) or state['status'] != 'needs_diagnosis'
            or state['stage'] != 'paired_actor_mirror_review' or state['completed_updates'] != 19001
            or state['child_pid'] is not None or Path(f'/proc/{state["driver_pid"]}').exists()
            or result_path != parent / 'result.json' or state['result_sha256'] != args.parent_result_sha256
            or sha(result_path) != args.parent_result_sha256):
        raise ValueError('Only the reviewed terminal mirror pair can be replayed')
    result = read(result_path)
    source_manifest = parent / 'source_hashes.json'
    fingerprints = read(source_manifest)
    runtime = validate_selected_runtime(root / RUNTIME_NAME)
    immutable = {str(p): sha(p) for p in (args.parent_state, result_path, args.contract,
                                         source_manifest, Path(__file__).resolve(), Path(sys.executable))}
    immutable.update({str(p): sha(p) for p in map(Path, runtime['sources'].values())})
    contract = read(args.contract)
    jobs = []
    for arm in ARMS:
        arm_record = result['arms'][arm]
        for seed in SEEDS:
            job = f'eval_{arm}_{seed}'
            reference = parent / job
            published = arm_record['tracking'][str(seed)]
            if published['directory'] != str(reference):
                raise ValueError('Reference directory differs from the published 4.1 result')
            manifest, archived_runtime, assessment = verify_reference(reference, contract)
            if (any(published[k] != v for k, v in assessment.items() if k != 'formal_goal_complete')
                    or manifest['batch_size'] != TESTS or assessment['evaluation_seed'] != seed):
                raise ValueError('Published assessment differs from the verified original population')
            checkpoint = manifest['checkpoint']
            if (checkpoint['iteration'] != 19000 or any(arm_record['identity'][k] != checkpoint[k]
                    for k in ('sha256', 'agent_config_sha256'))):
                raise ValueError('Incorrect arm checkpoint')
            for key in ('path', 'agent_config'):
                p = Path(checkpoint[key]); expected = checkpoint['sha256' if key == 'path' else 'agent_config_sha256']
                if not p.is_relative_to(root) or sha(p) != expected:
                    raise ValueError('Live arm weights or configuration differs')
                immutable[str(p)] = expected
            software = manifest['software']
            if (software['device'] != 'cuda:0' or software['python'] != platform.python_version() or archived_runtime['python_version'] != sys.version
                    or any(version(pkg) != v for pkg, v in software['packages'].items())
                    or archived_runtime['python_executable'] != sys.executable
                    or archived_runtime['selection']['package_root'] != runtime['config']['package_root']):
                raise ValueError('Current interpreter/runtime does not match the original benchmark')
            for p, h in (software['source_sha256'] | software['robot_asset_sha256']).items():
                if fingerprints.setdefault(p, h) != h:
                    raise ValueError('Source in the original evaluation was not the frozen source: ' + p)
            outer_path = parent / (job + '.command.json')
            inner_path = reference / 'command.json'
            outer, inner = read(outer_path), read(inner_path)
            argv = outer['argv']
            if (argv[:5] != [sys.executable, '-u', '-m', 'scripts.benchmark_him_tracking', 'run']
                    or inner['user_argv'][1:] != argv[4:] or outer['cwd'] != str(root)
                    or inner['cwd'] != str(root) or outer['CUDA_VISIBLE_DEVICES'] != '0'):
                raise ValueError('Archived benchmark process contract differs')
            destination = args.output_dir / job
            updated_argv = replace_output(argv, reference, destination)
            for p in (outer_path, inner_path, reference / 'manifest.json', reference / 'runtime.json',
                      reference / 'artifact_manifest.json', reference / 'trials.sqlite'):
                immutable[str(p)] = sha(p)
            for cell in manifest['protocol']['conditions']:
                rows = reference_rows(reference, cell['name'])
                compare_condition(rows, rows)  # require finite errors and no numerical events before launch
            jobs.append({'stage': job, 'arm': arm, 'seed': seed, 'reference': str(reference),
                         'command': updated_argv, 'original_worker': inner['argv']})
    for p, h in fingerprints.items():
        relative = Path(p)
        if relative.is_absolute() or '..' in relative.parts or sha(root / relative) != h:
            raise ValueError('Frozen source or robot asset differs: ' + p)
    return {'schema': SCHEMA, 'source_root': str(root), 'parent_state': str(args.parent_state),
            'parent_result_sha256': args.parent_result_sha256, 'output_dir': str(args.output_dir),
            'scope': 'Uninstrumented repeatability only; no training, promotion or contact inference',
            'successful_training_updates_read_only': 19001, 'timeout_seconds_per_gpu_job': TIMEOUT_SECONDS,
            'gpu_reservation_seconds': GPU_RESERVATION_SECONDS, 'wall_limit_seconds': WALL_LIMIT_SECONDS,
            'gate': {'relative_mean_error_max_each_metric_each_condition': 0.01,
                     'survival_label_change_max_fraction_each_condition': 0.01},
            'source_hashes': fingerprints, 'immutable_inputs': immutable, 'jobs': jobs}


def compare_job(job, run, directory):
    from scripts.calibrate_him_tracking_replay import repeatability
    from scripts.diagnose_him_tracking_velocity import reference_rows
    from scripts.run_lp_acrl_cycle import sha

    reference = Path(job['reference'])
    old_manifest, old_runtime = read(reference / 'manifest.json'), read(reference / 'runtime.json')
    new_manifest, new_runtime, assessment = verify_reference(directory, run.contract)
    if (any(new_manifest[k] != old_manifest[k] for k in ('execution_sha256', 'compiled_physics',
            'checkpoint', 'software', 'protocol', 'batch_size', 'trials'))
            or {k: v for k, v in new_runtime.items() if k != 'pid'} !=
               {k: v for k, v in old_runtime.items() if k != 'pid'}
            or read(directory / 'command.json')['argv'] != replace_output(job['original_worker'], reference, directory)):
        raise ValueError('Repeat did not use the original benchmark execution/worker contract')
    rows = []
    for c in old_manifest['protocol']['conditions']:
        condition = c['name']
        row = compare_condition(reference_rows(reference, condition), reference_rows(directory, condition))
        row.update(condition=condition, passed=repeatability([row]))
        rows.append(row)
    hashes = {f: sha(directory / f) for f in ('manifest.json', 'artifact_manifest.json', 'runtime.json', 'trials.sqlite')}
    return {**job, 'replay': str(directory), 'replay_sha256': hashes,
            'cells': rows, 'passed_cells': sum(row['passed'] for row in rows),
            'repeatability_passed': repeatability(rows), 'assessment': assessment}


def supervise(args, root):
    from scripts.run_blind_locomotion_campaign import Campaign, BudgetExceeded, UserHold
    from scripts.run_lp_acrl_cycle import sha, write_json, now
    from src.experiment_control.server_runtime import GPU_LOCK, candidate_capacity_available

    class RepeatabilityCampaign(Campaign):
        def guard(self):
            check_holds(self.args.contract.parent, self.args.parent_state.parent, self.output)
            super().guard()

    with GPU_LOCK.open('a') as gpu, args.ledger.with_suffix('.lock').open('a') as budget:
        for lock in (gpu, budget):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if sha(args.plan) != args.plan_sha256:
            raise ValueError('Plan digest changed')
        plan = read(args.plan)
        if make_plan(args, root) != plan:
            raise ValueError('The preflight plan no longer reproduces')
        args.seed, args.max_wall_hours = 42, WALL_LIMIT_SECONDS / 3600
        run = RepeatabilityCampaign(args)
        run.contract, run.contract_sha, run.ledger = read(args.contract), sha(args.contract), read(args.ledger)
        limits = run.contract['limits']; ledger = run.ledger
        spent = ledger['consumed_gpu_seconds']
        if (ledger['contract_sha256'] != run.contract_sha or ledger['limit_gpu_seconds'] != 3600 * limits['server_gpu_hours']
                or any(j['status'] == 'running' for j in ledger['jobs'])
                or not candidate_capacity_available(len(ledger['candidate_configurations']), limits['major_candidate_training_configurations'])
                or ledger['limit_gpu_seconds'] - spent < GPU_RESERVATION_SECONDS):
            raise BudgetExceeded('The entire fixed batch and its termination margin must fit the original ledger')
        run.fingerprints = plan['source_hashes']
        run.reused_artifacts = plan['immutable_inputs'] | {str(args.plan): args.plan_sha256}
        run.guard()
        run.output.mkdir(exist_ok=False)
        run.owns_output = run.owns_ledger = True
        write_json(run.output / 'source_hashes.json', run.fingerprints)
        write_json(run.output / 'plan.json', plan)
        run.state.update(version='4.1', workflow='frozen_tracking_repeatability', training_started=False,
                         assessment_only=True, completed_updates=19001, preflight_complete=True,
                         formal_goal_complete=False, parent_state=str(args.parent_state),
                         parent_result_sha256=args.parent_result_sha256, gpu_reservation_seconds=GPU_RESERVATION_SECONDS)
        run.publish()
        results = []
        try:
            for job in plan['jobs']:
                stage = job['stage']; directory = run.output / stage
                if GPU_RESERVATION_SECONDS - (ledger['consumed_gpu_seconds'] - spent) < STAGE_RESERVATION_SECONDS:
                    raise BudgetExceeded('Insufficient diagnostic allocation including termination margin')
                run.run(stage, job['command'], timeout_seconds=TIMEOUT_SECONDS)
                run.run(stage + '_verify', [sys.executable, '-m', 'scripts.benchmark_him_tracking',
                                           'verify', str(directory)], gpu=False, timeout_seconds=90)
                run.guard()
                results.append(compare_job(job, run, directory))
                write_json(run.output / 'comparison_partial.json', results)
            passed = all(record['repeatability_passed'] for record in results)
            result = {'schema': SCHEMA, 'jobs': results, 'reproducible_without_probe': passed,
                      'contact_capture_authorized': False, 'formal_goal_complete': False,
                      'gpu_seconds': ledger['consumed_gpu_seconds'] - spent,
                      'next_step': ('Review CUDA instrumentation non-interference before any contact claim' if passed
                                    else 'Stop this GPU contact replay route; baseline not repeatable')}
            result_path = run.output / 'result.json'
            write_json(result_path, result)
            run.state.update(status='needs_diagnosis', stage='tracking_repeatability_review',
                             reproducible_without_probe=passed, finished=now(), result=str(result_path),
                             result_sha256=sha(result_path))
        except BaseException as exc:
            status = 'user_hold' if isinstance(exc, UserHold) else 'failed'
            run.state.update(status=status, stage='tracking_repeatability_interrupted',
                             error=f'{type(exc).__name__}: {exc}', finished=now())
            raise
        finally:
            run.stop_child()
            run.publish()


def main():
    if __package__ in (None, ''):
        sys.path.insert(0, str(Path.cwd()))
    from scripts.run_blind_locomotion_campaign import ROOT
    from src.experiment_control.server_runtime import require_server_workspace

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent-state', type=Path, required=True)
    parser.add_argument('--parent-result-sha256', required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--plan-sha256')
    args = parser.parse_args()
    args.parent_state = args.parent_state.resolve()
    args.output_dir = args.output_dir.resolve()
    base = args.parent_state.parent.parent
    args.contract = base / 'goal_contract.json'
    args.ledger = base / 'gpu_ledger.json'
    root = require_server_workspace(ROOT)
    if root != Path.cwd() or bool(args.plan) != bool(args.plan_sha256):
        parser.error('Run from the frozen release; provide both reviewed plan and digest to execute')
    if args.plan is None:
        print(json.dumps(make_plan(args, root), sort_keys=True, indent=2, allow_nan=False))
        return
    args.plan = args.plan.resolve()

    def interrupt(signum, _frame):
        raise InterruptedError(f'Supervisor received signal {signum}')

    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)
    supervise(args, root)


if __name__ == '__main__':
    main()
