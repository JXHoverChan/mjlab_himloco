"""Run the unchanged benchmark again, then collect matched native actuator evidence."""
from __future__ import annotations

from src.experiment_control.server_runtime import candidate_capacity_available

import argparse
import fcntl
import json
from pathlib import Path
import signal
import sys

from scripts.diagnose_him_tracking_velocity import read, reference_rows
from scripts.run_lp_acrl_cycle import now, sha, validate_runtime_provenance, validate_selected_runtime, write_json
from src.experiment_control.him_tracking_diagnosis import CONDITIONS, SEEDS, paired_outcomes
from src.experiment_control.server_runtime import GPU_LOCK, require_server_workspace


ROOT = Path(__file__).resolve().parents[1]
FILES = ('scripts/calibrate_him_tracking_replay.py', 'scripts/capture_him_actuation.py')
MAX_SECONDS = 1500


def validate_plan(args):
    require_server_workspace(ROOT)
    from src.experiment_control.him_interface_recipe import VERSION
    plan = read(args.plan)
    if (sha(args.plan) != args.plan_sha256 or plan['schema'] != 'him-tracking-replay-calibration-v1'
            or plan['version'] != VERSION or plan['seeds'] != list(SEEDS) or plan['max_seconds'] != MAX_SECONDS):
        raise ValueError('Exact preregistered calibration plan required')
    args.contract = Path(plan['contract'])
    args.ledger = args.contract.parent/'gpu_ledger.json'
    if sha(args.contract) != plan['contract_sha256'] or args.output_dir.parent != args.contract.parent:
        raise ValueError('Original experiment identity required')
    for name, expected in plan['immutable_inputs'].items():
        if sha(name) != expected:
            raise ValueError('Calibration input changed: '+name)
    for name in ('diagnosis_state','parent_manifest','sampling_state','checkpoint'):
        if plan[name] not in plan['immutable_inputs']:
            raise ValueError('Unverified input '+name)
    previous = read(plan['diagnosis_state'])
    s = read(plan['sampling_state'])
    a = s['completed_arms']['adaptive']
    if (previous['version'] != '3.2' or previous['status'] != 'needs_diagnosis'
            or previous['stage'] != 'paired_velocity_review' or previous['decision']['native_reference_matched']
            or previous['decision']['numerical_events']
            or a['checkpoint'] != plan['checkpoint'] or a['completed_updates'] != 18001
            or a['assessment']['checkpoint']['sha256'] != plan['immutable_inputs'][plan['checkpoint']]
            or Path(plan['parent_manifest']) != Path(plan['diagnosis_state']).parent/'source_hashes.json'):
        raise ValueError('Require reviewed 3.2 replay mismatch and its exact 3.1 checkpoint')
    previous_files = read(plan['parent_manifest'])
    label = 'src/experiment_control/him_interface_recipe.py'
    previous_root = Path(previous['source_root'])
    for file, digest in previous_files.items():
        if file == label:
            if (sha(previous_root/file) != digest or (ROOT/file).read_text() !=
                    (previous_root/file).read_text().replace("VERSION = '3.2'", f"VERSION = '{VERSION}'", 1)):
                raise ValueError('Calibration may not alter the recipe')
        elif sha(ROOT/file) != digest:
            raise ValueError('Unreviewed change to an inherited file: '+file)
    additions = plan['diagnostic_source_sha256']
    if set(additions) != set(FILES) or any(sha(ROOT/p) != h for p,h in additions.items()):
        raise ValueError('Frozen calibration source differs')
    refs = {seed:Path(x['directory']) for seed,x in zip(SEEDS,(a['assessment'],a['second_evaluation_seed']),strict=True)
            if x['evaluation_seed'] == seed and x['checkpoint']['path'] == plan['checkpoint']}
    if set(refs) != set(SEEDS):
        raise ValueError('Require both published evaluation seeds')
    files = set(previous_files) | set(additions)
    for ref in refs.values():
        if any(str(ref/f) not in plan['immutable_inputs'] for f in ('manifest.json','artifact_manifest.json','runtime.json')):
            raise ValueError('Reference identity missing')
        validate_runtime_provenance(read(ref/'runtime.json'))
        software = read(ref/'manifest.json')['software']
        for relative, expected in (software['source_sha256'] | software['robot_asset_sha256']).items():
            if sha(ROOT/relative) != expected:
                raise ValueError('Benchmark or robot asset differs: '+relative)
            files.add(relative)
    validate_selected_runtime(ROOT/'mujoco_warp.runtime.local.json')
    for folder in (Path(plan['diagnosis_state']).parent,Path(plan['sampling_state']).parent,args.contract.parent):
        if any((folder/x).exists() for x in ('PAUSE','STOP','MANUAL_GOAL_HOLD')):
            raise ValueError('Manual hold: '+str(folder))
    return plan, refs, files


def repeatability(rows):
    """Use the same tolerance as the previous diagnosis, not a relaxed acceptance rule."""
    return all(all(abs(row['native'][m]-row['reference'][m]) <= .01*row['reference'][m]
                   for m in ('linear_error','angular_error'))
               and row['native_reference_failed_trial_id_changes'] <= .01*row['trials'] for row in rows)


def supervise(args):
    from scripts.run_blind_locomotion_campaign import BudgetExceeded, Campaign, UserHold
    from src.experiment_control.paper_tracking_goal import assess_benchmark
    with GPU_LOCK.open('a') as gpu, args.ledger.with_suffix('.lock').open('a') as budget:
        fcntl.flock(gpu,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fcntl.flock(budget,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan, refs, files = validate_plan(args)
        args.seed, args.max_wall_hours = 42, MAX_SECONDS/3600
        run = Campaign(args)
        run.contract,run.contract_sha,run.ledger=read(args.contract),sha(args.contract),read(args.ledger)
        limit=run.contract['limits']
        if (run.ledger['contract_sha256'] != run.contract_sha
                or run.ledger['limit_gpu_seconds'] != limit['server_gpu_hours']*3600
                or run.ledger['limit_gpu_seconds']-run.ledger['consumed_gpu_seconds'] < MAX_SECONDS
                or any(x['status']=='running' for x in run.ledger['jobs'])
                or not candidate_capacity_available(len(run.ledger['candidate_configurations']), limit['major_candidate_training_configurations'])):
            raise ValueError('Calibration cannot enter the original ledger')
        run.fingerprints={name:sha(ROOT/name) for name in sorted(files)}
        run.reused_artifacts={**plan['immutable_inputs'],str(args.plan):args.plan_sha256}
        run.guard()
        run.output.mkdir(exist_ok=False)
        run.owns_output=run.owns_ledger=True
        write_json(run.output/'source_hashes.json',run.fingerprints)
        write_json(run.output/'plan.json',plan)
        run.state.update(workflow='tracking_repeatability_and_actuation',training_started=False,completed_updates=18001,
                         checkpoint=plan['checkpoint'],preflight_complete=True)
        run.publish()
        comparison=[]; captures={}
        try:
            for seed,ref in refs.items():
                stage=f'repeat_frozen_{seed}'; directory=run.output/stage
                run.run(stage,[sys.executable,'-u','-m','scripts.benchmark_him_tracking','run','--checkpoint',plan['checkpoint'],
                    '--tests','512','--repeats','1','--batch-size','512','--seed',str(seed),'--device','cuda:0',
                    '--output-dir',str(directory)],timeout_seconds=450)
                run.run(stage+'_verify',[sys.executable,'-m','scripts.benchmark_him_tracking','verify',str(directory)],
                        gpu=False,timeout_seconds=120)
                validate_runtime_provenance(read(directory/'runtime.json'))
                assessment=assess_benchmark(run.contract,directory)
                ref_manifest=read(ref/'manifest.json'); trial_manifest=read(directory/'manifest.json')
                if (assessment['total_trials']!=9216 or assessment['evaluation_seed']!=seed
                        or ref_manifest['execution_sha256']!=trial_manifest['execution_sha256']
                        or ref_manifest['compiled_physics']!=trial_manifest['compiled_physics']
                        or ref_manifest['checkpoint']!=trial_manifest['checkpoint']):
                    raise ValueError('Uninstrumented repeat did not match the reference execution')
                for c in CONDITIONS:
                    rows=reference_rows(directory,c)
                    stats=paired_outcomes(rows,rows,reference_rows(ref,c))
                    for field in ('oracle','relative_linear_improvement','survival_delta'):
                        del stats[field]
                    comparison.append({**stats,'seed':seed,'condition':c})
                write_json(run.output/'repeatability_partial.json',comparison)
            for seed,ref in refs.items():
                stage=f'actuation_{seed}'; directory=run.output/stage
                run.run(stage,[sys.executable,'-u','-m','scripts.capture_him_actuation','--checkpoint',plan['checkpoint'],
                    '--reference',str(ref),'--output-dir',str(directory),'--ledger',str(args.ledger),'--stage',stage],timeout_seconds=240)
                manifest=read(directory/'manifest.json')
                if manifest['status']!='complete' or len(manifest['cases'])!=4:
                    raise ValueError('Incomplete detailed native actuator capture')
                captures[str(seed)]={'manifest':str(directory/'manifest.json'),'manifest_sha256':sha(directory/'manifest.json'),
                                     'cases':manifest['cases']}
            result={'schema':'him-tracking-replay-calibration-result-v1','optimizer_updates':0,'archive_not_replaced':True,
                    'checkpoint':plan['checkpoint'],'comparison':comparison,'repetition_passed_same_3_2_tolerance':repeatability(comparison),
                    'native_actuator_captures':captures}
            path=run.output/'result.json';write_json(path,result)
            run.state.update(status='needs_diagnosis',stage='repeatability_and_actuation_review',result=str(path),
                             result_sha256=sha(path),finished=now())
        except BaseException as error:
            run.state.update(status=('paused_user' if isinstance(error,UserHold) else 'stopped_budget'
                 if isinstance(error,BudgetExceeded) else 'failed'),error=repr(error),finished=now())
            raise
        finally:
            run.stop_child()
            run.publish()


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('plan','output-dir'):
        parser.add_argument('--'+name,type=lambda p:Path(p).resolve(),required=True)
    parser.add_argument('--plan-sha256',required=True)
    parser.add_argument('--preflight-only',action='store_true')
    args=parser.parse_args(argv)
    _, refs, files=validate_plan(args)
    if args.output_dir.exists():
        raise FileExistsError('Never overwrite calibration records')
    if args.preflight_only:
        print(json.dumps({'status':'passed','source_files':len(files),'gpu_used':False,'seeds':list(refs),'max_seconds':MAX_SECONDS}))
        return
    def interrupted(signum, frame):
        raise RuntimeError(f'Signal {signum}; no automatic calibration retry')
    for sig in (signal.SIGTERM,signal.SIGINT):
        signal.signal(sig,interrupted)
    supervise(args)


if __name__=='__main__':
    main()
