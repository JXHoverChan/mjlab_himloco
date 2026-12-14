"""Server-only 6.28: verified direct capacity -> train -> dual-layout & posture review (paper_stable_rest_laplace_v33).

Supports fresh 3001-update start and continuation from reviewed checkpoints up to
TRAJECTORY_LIMIT.  All declared capacity cases (if multiple) must finish; single-case
CAPACITY_CASES[0] runs directly with mandatory live startup capacity verification.
No automatic algorithm fallback or unreviewed continuation.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import sys

from scripts.run_blind_locomotion_campaign import Campaign, UserHold, campaign_source_paths
from scripts.run_lp_acrl_cycle import now, sha, validate_runtime_provenance, validate_selected_runtime, write_json
from src.experiment_control.ccd_workspace_admission import validate_gpu_admission
from src.experiment_control.him_accuracy_recipe import (
    VERSION, REWARD_PROFILE, CAPACITY_CASES, CAPACITY_UPDATES, FIRST_REVIEW,
    ROLLOUT_STEPS, TRAJECTORY_LIMIT, summarize_capacity, select_capacity, training_command,
)
from src.experiment_control.paper_tracking_goal import assess_benchmark
from src.experiment_control.server_runtime import GPU_LOCK, require_server_workspace, validate_gpu_ledger_binding

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (20261010, 20261110)
TRAIN_TIMEOUT = 10 * 3600


def read(path):
    return json.loads(Path(path).read_bytes())


def closure(root):
    return {str(p.relative_to(root)) for p in campaign_source_paths(capture_posture=True)} | {
        'scripts/run_him_accuracy_candidate.py', 'scripts/run_him_terrain_candidate.py',
        'scripts/prepare_him_terrain_transfer.py', 'scripts/probe_him_ccd_workspace.py',
        'scripts/prepare_mujoco_warp_ccd_workspace.py', 'src/terrain_ray_probe.py',
        'patches/mujoco_warp_3_11_ccd_workspace/manifest.json',
        'patches/mujoco_warp_3_11_ccd_workspace/persistent_workspace.patch',
        'tests/test_him_accuracy_recipe.py', 'tests/test_him_paper_rewards.py',
        'tests/test_reward_profiles.py', 'tests/test_lp_command_intent_reference.py',
    }


def training_identity(run, plan, target, *, init_mode=None):
    runtime=read(run/'params/runtime_rank0.json')
    validate_runtime_provenance(runtime)
    budget=read(run/'params/iteration_budget.json')
    mode = plan.get('training_initialization', 'fresh') if init_mode is None else init_mode
    start = 0 if mode == 'fresh' else int(plan['resume_completed_updates'])
    expected = dict(completed=start, additional=target-start, start_iteration=start,
                    final_iteration=target-1, total=target)
    has_resume = (run/'params/resume.json').is_file()
    if (runtime['distribution_versions'] != read(plan['parent_runtime'])['distribution_versions']
            or budget != expected
            or (mode == 'fresh' and has_resume)
            or (mode == 'resume' and not has_resume)):
        raise RuntimeError('Trajectory/runtime identity differs; never relabel a completed checkpoint')
    return budget


def capacity_from_files(output, stage, num_envs, mini_batches, *, first_updates_only=False):
    text=(output/(stage+'.log')).read_text(errors='replace')
    times=[float(x) for x in re.findall(r'Iteration time:\s*([\d.]+)s',text)]
    if first_updates_only:
        times=times[:CAPACITY_UPDATES]
    telemetry=[]
    for line in (output/(stage+'.gpu.csv')).read_text().splitlines():
        row=line.split(',')
        if len(row)==5 and all(x.strip().isdigit() for x in row[1:4]):
            telemetry.append(tuple(int(x) for x in row[1:4]))
    return summarize_capacity(num_envs, mini_batches, times, telemetry)


class AccuracyCampaign(Campaign):
    def guard(self):
        # A Goal-only hold disarms the listener, not an already-running server
        # job.  Admission below refuses new work under that hold; PAUSE/STOP
        # remain the explicit server-job controls inherited from Campaign.
        super().guard()
        target = int(self.plan.get('target_updates', FIRST_REVIEW))
        init_mode = self.plan.get('training_initialization', 'fresh')
        start = 0 if init_mode == 'fresh' else int(self.plan['resume_completed_updates'])
        if self.state['stage'] != f'train_{target}' or self.child is None or self.state['startup_verified']:
            return
        log=(self.output/f'train_{target}.log').read_text(errors='replace')
        times=[float(x) for x in re.findall(r'Iteration time:\s*([\d.]+)s',log)]
        if len(times)<CAPACITY_UPDATES:
            return
        row=capacity_from_files(self.output,f'train_{target}',
                                self.state['selected_num_envs'],self.state['selected_mini_batches'],
                                first_updates_only=True)
        run=Path(read(self.output/'train/run_directory.json')['run_dir'])
        budget=training_identity(run,self.plan,target)
        remaining = max(0, target - start - CAPACITY_UPDATES)
        if not math.isfinite(row['update_seconds_p90']) or remaining*row['update_seconds_p90']>TRAIN_TIMEOUT-1800:
            raise RuntimeError('Measured trajectory cannot meet its explicit job timeout')
        self.state.update(startup_verified=True, actual_training_capacity=row, run_dir=str(run),
                          iteration_budget=budget)
        write_json(self.output/'actual_training_capacity.json',row)


def validate(plan, path, output):
    require_server_workspace(ROOT)
    base=output.parent
    contract_path, ledger_path=base/'goal_contract.json',base/'gpu_ledger.json'
    contract,ledger=read(contract_path),read(ledger_path)
    validate_gpu_ledger_binding(ledger,contract,sha(contract_path))
    init_mode = plan.get('training_initialization')
    target = int(plan.get('target_updates', FIRST_REVIEW))
    if (plan['version'] != VERSION or plan['source_root'] != str(ROOT)
            or plan['contract_sha256'] != sha(contract_path)
            or plan['reward_profile'] != REWARD_PROFILE
            or init_mode not in ('fresh', 'resume')
            or not (0 < target <= TRAJECTORY_LIMIT)
            or (init_mode == 'fresh' and target != FIRST_REVIEW)
            or (init_mode == 'resume' and (
                not plan.get('resume_checkpoint')
                or not isinstance(plan.get('resume_completed_updates'), int)
                or isinstance(plan.get('resume_completed_updates'), bool)
                or not (0 < plan['resume_completed_updates'] < target)))
            or plan['first_review_updates'] != FIRST_REVIEW or plan['trajectory_limit'] != TRAJECTORY_LIMIT
            or contract['limits']['successful_updates_per_formal_run'] != TRAJECTORY_LIMIT
            or plan['capacity_cases'] != [list(p) for p in CAPACITY_CASES]
            or output.exists() or any(x['status']=='running' for x in ledger['jobs'])):
        raise ValueError('Plan, active resource reservation, or cumulative-update contract differs')
    validate_selected_runtime(ROOT/'mujoco_warp.runtime.local.json')
    required={plan[k] for k in ('previous_state','previous_result','parent_runtime','initial_state_proof',
        'ccd_admission_state','ccd_admission_result','cpu_receipt','source_manifest','previous_plan')}
    for opt_key in ('resume_checkpoint', 'baseline_5_15_result'):
        if plan.get(opt_key):
            required.add(plan[opt_key])
    if not required<=plan['immutable'].keys() or any(sha(p)!=h for p,h in plan['immutable'].items()):
        raise ValueError('Missing or changed frozen evidence')
    source=read(plan['source_manifest'])
    if set(source)!=closure(ROOT) or any(sha(ROOT/p)!=h for p,h in source.items()):
        raise ValueError('Exact source closure differs')
    receipt=read(plan['cpu_receipt'])
    if (receipt['status']!='passed' or receipt['cuda_initialized'] is not False
            or receipt['reward_profile']!=REWARD_PROFILE or receipt['capacity_cases']!=plan['capacity_cases']
            or receipt['source_manifest_sha256']!=sha(plan['source_manifest'])
            or receipt['template']!=plan['template']
            or receipt.get('blind_actor_verified') is not True
            or receipt.get('unchanged_mj_model_and_terminations') is not True):
        raise ValueError('Real-CLI/unchanged-physics CPU admission differs')
    if init_mode == 'fresh' and receipt.get('fresh_formal_initialization') is not True:
        raise ValueError('Fresh trajectory requires fresh_formal_initialization receipt')
    previous=read(plan['previous_state'])
    if (previous['status'],previous['stage'],previous['child_pid']) != (
            'needs_diagnosis','engineering_review',None) or not isinstance(previous['completed_updates'], int) or previous['completed_updates'] < 1 or Path(f'/proc/{previous["driver_pid"]}').exists():
        raise ValueError('A previous driver is alive or the completed predecessor review differs')
    if previous['result']!=plan['previous_result'] or previous['result_sha256']!=sha(plan['previous_result']):
        raise ValueError('Completed predecessor result identity differs')
    for folder in (base,Path(plan['previous_state']).parent,base/'event_driven_wait'):
        for marker in ('PAUSE','STOP','MANUAL_GOAL_HOLD'):
            if (folder/marker).exists():raise UserHold(f'Explicit hold: {folder/marker}')
    ccd_state=read(plan['ccd_admission_state'])
    patch=read(ROOT/'patches/mujoco_warp_3_11_ccd_workspace/manifest.json')
    validate_gpu_admission(read(plan['ccd_admission_result']),ccd_state,
        original_sha256=patch['parent_sha256'],prepared_sha256=patch['patched_sha256'])
    if (ccd_state['result']!=plan['ccd_admission_result'] or ccd_state['result_sha256']!=sha(plan['ccd_admission_result'])
            or Path(f'/proc/{ccd_state["driver_pid"]}').exists()):
        raise ValueError('CCD numerical differential admission is not complete')
    return contract_path,ledger_path,contract,ledger,source


def verify_run(c, run, target, mini_batches, stage, *, init_mode=None):
    training_identity(run,c.plan,target,init_mode=init_mode)
    checkpoint=run/f'model_{target-1}.pt'
    completion=read(run/'checkpoint_complete.json')
    if (completion['checkpoint']!=str(checkpoint) or completion['sha256']!=sha(checkpoint)
            or completion['completed_updates']!=target or completion['nan_guard_enabled'] is not True
            or completion['guard_class']!='TrainingNanGuard'):
        raise RuntimeError('Missing guarded successful checkpoint')
    command=[sys.executable,'-m','scripts.run_lp_acrl_cycle','validate-checkpoint',str(checkpoint),
        '--expected',str(target),'--mini-batches',str(mini_batches),
        '--initial-state-proof',c.plan['initial_state_proof'],'--curriculum-score','epte_sp']
    c.run(stage,command,gpu=False,timeout_seconds=180)
    return checkpoint,completion


def execute(c):
    init_mode = c.plan['training_initialization']
    target = int(c.plan.get('target_updates', FIRST_REVIEW))
    start = 0 if init_mode == 'fresh' else int(c.plan['resume_completed_updates'])
    rows=[]
    if len(CAPACITY_CASES) == 1 and c.plan.get('skip_separate_capacity_pre_run', True):
        n, m = CAPACITY_CASES[0]
        selected = {
            'num_envs': n, 'mini_batches': m,
            'mode': 'direct_verified_startup',
            'minibatch_samples': n * ROLLOUT_STEPS // m,
        }
        write_json(c.output/'capacity_selection.json', dict(cases=rows, selected=selected,
            rule=f'Direct fixed ({n}, {m}) with mandatory live {CAPACITY_UPDATES}-update actual_training_capacity verification',
            diagnostic_weights_promoted=False, formal_trajectory_starts_at=start))
    else:
        for n,m in CAPACITY_CASES:
            stage=f'capacity_env{n}_mb{m}'
            run_output=c.output/stage
            cmd=training_command(c.plan['template'],ROOT,run_output,num_envs=n,mini_batches=m,
                                 target=CAPACITY_UPDATES,tag=stage)
            c.run(stage,cmd,timeout_seconds=1800)
            run=Path(read(run_output/'run_directory.json')['run_dir'])
            verify_run(c,run,CAPACITY_UPDATES,m,stage+'_verify',init_mode='fresh')
            row=capacity_from_files(c.output,stage,n,m)
            row['diagnostic_run_dir']=str(run)
            rows.append(row)
            c.state['capacity_results']=rows
            write_json(c.output/(stage+'_result.json'),row)
            c.publish()
        selected=select_capacity(rows)
        n,m=selected['num_envs'],selected['mini_batches']
        write_json(c.output/'capacity_selection.json',dict(cases=rows,selected=selected,
            rule='Maximum measured complete-update environment steps per second among all admitted cases',
            diagnostic_weights_promoted=False,formal_trajectory_starts_at=start))
    c.state.update(selected_num_envs=n,selected_mini_batches=m,training_started=True,
                   diagnostic_weights_promoted=False,completed_updates=start)
    resume_ckpt = c.plan.get('resume_checkpoint') if init_mode == 'resume' else None
    cmd=training_command(c.plan['template'],ROOT,c.output/'train',num_envs=n,mini_batches=m,
                         target=target,tag='fresh' if init_mode=='fresh' else f'resume_{target}',
                         checkpoint=resume_ckpt)
    c.run(f'train_{target}',cmd,timeout_seconds=TRAIN_TIMEOUT)
    run=Path(read(c.output/'train/run_directory.json')['run_dir'])
    checkpoint,completion=verify_run(c,run,target,m,'verify_checkpoint',init_mode=init_mode)
    if not c.state['startup_verified']:raise RuntimeError('Formal full-update startup was not verified')
    c.reused_artifacts[str(checkpoint)]=completion['sha256']
    c.state.update(completed_updates=target,checkpoint=str(checkpoint),checkpoint_sha256=completion['sha256'])
    c.publish()
    current={}
    previous_batch=read(c.plan['previous_result'])['batch']
    previous={str(a['evaluation_seed']):a for a in (previous_batch['assessment'],previous_batch['second_evaluation_seed'])}
    baseline_5_15 = None
    if c.plan.get('baseline_5_15_result'):
        b_batch = read(c.plan['baseline_5_15_result'])['batch']
        baseline_5_15 = {str(a['evaluation_seed']): a for a in (b_batch['assessment'], b_batch['second_evaluation_seed'])}
    for seed in SEEDS:
        key=str(seed);stage=f'eval_{target}_seed{key}';directory=c.output/stage
        c.run(stage,[sys.executable,'-u','-m','scripts.benchmark_him_tracking','run',
            '--checkpoint',str(checkpoint),'--label',f'Go2 HIM {VERSION} {init_mode} {target}',
            '--tests','512','--repeats','1','--batch-size','512','--seed',key,'--device','cuda:0',
            '--output-dir',str(directory)],timeout_seconds=900)
        c.run(stage+'_verify',[sys.executable,'-m','scripts.benchmark_him_tracking','verify',str(directory)],
              gpu=False,timeout_seconds=180)
        validate_runtime_provenance(read(directory/'runtime.json'))
        c.run(stage+'_compare',[sys.executable,'-m','scripts.benchmark_him_tracking','compare',
            previous[key]['directory'],str(directory),'--output-dir',str(c.output/(stage+'_vs_prev'))],
            gpu=False,timeout_seconds=180)
        if baseline_5_15 is not None:
            c.run(stage+'_compare_5_15',[sys.executable,'-m','scripts.benchmark_him_tracking','compare',
                baseline_5_15[key]['directory'],str(directory),'--output-dir',str(c.output/(stage+'_vs_5_15'))],
                gpu=False,timeout_seconds=180)
        a=assess_benchmark(c.contract,directory)
        if a['checkpoint']['sha256']!=completion['sha256'] or a['evaluation_seed']!=seed or a['total_trials']!=18*512:
            raise RuntimeError('Assessment population/checkpoint differs')
        current[key]=a
        write_json(c.output/(stage+'_assessment.json'),a)
    c.posture_reference=dict(cpu_reference_directory=c.plan['posture_cpu_reference'],admitted_num_envs=[n])
    c.measure_posture(target,checkpoint)
    posture=c.state['posture_assessments'][str(target)]
    batch=dict(completed_updates=target,assessment=current[str(SEEDS[0])],
               second_evaluation_seed=current[str(SEEDS[1])],posture=posture)
    write_json(c.output/'result.json',dict(batch=batch,predecessor=previous,capacity=rows,selected=selected,
        fresh_training=(init_mode=='fresh'),diagnostic_weights_promoted=False,formal_goal_complete=False,
        decision='Review learning, gait, survival and residual tracking before any continuation'))
    c.state.update(stages=[batch],status='needs_diagnosis',stage='engineering_review',
        result=str(c.output/'result.json'),result_sha256=sha(c.output/'result.json'),finished=now())
    c.publish()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',required=True,type=Path)
    p.add_argument('--plan-sha256',required=True)
    p.add_argument('--preflight-only',action='store_true')
    args=p.parse_args()
    if sha(args.plan)!=args.plan_sha256:raise ValueError('Plan identity differs')
    plan=read(args.plan);output=Path(plan['output'])
    if args.preflight_only:
        if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('Preflight must be CPU-only')
        validate(plan,args.plan,output)
        print(f'Exact {VERSION} full-terrain CLI, initialization, source/dependency and numerical admissions verified.')
        return
    def interrupted(signum,frame):raise RuntimeError(f'Signal {signum}; preserve evidence; no automatic restart')
    for s in (signal.SIGINT,signal.SIGTERM):signal.signal(s,interrupted)
    with GPU_LOCK.open('a') as gpu,(output.parent/'gpu_ledger.lock').open('a') as ledger_lock:
        for lock in (gpu,ledger_lock):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        contract_path,ledger_path,contract,ledger,source=validate(plan,args.plan,output)
        init_mode = plan['training_initialization']
        c=AccuracyCampaign(argparse.Namespace(contract=contract_path,ledger=ledger_path,output_dir=output,
                                             max_wall_hours=14.,seed=42))
        c.plan=plan;c.contract,c.ledger,c.contract_sha,c.fingerprints=contract,ledger,sha(contract_path),source
        c.reused_artifacts={**plan['immutable'],str(args.plan):args.plan_sha256}
        c.state.update(version=VERSION,source_root=str(ROOT),workflow='decoupled_accuracy_full_terrain',
            reward_profile=REWARD_PROFILE,training_initialization=init_mode,preflight_complete=True,
            training_started=False,formal_goal_complete=False,trajectory_update_limit=TRAJECTORY_LIMIT)
        c.guard();output.mkdir();c.owns_output=c.owns_ledger=True
        write_json(output/'source_hashes.json',source)
        shutil.copyfile(args.plan,output/'plan.json')
        for n,m in CAPACITY_CASES:
            cfg_tag = f'{VERSION}-decoupled-env{n}-mb{m}'
            if cfg_tag not in c.ledger['candidate_configurations']:
                c.ledger['candidate_configurations'].append(cfg_tag)
        try:
            c.publish();execute(c)
        except BaseException as exc:
            c.stop_child()
            c.state.update(status='paused_user' if isinstance(exc,UserHold) else 'failed',
                stage='accuracy_candidate_stopped',finished=now(),error=repr(exc))
            c.publish();raise


if __name__=='__main__':main()
