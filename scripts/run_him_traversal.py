"""Budgeted, paired server evaluation. This script never starts an optimizer."""

from src.experiment_control.server_runtime import candidate_capacity_available
import argparse
from collections import Counter
from contextlib import ExitStack
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys

from scripts.run_lp_acrl_cycle import sha, write_json, now, validate_runtime_provenance, validate_selected_runtime
from src.benchmarks import him_traversal as p
from src.benchmarks.blind_loco.protocol import digest
from src.experiment_control.server_runtime import GPU_LOCK, SERVER_REPOSITORY, require_server_workspace, require_supervised_job

ROOT=Path(__file__).resolve().parents[1]
BASE=SERVER_REPOSITORY/'artifacts/experiment/blind_locomotion_v2/2026-11-10'
VERSION='3.5'
MAX_SECONDS=7200
STAGE_SECONDS=1130
NEW_FILES=('scripts/run_him_traversal.py','src/benchmarks/him_traversal.py','src/benchmarks/him_traversal_runtime.py')
FILES=NEW_FILES+('scripts/benchmark_blind_loco.py','src/nan_diagnostics.py','mujoco_warp.runtime.local.json')


def read(path):
    return json.loads(Path(path).read_text())


def validate_plan(args):
    require_server_workspace(ROOT)
    plan=read(args.plan)
    if (ROOT.name!=VERSION or sha(args.plan)!=args.plan_sha256 or plan['version']!=VERSION
            or plan['protocol_sha256']!=digest(p.protocol_contract()) or plan['max_seconds']!=MAX_SECONDS
            or plan['training_started'] is not False or plan['major_candidates_added']!=0):
        raise ValueError('Unexpected frozen traversal plan or version')
    contract,addendum=(BASE/'goal_contract.json',BASE/'status_checks/2026-11-13_193615+0800_goal_motion_terrain_start/goal_addendum_v3.json')
    if sha(contract)!=plan['contract_sha256'] or sha(addendum)!=plan['addendum_sha256']:
        raise ValueError('Performance contracts changed')
    ter=read(addendum)['terrain_adaptability']; criteria=ter['existing_protocol']; thresholds=ter['existing_acceptance']
    if (criteria['command_forward_m_s']!=list(p.SPEEDS) or criteria['required_projected_distance_m']!=p.ROUTE_LENGTH
        or criteria['deadline_s']!=p.DEADLINE_SECONDS or criteria['maximum_lateral_deviation_m']!=p.HALF_WIDTH
        or criteria['minimum_nonflat_obstacle_crossings']!=p.MIN_ROUTE_STRUCTURES
        or thresholds['formal_trials_per_case_per_training_seed']!=p.TRIALS_PER_CASE
        or thresholds['per_case_success_rate_minimum']!=p.protocol_contract()['per_case_minimum']):
        raise ValueError('8 m traversal plan is inconsistent with the motion/terrain contract')
    parent=BASE/'campaign_3_3_tracking_calibration'
    parent_state=read(parent/'state.json')
    if (parent_state['status']!='needs_diagnosis' or parent_state['stage']!='repeatability_and_actuation_review'
            or sha(parent/'state.json')!=plan['parent_state_sha256']
            or sha(parent/'result.json')!=parent_state['result_sha256']):
        raise ValueError('Source diagnostic is not a reviewed terminal run')
    for name,value in plan['immutable_inputs'].items():
        if not Path(name).is_absolute() or sha(name)!=value:
            raise ValueError('Invalid immutable input: '+name)
    if len(plan['policies'])!=len(p.POLICIES) or set(plan['policies'])!=set(p.POLICIES):
        raise ValueError('Both real baselines and the selected unchanged controller are required')
    for label,policy in plan['policies'].items():
        checkpoint=Path(policy['checkpoint'])
        if (checkpoint.resolve()!=checkpoint or (ROOT.parent.parent not in checkpoint.parents)
            or sha(checkpoint)!=policy['sha256'] or sha(checkpoint.parent/'params/agent.yaml')!=policy['agent_config_sha256']):
            raise ValueError('Checkpoint or architecture fingerprint differs: '+label)
    if (plan['policies']['LP_HIM_3_1_adaptive']['checkpoint']!=parent_state['checkpoint']
            or plan['policies']['historical_HIM_3_1']['checkpoint']!=read(BASE/'baseline_audit_HIM31/benchmark_HIM31/manifest.json')['checkpoint']['path']):
        raise ValueError('Do not switch to another checkpoint after the 8 m protocol is declared')
    files=read(parent/'source_hashes.json')
    if sha(parent/'source_hashes.json')!=plan['parent_source_manifest_sha256'] or set(plan['new_source_sha256'])!=set(NEW_FILES):
        raise ValueError('Incomplete base or traversal release fingerprint')
    if set(files)&set(plan['new_source_sha256']):
        raise ValueError('Do not replace frozen parent files')
    files.update(plan['new_source_sha256'])
    assets=(ROOT/'src/assets/robots/unitree_go2').rglob('*.obj')
    for asset in assets:
        name=str(asset.relative_to(ROOT))
        if plan['mesh_sha256'].get(name)!=sha(asset):
            raise ValueError('Mesh identity differs: '+name)
    files.update(plan['mesh_sha256'])
    for name,value in files.items():
        if sha(ROOT/name)!=value:
            raise ValueError('Frozen source identity differs: '+name)
    validate_selected_runtime(ROOT/'mujoco_warp.runtime.local.json')
    return plan,contract,addendum,files


def run_worker(args):
    if args.seed not in p.SEEDS or args.policy not in p.POLICIES:
        raise ValueError('No unregistered re-sampling or checkpoint substitution')
    output=args.output_dir.resolve()
    stage=f'traversal_{args.policy}_{args.seed}'
    scope=require_supervised_job(BASE/'gpu_ledger.json',stage,root=ROOT,required_files=FILES)
    if output!=Path(scope['campaign'])/stage:
        raise ValueError('Worker cannot publish from a different campaign')
    plan,_,_,files=validate_plan(args)
    policy=plan['policies'][args.policy]; checkpoint=Path(policy['checkpoint'])
    from src.mujoco_warp_runtime import configure_runtime, verify_runtime
    configure_runtime()
    runtime=verify_runtime(); validate_runtime_provenance(runtime)
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.utils.torch import configure_torch_backends
    from src.benchmarks.blind_loco.policy import load_policy,state_sha
    from src.benchmarks.blind_loco.runner import compiled_physics_sha,software_snapshot
    from src.benchmarks.him_traversal_runtime import make_cfg,evaluate_route
    from src.nan_diagnostics import install_nan_diagnostics

    output.mkdir(exist_ok=False)
    manifest={**scope,'status':'running','policy':args.policy,'seed':args.seed,'checkpoint':policy,
              'protocol_sha256':plan['protocol_sha256'],'runtime':runtime,'training_started':False,
              'trials':0,'results_sha256':{}}
    write_json(output/'manifest.json',manifest)
    env=None
    try:
        configure_torch_backends()
        software,_=software_snapshot('cuda:0')
        for name,h in (software['source_sha256']|software['robot_asset_sha256']).items():
            if files.get(name)!=h:
                raise ValueError('Frozen inference implementation differs: '+name)
        baseline_path=BASE/'campaign_3_3_tracking_calibration/repeat_frozen_20261010/manifest.json'
        baseline=read(baseline_path)['software']
        if not all(software[k]==baseline[k] for k in ('python','packages','gpu','torch_cuda')):
            raise ValueError('Traversal evaluator changed installed backend or hardware')
        actor,history,info=load_policy(checkpoint,'cuda:0'); actor_sha=state_sha(actor)
        write_json(output/'runtime.json',runtime)
        write_json(output/'agent_identity.json',info)
        shutil.copyfile(info['agent_config'],output/'agent_config.yaml')
        manifest.update(software=software,actor_state_sha256=actor_sha,diagnostics='detailed_nan_guard')
        for col,route in enumerate(p.routes()):
            if env is None:
                cfg=make_cfg(p.routes(),args.seed,history)
                cfg.sim.nan_guard.enabled=True
                cfg.sim.nan_guard.output_dir=str(output/'nan_guard')
                env=ManagerBasedRlEnv(cfg,device='cuda:0')
                if env.step_dt!=p.STEP_DT or install_nan_diagnostics(env,task_id='HIM traversal',log_dir=output) is None:
                    raise RuntimeError('Original numerical diagnostics and control timestep are required')
                manifest['compiled_physics_sha256']=compiled_physics_sha(env.sim.mj_model)
            dest=output/route.name;dest.mkdir()
            rows=evaluate_route(env,actor,route,col,args.seed,info['clip_actions'],dest,manifest['compiled_physics_sha256'])
            write_json(dest/'trials.json',rows)
            manifest['results_sha256'][route.name]={f:sha(dest/f) for f in ('trace.npz','trials.json')}
            manifest['trials']+=len(rows)
            write_json(output/'manifest.json',manifest)
            print(f'[TRAVERSAL] {args.policy} seed={args.seed} route={route.name} '
                  f'passed={sum(r["success"] for r in rows)}/{len(rows)} recorded={manifest["trials"]}',flush=True)
        if manifest['trials']!=len(p.routes())*len(p.SPEEDS)*p.TRIALS_PER_CASE:
            raise RuntimeError('Incomplete traversal population')
        if state_sha(actor)!=actor_sha or sha(checkpoint)!=policy['sha256']:
            raise RuntimeError('Policy weights changed during evaluation')
        manifest['status']='complete';manifest['policy_unchanged']=True
    except BaseException as e:
        manifest.update(status='failed',error=repr(e))
        raise
    finally:
        if env is not None:env.close()
        write_json(output/'manifest.json',manifest)


def interval(n,k):
    z=1.959963984540054
    f=k/n
    mid=(f+z*z/(2*n))/(1+z*z/n)
    half=z*math.sqrt(f*(1-f)/n+z*z/(4*n*n))/(1+z*z/n)
    return [max(0.,mid-half),min(1.,mid+half)]


def review(output):
    import numpy as np
    evidence={}; paired=[]
    for seed in p.SEEDS:
        physics=set(); population={}
        for policy in p.POLICIES:
            folder=output/f'traversal_{policy}_{seed}'; manifest=read(folder/'manifest.json'); per={}
            if manifest['status']!='complete' or not manifest['policy_unchanged'] or not manifest['diagnostics']:
                raise ValueError('Do not rank partial or unverified workers')
            evidence[folder.name]=sha(folder/'manifest.json')
            physics.add(manifest['compiled_physics_sha256'])
            if set(manifest['results_sha256'])!={r.name for r in p.routes()}:
                raise ValueError('Missing fixed geometry results')
            for route in p.routes():
                hashes=manifest['results_sha256'][route.name]
                dest=folder/route.name
                for filename in ('trace.npz','trials.json'):
                    if sha(dest/filename)!=hashes[filename]:raise ValueError(f'Trace identity differs: {dest}')
                rows=read(dest/'trials.json')
                count=p.TRIALS_PER_CASE*len(p.SPEEDS)
                if len(rows)!=count:raise ValueError('Missing planned traversal trial')
                with np.load(dest/'trace.npz',allow_pickle=False) as a:
                    trace,steps,initial=a['trace'],a['steps'],a['onset_x']
                for i,r in enumerate(rows):
                    case,test=p.case_id(route,p.SPEEDS[i//p.TRIALS_PER_CASE]),i%p.TRIALS_PER_CASE
                    expected=p.trial_key(route,seed,case,test,r['initial_sha256'],r['schedule_sha256'],manifest['compiled_physics_sha256'])
                    if (r['case'],r['test'],r['evaluation_seed'],r['trial_key'])!=(case,test,seed,expected):
                        raise ValueError('Duplicated, mislabeled or unaudited logical trial')
                    recalculated=p.score_trace(route,trace[:,i],int(steps[i]),float(initial[i]))
                    if any(r[k]!=v for k,v in recalculated.items()):raise ValueError('Trajectory rescoring differs')
                    per.setdefault(case,[]).append(r)
            population[policy]=per
        if len(physics)!=1:
            raise ValueError('Compared policies did not use the same realized physics')
        for case in p.protocol_contract()['cases']:
            samples={k:data[case] for k,data in population.items()}; key_sets={tuple(r['trial_key'] for r in rows) for rows in samples.values()}
            if len(key_sets)!=1:raise ValueError('Compared trials differ in initial state, commands or geometry')
            target=samples[p.POLICIES[-1]]
            rates={}; n=len(target)
            for k,rows in samples.items():
                successes=sum(r['success'] for r in rows)
                rates[k]={'success_rate':successes/n,'wilson_95_descriptive':interval(n,successes),
                          'successes':successes,'n':n,'failures':dict(Counter(','.join(r['failures']) for r in rows if not r['success']))}
            gain={}
            for k in p.POLICIES[:-1]:
                win=sum(a['success'] and not b['success'] for a,b in zip(target,samples[k]))
                loss=sum(b['success'] and not a['success'] for a,b in zip(target,samples[k]))
                gain[k]={'paired_wins':win,'paired_losses':loss,'pass_rate_delta':(win-loss)/n}
            paired.append({'case':case,'seed':seed,'policies':rates,'pinned_candidate_delta':gain})
    return {'schema':p.PROTOCOL,'paired':True,'formal_goal_complete':False,'optimizer_updates':0,
            'comparison_scope':'Three frozen controllers under matched geometry. Two evaluation layouts do not replicate training.',
            'tables':paired,'manifest_sha256':evidence}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=lambda k:Path(k).resolve(),required=True)
    parser.add_argument('--plan-sha256',required=True)
    parser.add_argument('--output-dir',type=lambda k:Path(k).resolve(),required=True)
    parser.add_argument('--preflight-only',action='store_true')
    parser.add_argument('--worker',action='store_true')
    parser.add_argument('--seed',type=int,choices=p.SEEDS,default=42)
    parser.add_argument('--policy',choices=p.POLICIES)
    args=parser.parse_args(argv)
    if args.worker:return run_worker(args)
    if args.output_dir.exists() or args.output_dir.parent!=BASE:
        raise FileExistsError('Never overwrite an existing assessment or publish outside the active goal')
    plan,args.contract,addendum,files=validate_plan(args)
    args.ledger=BASE/'gpu_ledger.json'
    args.max_wall_hours=MAX_SECONDS/3600
    if args.preflight_only:
        from src.benchmarks.him_traversal_runtime import verify_geometry,verify_scene_initialization
        from src.benchmarks.blind_loco.policy import load_policy
        history={}
        for k,v in plan['policies'].items():
            _,h,info=load_policy(Path(v['checkpoint']),'cpu')
            if info['sha256']!=v['sha256'] or info['agent_config_sha256']!=v['agent_config_sha256']:
                raise ValueError('CPU-loaded architecture has different provenance')
            history[k]=h
        evidence=verify_geometry()
        print(json.dumps({'status':'passed','gpu_used':False,'source_files':len(files),'geometry':evidence,
                          'history_lengths':history,'scene_initialization':verify_scene_initialization(),
                          'protocol_sha256':plan['protocol_sha256']},indent=2))
        return
    if os.environ.get('CUDA_VISIBLE_DEVICES','0') not in ('0',''):
        raise ValueError('This workflow is authorized only on physical server GPU 0')
    from scripts.run_blind_locomotion_campaign import Campaign,BudgetExceeded,UserHold
    def interrupted(signum,frame):
        raise RuntimeError(f'Signal {signum}; no automatic retry')
    for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,interrupted)
    with ExitStack() as stack:
        for lockpath in (GPU_LOCK,args.ledger.with_suffix('.lock')):
            fd=stack.enter_context(lockpath.open('a'))
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan,args.contract,addendum,files=validate_plan(args)
        run=Campaign(args);run.contract=read(args.contract);run.contract_sha=sha(args.contract)
        run.ledger=read(args.ledger);run.fingerprints=files
        run.reused_artifacts={**plan['immutable_inputs'],str(args.plan):args.plan_sha256,str(addendum):plan['addendum_sha256']}
        for policy in plan['policies'].values():
            path=Path(policy['checkpoint'])
            run.reused_artifacts.update({str(path):policy['sha256'],str(path.parent/'params/agent.yaml'):policy['agent_config_sha256']})
        if (run.ledger['contract_sha256']!=run.contract_sha or
                run.ledger['limit_gpu_seconds']!=run.contract['limits']['server_gpu_hours']*3600 or
                any(j['status']=='running' for j in run.ledger['jobs']) or
                not candidate_capacity_available(len(run.ledger['candidate_configurations']), run.contract['limits']['major_candidate_training_configurations'])):
            raise RuntimeError('Server budget is inconsistent, stopped, or has an unresolved job')
        if run.ledger['limit_gpu_seconds']-run.ledger['consumed_gpu_seconds']<MAX_SECONDS:
            raise BudgetExceeded('Cannot admit the entire paired assessment within the remaining budget')
        pids=subprocess.check_output(['nvidia-smi','--id=0','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
        if pids:raise RuntimeError('GPU has another compute process; refusing to overlap or replace it')
        run.guard(); run.output.mkdir(exist_ok=False)
        run.owns_output=run.owns_ledger=True
        write_json(run.output/'source_hashes.json',files)
        write_json(run.output/'plan.json',plan)
        write_json(run.output/'protocol.json',p.protocol_contract())
        run.state.update(version=VERSION,workflow='matched_hard_terrain_traversal',training_started=False,
                         assessment_only=True,completed_updates=18001,preflight_complete=True)
        run.publish()
        try:
            from src.benchmarks.him_traversal_runtime import verify_geometry,verify_scene_initialization
            write_json(run.output/'geometry.json',verify_geometry())
            write_json(run.output/'scene_initialization.json',verify_scene_initialization())
            for seed in p.SEEDS:
                for tag in p.POLICIES:
                    stage=f'traversal_{tag}_{seed}'
                    run.run(stage,[sys.executable,'-u','-m','scripts.run_him_traversal','--worker','--plan',str(args.plan),
                                  '--plan-sha256',args.plan_sha256,'--output-dir',str(run.output/stage),
                                  '--policy',tag,'--seed',str(seed)],timeout_seconds=STAGE_SECONDS)
            result=run.output/'result.json';write_json(result,review(run.output))
            run.state.update(status='needs_diagnosis',stage='paired_traversal_review',result=str(result),result_sha256=sha(result),finished=now())
        except BaseException as e:
            run.state.update(status='paused_user' if isinstance(e,UserHold) and 'PAUSE' in str(e) else
                             'stopped_user' if isinstance(e,UserHold) else 'stopped_budget' if isinstance(e,BudgetExceeded)
                             else 'failed',error=repr(e),finished=now())
            raise
        finally:
            run.stop_child();run.publish()


if __name__=='__main__':main()
