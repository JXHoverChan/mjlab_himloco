"""Budgeted one-factor counterfactual for rightward drift on the frozen 20° incline."""

from src.experiment_control.server_runtime import candidate_capacity_available
import argparse
from collections import Counter
from contextlib import ExitStack
import fcntl
import json
from pathlib import Path
import os
import signal
import subprocess
import sys

import numpy as np

from scripts.run_blind_locomotion_campaign import BudgetExceeded, Campaign, UserHold
from scripts.run_lp_acrl_cycle import now, sha, validate_runtime_provenance, validate_selected_runtime, write_json
from src.benchmarks import him_traversal as p
from src.benchmarks.blind_loco.protocol import digest
from src.experiment_control.server_runtime import GPU_LOCK, SERVER_REPOSITORY, require_server_workspace, require_supervised_job

ROOT = Path(__file__).resolve().parents[1]
BASE = SERVER_REPOSITORY/'artifacts/experiment/blind_locomotion_v2/2026-11-10'
PARENT = BASE/'campaign_3_5_hard_terrain'
FAILED_ATTEMPT = BASE/'campaign_3_6_slope_direction'
VERSION = '3.7'
ROUTE = 'rough_20deg_up'
POLICY = p.POLICIES[-1]
ARMS = ('native','reflected')
MAX_SECONDS = 600
STAGE_SECONDS = 120
WINDOW_SECONDS = 4.
MIN_STRONG_DIRECTIONAL_FRACTION = .85
CONTRACT = BASE/'goal_contract.json'
ADDENDUM = BASE/'status_checks/2026-11-13_193615+0800_goal_motion_terrain_start/goal_addendum_v3.json'
FILES = ('scripts/run_him_traversal_direction.py','src/benchmarks/him_traversal_direction.py',
         'src/benchmarks/him_traversal_runtime.py','tests/test_him_traversal_direction.py')
REPLACED = FILES[2:3]


def read(path):
    return json.loads(Path(path).read_text())


def validate(args):
    require_server_workspace(ROOT)
    plan = read(args.plan)
    if (ROOT.name!=VERSION or sha(args.plan)!=args.plan_sha256 or plan['version']!=VERSION
        or plan['route']!=ROUTE or plan['policy']!=POLICY or plan['arms']!=list(ARMS) or plan['seeds']!=list(p.SEEDS)
        or plan['training_started'] is not False or plan['major_candidates_added']!=0 or plan['max_seconds']!=MAX_SECONDS
        or plan['stage_seconds']!=STAGE_SECONDS or plan['common_window_seconds']!=WINDOW_SECONDS
        or plan['minimum_directional_fraction']!=MIN_STRONG_DIRECTIONAL_FRACTION):
        raise ValueError('Unexpected preregistered direction-test plan')
    original_plan = read(PARENT/'plan.json'); initial = read(PARENT/'state.json'); audit = read(plan['cpu_audit_path'])
    if (initial['status']!='needs_diagnosis' or initial['stage']!='paired_traversal_review'
        or initial['result_sha256']!=sha(PARENT/'result.json') or audit['result_sha256']!=initial['result_sha256']
        or audit['num_evaluation_trials']!=64512 or audit['state_sha256']!=sha(PARENT/'state.json')
        or plan['checkpoint']!=original_plan['policies'][POLICY] or p.protocol_contract()!=read(PARENT/'protocol.json')
        or plan['protocol_sha256']!=audit['protocol_sha256'] or plan['protocol_sha256']!=digest(p.protocol_contract())
        or plan['compiled_physics_sha256_by_seed']!=audit['compiled_physics_sha256_by_seed']):
        raise ValueError('Parent traversal evidence or independent CPU audit not bound to the plan')
    failed=read(FAILED_ATTEMPT/'state.json')
    if (failed['status']!='failed' or failed['stage']!='direction_reflected_20261010'
        or failed['exit_codes']!={'direction_native_20261010':0,'direction_reflected_20261010':1}
        or "'function' object has no attribute 'history_length'" not in (FAILED_ATTEMPT/'direction_reflected_20261010.log').read_text()):
        raise ValueError('This version is a single repair of the exact preserved adapter-contract failure')
    checkpoint=Path(plan['checkpoint']['checkpoint']); agent=checkpoint.parent/'params/agent.yaml'
    required = {CONTRACT, ADDENDUM, PARENT/'state.json', PARENT/'result.json', PARENT/'source_hashes.json',
                PARENT/'plan.json', PARENT/'protocol.json', PARENT/'geometry.json', PARENT/'scene_initialization.json',
                Path(plan['cpu_audit_path']), checkpoint, agent, FAILED_ATTEMPT/'state.json',
                FAILED_ATTEMPT/'direction_reflected_20261010.log'}
    for seed in p.SEEDS:
        parent=PARENT/f'traversal_{POLICY}_{seed}'
        required |= {parent/'manifest.json', parent/ROUTE/'trials.json'}
    if set(map(Path,plan['immutable_inputs']))!=required:
        raise ValueError('Missing immutable inputs for direction experiment')
    for path, digest_ in plan['immutable_inputs'].items():
        if sha(path)!=digest_:
            raise ValueError('Immutable direction input differs: '+path)
    if (sha(checkpoint)!=plan['checkpoint']['sha256'] or sha(agent)!=plan['checkpoint']['agent_config_sha256']
        or sha(CONTRACT)!=original_plan['contract_sha256'] or sha(ADDENDUM)!=original_plan['addendum_sha256']):
        raise ValueError('Frozen checkpoint or performance agreement changed')
    edits = plan['changed_source_sha256']; inherited = read(PARENT/'source_hashes.json')
    if set(edits)!=set(FILES) or set(edits)&set(inherited)!=set(REPLACED):
        raise ValueError('Only the original traversal sampler may gain a telemetry hook')
    parent_root=Path(initial['source_root'])
    for name, expected in inherited.items():
        if sha(parent_root/name)!=expected:
            raise ValueError('Original release was edited: '+name)
    files = inherited | edits
    for name, expected in files.items():
        if sha(ROOT/name)!=expected:
            raise ValueError('Direction release fingerprint mismatch: '+name)
    validate_selected_runtime(ROOT/'mujoco_warp.runtime.local.json')
    return plan, files


def preflight(plan, files):
    from src.mujoco_warp_runtime import configure_runtime, verify_runtime
    configure_runtime(); validate_runtime_provenance(verify_runtime())
    import torch
    from tensordict import TensorDict
    from src.benchmarks.blind_loco.policy import load_policy
    from src.benchmarks.blind_loco.environment import validate_observation
    from src.benchmarks.him_traversal_runtime import verify_geometry, verify_scene_initialization
    from src.benchmarks.him_traversal_direction import joint_reflection,LateralReflection,reflected_policy
    from src.assets.robots.unitree_go2.go2_constants import get_spec
    policy,history,info=load_policy(Path(plan['checkpoint']['checkpoint']),'cpu')
    if info['sha256']!=plan['checkpoint']['sha256'] or info['agent_config_sha256']!=plan['checkpoint']['agent_config_sha256']:
        raise RuntimeError('Actor construction differs from the verified checkpoint')
    geometry=verify_geometry(); scene=verify_scene_initialization()
    # Compare the actual geometry and reset-grid proof to the previously completed release.
    if geometry!=read(PARENT/'geometry.json') or {str(seed):v for seed,v in scene.items()}!=read(PARENT/'scene_initialization.json'):
        raise ValueError('Unchanged route geometry or collision preflight no longer reproduces')
    import mujoco
    mj=get_spec().compile()
    # The free root is named floating_base_joint; it is not an actuated joint.
    names=tuple(mj.joint(j).name for j in np.flatnonzero(mj.jnt_type==mujoco.mjtJoint.mjJNT_HINGE))
    signs, mapping = joint_reflection(names,names)
    for name, sign, paired in zip(names,signs,mapping):
        other=mj.joint(names[paired]); joint=mj.joint(name)
        if (not np.array_equal(joint.axis*np.array([-1,1,-1]),sign*other.axis)
            or not np.array_equal(joint.range,np.sort(sign*other.range))):
            raise ValueError('Sagittal reflection does not match compiled paired joint axes or ranges')
    if not np.array_equal(mj.site('imu').quat,[1,0,0,0]):
        raise ValueError('Unverified body/IMU frame for gyro reflection')
    adapter=reflected_policy(policy,LateralReflection(names,names,'cpu'))
    sample=TensorDict({'actor':torch.linspace(-.2,.2,steps=2*history*47).reshape(2,history,47)},batch_size=[2])
    with torch.inference_mode():
        for inference in (policy,adapter):
            validate_observation(sample,inference.history_length)
            output=inference(sample)
            if output.shape!=(2,12) or not torch.isfinite(output).all():
                raise RuntimeError('Actor traversal call-site contract failed during CPU preflight')
    return {'status':'passed','gpu_used':False,'adapter_call_site_with_real_checkpoint':'passed','source_files':len(files),'history_length':history,
            'joint_axes':'verified_from_compiled_robot_xml','verified_scene':scene,'protocol_sha256':plan['protocol_sha256']}


def worker(args):
    route = next(r for r in p.routes() if r.name==ROUTE)
    stage=f'direction_{args.arm}_{args.seed}'
    scope=require_supervised_job(BASE/'gpu_ledger.json',stage,root=ROOT,
                                 required_files=(*FILES,'src/nan_diagnostics.py','mujoco_warp.runtime.local.json'))
    if args.output_dir!=Path(scope['campaign'])/stage or os.environ.get('CUDA_VISIBLE_DEVICES')!='0':
        raise ValueError('Worker needs its supervisor output and server GPU 0')
    plan,files=validate(args)
    from src.mujoco_warp_runtime import configure_runtime, verify_runtime
    configure_runtime(); runtime=verify_runtime(); validate_runtime_provenance(runtime)
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.utils.torch import configure_torch_backends
    import torch
    from src.nan_diagnostics import install_nan_diagnostics
    from src.benchmarks.blind_loco.policy import load_policy,state_sha
    from src.benchmarks.blind_loco.runner import compiled_physics_sha,software_snapshot
    from src.benchmarks.him_traversal_runtime import make_cfg,evaluate_route
    from src.benchmarks.him_traversal_direction import ACTOR_TERMS, LateralReflection, reflected_policy

    dest=args.output_dir; dest.mkdir(exist_ok=False)
    checkpoint=Path(plan['checkpoint']['checkpoint'])
    manifest={**scope,'version':VERSION,'status':'running','protocol_sha256':plan['protocol_sha256'],
              'seed':args.seed,'arm':args.arm,'route':ROUTE,'checkpoint':plan['checkpoint'],'runtime':runtime,
              'training_started':False}
    write_json(dest/'manifest.json',manifest)
    env=None
    try:
        configure_torch_backends()
        original=read(PARENT/f'traversal_{POLICY}_{args.seed}'/'manifest.json')
        software,_=software_snapshot('cuda:0')
        if software!=original['software'] or any(files.get(name)!=h for name,h in (software['source_sha256']|software['robot_asset_sha256']).items()):
            raise ValueError('Worker is not executing the same installed backend/robot/actor as the parent')
        actor,history,info=load_policy(checkpoint,'cuda:0'); actor_sha=state_sha(actor)
        if (actor_sha!=original['actor_state_sha256'] or info['sha256']!=plan['checkpoint']['sha256']
            or info['agent_config_sha256']!=plan['checkpoint']['agent_config_sha256']):
            raise ValueError('Loaded direction-probe policy does not match the original controller')
        cfg=make_cfg(p.routes(),args.seed,history)
        cfg.sim.nan_guard.enabled=True
        cfg.sim.nan_guard.output_dir=str(dest/'nan_guard')
        env=ManagerBasedRlEnv(cfg,device='cuda:0')
        if env.step_dt!=p.STEP_DT or install_nan_diagnostics(env,task_id='HIM direction diagnostic',log_dir=dest) is None:
            raise RuntimeError('Original numerical diagnostics and control period are required')
        physics=compiled_physics_sha(env.sim.mj_model)
        if physics!=plan['compiled_physics_sha256_by_seed'][str(args.seed)]:
            raise ValueError('Realized physical model changed relative to 3.5')
        dimensions = env.observation_manager.group_obs_term_dim['actor']
        if (tuple(env.observation_manager.active_terms['actor'])!=ACTOR_TERMS
            or list(map(tuple,dimensions))!=[(history,d) for d in (3,3,3,2,12,12,12)]):
            raise ValueError('Blind observations cannot be reflected under this term layout')
        robot=env.scene['robot']; action=env.action_manager.get_term('joint_pos')
        mapping=LateralReflection(robot.joint_names,action.target_names,env.device)
        if (not action.cfg.use_default_offset or action.cfg.clip is not None or action.cfg.scale!=.25
            or not torch.equal(mapping.action(robot.data.default_joint_pos),robot.data.default_joint_pos)
            or torch.count_nonzero(robot.data.encoder_bias).item()!=0):
            raise ValueError('Physical action transform does not commute with reflection')
        inference=actor if args.arm=='native' else reflected_policy(actor,mapping)
        records=evaluate_route(env,inference,route,p.routes().index(route),args.seed,info['clip_actions'],dest,physics,
                               capture_root_quaternion=True)
        old_route=PARENT/f'traversal_{POLICY}_{args.seed}'/ROUTE
        if sha(old_route/'trials.json')!=original['results_sha256'][ROUTE]['trials.json']:
            raise ValueError('Original trial identity mismatch')
        old=read(old_route/'trials.json')
        if len(records)!=len(old) or any(r['trial_key']!=s['trial_key'] for r,s in zip(records,old)):
            raise ValueError('Initial state, command or physics differs from the original paired trial')
        if state_sha(actor)!=actor_sha or sha(checkpoint)!=plan['checkpoint']['sha256']:
            raise ValueError('A diagnostic may not modify the parameters')
        write_json(dest/'trials.json',records)
        manifest.update(status='complete',trials=len(records),diagnostics='detailed_nan_guard',policy_unchanged=True,
                        compiled_physics_sha256=physics, actor_state_sha256=actor_sha, software=software,
                        outputs_sha256={f:sha(dest/f) for f in ('trials.json','trace.npz','root_attitude.npz')})
        print(f'[DIRECTION] {args.arm} seed={args.seed} recorded={len(records)}',flush=True)
    except BaseException as e:
        manifest.update(status='failed',error=repr(e))
        raise
    finally:
        if env is not None:env.close()
        write_json(dest/'manifest.json',manifest)


def review(output, plan):
    from src.benchmarks.him_traversal_direction import heading_displacement
    route = next(r for r in p.routes() if r.name==ROUTE)
    n = p.TRIALS_PER_CASE*len(p.SPEEDS)
    table=[]; evidence={}
    flips=[]; reproduced=[]
    for seed in p.SEEDS:
        by_arm={}
        original_path=PARENT/f'traversal_{POLICY}_{seed}'/ROUTE/'trials.json'
        if sha(original_path)!=plan['immutable_inputs'][str(original_path)]:
            raise ValueError('Original trial set changed during diagnosis')
        keys=[r['trial_key'] for r in read(original_path)]
        for arm in ARMS:
            path=output/f'direction_{arm}_{seed}'; m=read(path/'manifest.json')
            validate_runtime_provenance(m['runtime'])
            if (m['status']!='complete' or m['trials']!=n or m['compiled_physics_sha256']!=plan['compiled_physics_sha256_by_seed'][str(seed)]
                or m['seed']!=seed or m['arm']!=arm or m['training_started'] or m['diagnostics']!='detailed_nan_guard'
                or not m['policy_unchanged'] or m['checkpoint']!=plan['checkpoint']):
                raise ValueError('Unverified direction worker')
            evidence[path.name]=sha(path/'manifest.json')
            for name,expected in m['outputs_sha256'].items():
                if sha(path/name)!=expected:raise ValueError('Unverified diagnostic record')
            records=read(path/'trials.json')
            if [r['trial_key'] for r in records]!=keys:raise ValueError('Unpaired direction test')
            with np.load(path/'trace.npz',allow_pickle=False) as a:
                trace,length,onset=a['trace'],a['steps'],a['onset_x']
            with np.load(path/'root_attitude.npz',allow_pickle=False) as a:
                q=a['quaternion_wxyz']
            if trace.shape[1:]!=(n,len(p.TRACE_FIELDS)) or q.shape!=(*trace.shape[:2],4) or length.shape!=(n,):
                raise ValueError('Mismatched trajectory and attitude shapes')
            for i,(r,k) in enumerate(zip(records,length)):
                expected=p.score_trace(route,trace[:,i],int(k),float(onset[i]))
                if any(r[name]!=v for name,v in expected.items()) or np.any(q[k:,i]):
                    raise ValueError('Corrupt score or invalid attitude padding')
                # Check all attitude samples, including any warm-up failure.
                heading_displacement(trace[:k,i,:2],q[:k,i])
            by_arm[arm]=(trace,length,q,records)
        for j,speed in enumerate(p.SPEEDS):
            idx=range(j*p.TRIALS_PER_CASE,(j+1)*p.TRIALS_PER_CASE)
            row={'seed':seed,'case':p.case_id(route,speed),'n_per_arm':len(idx),'arms':{}}
            ends=[int(min(by_arm[a][1][i] for a in ARMS)) for i in idx]
            ends=np.minimum(ends,p.SETTLE_STEPS+round(WINDOW_SECONDS/p.STEP_DT))
            row['common_interval_trial_count']=int(np.sum(ends>p.SETTLE_STEPS))
            row['common_interval_full_window_trials']=int(np.sum(ends==p.SETTLE_STEPS+round(WINDOW_SECONDS/p.STEP_DT)))
            for arm,(trace,length,q,records) in by_arm.items():
                neg=pos=0; parts=[]; failure=Counter()
                for i,end in zip(idx,ends):
                    labels=records[i]['failures']; failure.update(labels)
                    if 'lane_exit' in labels:
                        y=trace[length[i]-1,i,1]
                        neg+=y<0; pos+=y>0
                    if end>p.SETTLE_STEPS:
                        path=trace[p.SETTLE_STEPS:end,i,:2]
                        a,b=heading_displacement(path,q[p.SETTLE_STEPS:end,i])
                        if abs(a+b-(float(path[-1,1])-float(path[0,1])))>1e-10:
                            raise ValueError('Displacement decomposition does not conserve lateral displacement')
                        parts.append((a,b,a+b))
                ns=lambda f:np.array(f(parts,axis=0)).tolist() if parts else None
                row['arms'][arm]={'negative_lane_exits':int(neg),'positive_lane_exits':int(pos),
                    'successes':sum(records[i]['success'] for i in idx),'failure_flags':dict(failure),
                    'common_interval_mean_m__heading_sideways_total':ns(np.mean),
                    'common_interval_median_m__heading_sideways_total':ns(np.median)}
            fraction=MIN_STRONG_DIRECTIONAL_FRACTION*len(idx)
            reproduced.append(row['arms']['native']['negative_lane_exits']>=fraction)
            flips.append(row['arms']['reflected']['positive_lane_exits']>=fraction)
            table.append(row)
    return {'version':VERSION,'assessment_only':True,'optimizer_updates':0,'formal_goal_complete':False,
            'native_drift_reproduced_all_four_cells':all(reproduced),
            'direction_follows_policy_all_four_cells':all(reproduced) and all(flips),
            'interpretation_limit':'Fixed geometry, same checkpoint. Not deployment or proof of training cause.',
            'tables':table,'manifest_sha256':evidence}


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--plan',type=lambda s:Path(s).resolve(),required=True)
    cli.add_argument('--plan-sha256',required=True)
    cli.add_argument('--output-dir',type=lambda s:Path(s).resolve(),required=True)
    cli.add_argument('--preflight-only',action='store_true')
    cli.add_argument('--worker',action='store_true')
    cli.add_argument('--seed',type=int,choices=p.SEEDS)
    cli.add_argument('--arm',choices=ARMS)
    args=cli.parse_args()
    if args.worker:
        if args.arm is None or args.seed is None or args.preflight_only:cli.error('Worker requires one declared arm and layout')
        return worker(args)
    if args.output_dir.exists() or args.output_dir.parent!=BASE:
        raise FileExistsError('Never overwrite an existing assessment or publish outside the approved goal')
    plan,files=validate(args)
    if args.preflight_only:
        if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('Hide CUDA for CPU preflight')
        print(json.dumps(preflight(plan,files),indent=2));return
    args.ledger=BASE/'gpu_ledger.json'; args.contract=CONTRACT;args.max_wall_hours=MAX_SECONDS/3600
    def interrupted(signum,frame):raise RuntimeError(f'Signal {signum}; no automatic retry')
    for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,interrupted)
    with ExitStack() as stack:
        for lockpath in (GPU_LOCK,args.ledger.with_suffix('.lock')):
            fd=stack.enter_context(lockpath.open('a'));fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan,files=validate(args)
        run=Campaign(args); run.contract=read(CONTRACT);run.contract_sha=sha(CONTRACT);run.ledger=read(args.ledger)
        run.fingerprints=files;run.reused_artifacts={**plan['immutable_inputs'],str(args.plan):args.plan_sha256}
        ledger=run.ledger; lim=run.contract['limits']
        if (ledger['contract_sha256']!=run.contract_sha or ledger['limit_gpu_seconds']!=lim['server_gpu_hours']*3600
            or any(j['status']=='running' for j in ledger['jobs']) or not candidate_capacity_available(len(ledger['candidate_configurations']), lim['major_candidate_training_configurations'])):
            raise RuntimeError('Unreconciled or capped ledger')
        if ledger['limit_gpu_seconds']-ledger['consumed_gpu_seconds']<MAX_SECONDS:
            raise BudgetExceeded('Cannot reserve the full bounded intervention')
        if subprocess.check_output(['nvidia-smi','--id=0','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():
            raise RuntimeError('Other GPU compute process; no overlap')
        run.guard(); run.output.mkdir(exist_ok=False); run.owns_output=run.owns_ledger=True
        write_json(run.output/'source_hashes.json',files);write_json(run.output/'plan.json',plan)
        run.state.update(version=VERSION,workflow='paired_sagittal_reflection_diagnosis',training_started=False,assessment_only=True,
                         completed_updates=18001,checkpoint=plan['checkpoint']['checkpoint'],preflight_complete=False)
        run.publish()
        try:
            write_json(run.output/'preflight.json',preflight(plan,files));run.state['preflight_complete']=True;run.publish()
            for seed in p.SEEDS:
                for arm in ARMS:
                    stage=f'direction_{arm}_{seed}'
                    run.run(stage,[sys.executable,'-u','-m','scripts.run_him_traversal_direction','--worker','--plan',str(args.plan),
                        '--plan-sha256',args.plan_sha256,'--output-dir',str(run.output/stage),'--seed',str(seed),'--arm',arm],
                        timeout_seconds=STAGE_SECONDS)
            run.guard()
            result=run.output/'result.json';write_json(result,review(run.output,plan))
            run.state.update(status='needs_diagnosis',stage='slope_direction_review',result=str(result),result_sha256=sha(result),finished=now())
        except BaseException as e:
            run.state.update(status='paused_user' if isinstance(e,UserHold) and 'PAUSE' in str(e) else
                             'stopped_user' if isinstance(e,UserHold) else 'stopped_budget' if isinstance(e,BudgetExceeded)
                             else 'failed',error=repr(e),finished=now());raise
        finally:
            run.stop_child();run.publish()


if __name__=='__main__':main()
