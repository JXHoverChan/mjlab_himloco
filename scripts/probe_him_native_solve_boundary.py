"""Split the frozen Go2 physics step at the native constraint solve.

No policy, scoring, model edits, row sorting, or CUDA on the local host.
Both diagnostic arms call the *same* native solve (and, on CUDA, graph).
Only the reassembly arm reruns the original prefix before that solve.
"""
from __future__ import annotations


import argparse
from dataclasses import fields
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys

SCHEMA = 'him-native-solve-boundary-v1'
STAGE = 'native_solve_gpu'
WORKFLOW = 'native_solve_boundary'
GPU_SECONDS, STOP_RESERVE = 300, 360
SOLVE_FIELDS = ('qacc', 'qfrc_constraint', 'solver_niter')
ARMS = ('reassemble', 'fixed_assembly')


def read(path):
    return json.loads(Path(path).read_text())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_hold(args):
    from scripts.run_blind_locomotion_campaign import UserHold

    if any((d / m).exists() for d in (args.output_dir, args.parent_state.parent,
           args.contract.parent, args.contract.parent/'event_driven_wait')
           for m in ('PAUSE', 'STOP', 'MANUAL_GOAL_HOLD')):
        raise UserHold('Manual hold; no new diagnostic')


def prepare_plan(args, root):
    from importlib.metadata import version
    from scripts.run_lp_acrl_cycle import sha, validate_runtime_provenance, validate_selected_runtime

    parent = args.parent_state.parent
    require(root.name == '4.1' and sys.executable == '/opt/venv/bin/python'
            and parent.name == 'diagnosis_4_1_native_step_repeat'
            and args.output_dir == parent.parent/'diagnosis_4_1_native_solve_boundary', 'Wrong release, parent or output scope')
    check_hold(args)
    state = read(args.parent_state)
    gpu = parent/'native_step_gpu/result.json'
    require(state['status'] == 'needs_diagnosis' and state['stage'] == 'native_step_repeat_review'
            and state['child_pid'] is None and not Path(f'/proc/{state["driver_pid"]}').exists()
            and not state['training_started'] and state['source_root'] == str(root)
            and state['result'] == str(gpu) and state['result_sha256'] == sha(gpu) == args.parent_result_sha256,
            'The parent must be the reviewed terminal native diagnostic')
    old_plan_file = parent/'plan.json'
    old = read(old_plan_file)
    require(sha(args.contract) == old['contract_sha256'] and old['source_root'] == str(root)
            and old['output'] == str(parent), 'Parent plan goal/source identity mismatch')
    hint, = (Path(p) for p in old['immutable_inputs'] if p.endswith('/probe_him_native_step_repeat.py'))
    cuda_verify = read(gpu)
    old_source = read(parent/'source_hashes.json')
    require(old_source == old['source_hashes'], 'Parent source records disagree')
    plan_files = {str(p): sha(p) for p in (args.parent_state, old_plan_file, parent/'source_hashes.json',
                   gpu, args.cpu_reference, Path(__file__).resolve())} | old['immutable_inputs']
    require(all(Path(p).is_absolute() and sha(p) == h for p,h in plan_files.items()), 'Immutable input fingerprint mismatch')
    require(all(not Path(p).is_absolute() and '..' not in Path(p).parts and sha(root/p)==h
                for p,h in old_source.items()), 'Frozen source fingerprint mismatch')
    runtime = validate_selected_runtime(root/'mujoco_warp.runtime.local.json')
    benchmark = read(old['reference_manifest'])
    require(all(version(p)==v for p,v in benchmark['software']['packages'].items()), 'Archived benchmark dependency versions differ')
    original = {'cpu': read(args.cpu_reference), 'cuda:0': cuda_verify}
    require(sha(args.cpu_reference) == args.cpu_reference_sha256, 'Parent CPU receipt fingerprint differs')
    parents = {'cpu':args.cpu_reference.parent, 'cuda:0':gpu.parent}
    cases = {}
    for device, receipt in original.items():
        validate_runtime_provenance(receipt['runtime'])
        world_count = old['cpu_worlds' if device=='cpu' else 'gpu_worlds']
        require(receipt['status']=='complete' and receipt['device']==device and receipt['plan_sha256']==sha(old_plan_file)
                and not receipt['policy_loaded'] and receipt['scored_trials']==0
                and receipt['runtime']['selection']['package_root']==runtime['config']['package_root'], 'Parent fixture identity differs')
        cases[device] = []
        for row, (kind, mode, scale) in zip(receipt['cases'], old['cases'], strict=True):
            p = parents[device]/kind/'physical_inputs.npz'
            f0 = parents[device]/kind/'fork_00.npz'
            require(sha(p)==row['physical_inputs_archive_sha256'] and sha(f0)==row['replays'][0]['file_sha256']
                    and row['condition']==f'{kind}_{mode}_r{scale}' and row['worlds']==world_count
                    and row['physics_sha256']==old['physics_sha256'][kind], 'Archived scene or integration input differs')
            plan_files.update({str(p):sha(p), str(f0):sha(f0)})
            cases[device].append({k:row[k] for k in ('condition','worlds','physics_sha256','integrator',
                                  'input_state_sha256','integration_fields','compiled_model_array_sha256')} |
                                 {'kind':kind, 'command_mode':mode, 'scale':scale,
                                  'inputs':str(p), 'stock_step':str(f0)})
    return {'schema':SCHEMA,'source_root':str(root),'output':str(args.output_dir),
            'parent_state':str(args.parent_state),'parent_result_sha256':sha(gpu),'seed':old['layout'],
            'history_length':benchmark['checkpoint']['history_length'], 'forks_per_arm':old['forks_per_snapshot'],
            'cases':cases, 'source_hashes':old_source, 'immutable_inputs':plan_files,'reference_tools':str(hint),
            'comparison':'native reassembly versus one byte-identical assembled native state before the same solve',
            'policy_loaded':False, 'scored_trials':0, 'gpu_timeout_seconds':GPU_SECONDS,'gpu_reservation_seconds':STOP_RESERVE}


def read_plan(args, root):
    from scripts.run_lp_acrl_cycle import sha

    require(sha(args.plan)==args.plan_sha256, 'Pinned plan checksum mismatch')
    plan=read(args.plan)
    require(plan==prepare_plan(args, root), 'Frozen plan or input identity changed')
    return plan


def reference_tools(plan):
    spec=importlib.util.spec_from_file_location('native_step_reference',plan['reference_tools'])
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def physical_stages(model, data):
    """Original forward/step sequence for the proven flags, split before solve."""
    from mujoco_warp._src import forward, sensor, solver
    from mujoco_warp._src.types import EnableBit, IntegratorType

    require(not(model.opt.enableflags & (EnableBit.SLEEP | EnableBit.ENERGY)) and not model.callback.control,
            'Only the frozen no-sleep/no-energy/no-callback forward path is supported')
    if model.opt.integrator == IntegratorType.EULER:
        integrate=forward.euler
    elif model.opt.integrator in (IntegratorType.IMPLICITFAST,IntegratorType.IMPLICIT):
        integrate=forward.implicit
    else:
        raise ValueError('Only single-solve native integrators are admissible')

    def assemble():
        forward.fwd_position(model, data, factorize=False)
        data.sensordata.zero_()
        sensor.sensor_pos(model,data)
        data.energy.zero_()
        forward.fwd_velocity(model,data)
        sensor.sensor_vel(model,data)
        forward.fwd_actuation(model,data)
        forward.fwd_acceleration(model,data,factorize=True)

    def solve():
        solver.solve(model,data)

    def finish():
        sensor.sensor_acc(model,data)
        integrate(model,data)

    return assemble, solve, finish


def capture_graphs(fns, sim, wp):
    from mjlab.sim.sim import _suspend_gc

    with _suspend_gc():
        graphs=[]
        for fn in fns:
            with wp.ScopedCapture(device=sim.wp_device) as captured:
                fn()
            if captured.graph is None:
                raise RuntimeError('Missing native CUDA stage graph')
            graphs.append(captured.graph)
    return tuple(lambda g=g: wp.capture_launch(g) for g in graphs)


def read_npz(path):
    import numpy as np

    with np.load(path,allow_pickle=False) as a:
        return {k:a[k] for k in a.files}


def digests(native):
    """Independently hash every native array after read-back, without accumulating host copies."""
    import numpy as np

    result={}
    for k,v in sorted(native.items()):
        a=np.ascontiguousarray(v.numpy())
        h=hashlib.sha256(repr((a.shape,a.dtype.str)).encode())
        if a.size:
            h.update(memoryview(a).cast('B'))
        result[k]=h.hexdigest()
    return result


def snapshot(native, wp):
    return {k:wp.clone(a) for k,a in native.items() if a.size}


def restore(native, saved, wp):
    for k,a in saved.items():
        wp.copy(native[k],a)


def diff_arrays(a, b, names):
    import numpy as np

    result={}
    for k in names:
        x,y=a[k],b[k]
        require(x.shape==y.shape and x.dtype==y.dtype and np.isfinite(x).all() and np.isfinite(y).all(), f'Invalid {k} output')
        d=np.abs(x.astype('float64')-y.astype('float64')); worlds=len(x)
        bits=(np.ascontiguousarray(x).view(np.uint8)!=np.ascontiguousarray(y).view(np.uint8)).reshape(worlds,-1)
        result[k]={'changed_world_ids':np.flatnonzero((d!=0).reshape(worlds,-1).any(1)).tolist(),
                   'byte_changed_world_ids':np.flatnonzero(bits.any(1)).tolist(),
                   'max_abs_delta':float(d.max(initial=0))}
    return result


def check_active_constraints(data, probe):
    """Only active solver rows are meaningful; never diagnose uninitialized padding."""
    import numpy as np

    cap=probe.assert_capacity(data)
    nefc=data.nefc.numpy()
    require(cap['contacts']>0 and np.any(nefc>0), 'Nontrivial contact constraints required')
    for name in ('D','pos','vel','aref','frictionloss'):
        arr=getattr(data.efc,name).numpy()
        active=arr[np.arange(arr.shape[1])[None,:]<nefc[:,None]]
        if not np.isfinite(active).all():
            raise FloatingPointError(f'Nonfinite active constraint input: efc.{name}')
    return cap


def replay_case(args, plan, probe, case, device, directory):
    import numpy as np
    import torch
    import warp as wp
    from mjlab.envs import ManagerBasedRlEnv
    from scripts.run_lp_acrl_cycle import sha, write_json
    from src.benchmarks.blind_loco.runner import compiled_physics_sha
    from src.benchmarks.him_tracking.protocol import Condition, terrain_bank, test_plan
    from src.benchmarks.him_tracking.terrains import make_environment_cfg, spawn_offsets
    from src.nan_diagnostics import install_nan_diagnostics

    n,bank=case['worlds'],terrain_bank(case['kind'])
    archived=read_npz(case['inputs']); stock_archived=read_npz(case['stock_step'])
    fields_in=case['integration_fields']
    require(probe.bytes_digest({k:archived[k] for k in fields_in})==case['input_state_sha256'], 'Archive state bytes differ')
    cfg=make_environment_cfg(bank,n,plan['history_length'],plan['seed'])
    cfg.sim.nan_guard.enabled=True
    cfg.sim.nan_guard.output_dir=str(directory/'nan_guard')
    env=ManagerBasedRlEnv(cfg,device=device)
    try:
        sim=env.sim; model=sim.wp_model; data=sim.wp_data
        require(compiled_physics_sha(sim.mj_model)==case['physics_sha256'] and
                int(sim.mj_model.opt.integrator)==case['integrator'] and
                bool(sim.use_cuda_graph and sim.step_graph is not None)==(device=='cuda:0'), 'Compiled physics or stock step path differs')
        guard=install_nan_diagnostics(env,task_id='native assembled-solve comparison',log_dir=directory)
        require(guard is not None,'Detailed numerical diagnostics mandatory')
        with torch.inference_mode(),wp.ScopedDevice(sim.wp_device):
            term=env.command_manager.get_term('twist')
            term.schedule=torch.zeros((n,probe.SETTLE_CONTROL_STEPS+1,3),device=device);term.active.fill_(True)
            condition=Condition(case['kind'],case['command_mode'],case['scale'])
            _,jitter,levels,types=test_plan(condition,probe.ASSESSMENT_BATCH,0,plan['seed'])
            require(np.array_equal(archived['terrain_types'],types[:n]) and
                    np.array_equal(archived['terrain_levels'],levels[:n]),'Archived terrain layout differs')
            terrain=env.scene.terrain
            terrain.terrain_types[:]=torch.as_tensor(types[:n],device=device)
            terrain.terrain_levels[:]=0
            terrain.env_origins[:]=terrain.terrain_origins[0,terrain.terrain_types]
            env.benchmark_initial_offsets=torch.as_tensor(spawn_offsets(bank,types[:n],jitter[:n]),device=device)
            env.benchmark_initial_pitch=torch.zeros(n,device=device)
            env.reset(seed=plan['seed'])
            native=probe.native_arrays(data,wp)
            scalars={f.name:getattr(data,f.name) for f in fields(data) if isinstance(getattr(data,f.name),(int,float,bool))}
            model_arrays=probe.native_arrays(model,wp)
            require(probe.bytes_digest({k:a.numpy() for k,a in model_arrays.items() if a.size})==case['compiled_model_array_sha256'],
                    'Device model differs from the recorded native step')
            model_hashes=digests(model_arrays)
            for k in fields_in:
                a=native[k]; v=archived[k]
                require(a.numpy().shape==v.shape and a.numpy().dtype==v.dtype, f'State field layout differs: {k}')
                if a.size:
                    source=wp.array(v,dtype=a.dtype,device=sim.wp_device);wp.copy(a,source)
            raw_state=snapshot(native,wp)
            initial=probe.bytes_digest({k:native[k].numpy() for k in fields_in})
            require(initial==case['input_state_sha256'],'Archive load did not reproduce the integration input')
            fns=physical_stages(model,data)
            assemble,solve,finish=capture_graphs(fns,sim,wp) if device=='cuda:0' else fns
            restore(native,raw_state,wp)
            sim.step(); stock,stock_cap=probe.sample_solve(data)
            np.savez(directory/'stock_step.npz',**stock)
            stock_fields=(*probe.TRACE_FIELDS,'nefc')
            against_archive=diff_arrays(stock_archived,stock,stock_fields)
            if device=='cpu':
                require(probe.bytes_digest(stock)==probe.bytes_digest(stock_archived), 'Reconstructed CPU stock step differs from archived original')
            results={arm:[] for arm in ARMS}
            baseline_solve=baseline_final=first_assembled=fixed=None
            for arm in ARMS:
                for i in range(plan['forks_per_arm']):
                    check_hold(args)
                    current_native=probe.native_arrays(data,wp)
                    require(native.keys()==current_native.keys() and all(current_native[k] is a for k,a in native.items())
                            and all(getattr(data,k)==v for k,v in scalars.items()), 'Native graph-bound arrays or scalars changed')
                    restore(native,raw_state if arm=='reassemble' else fixed,wp)
                    require(probe.bytes_digest({k:native[k].numpy() for k in fields_in})==initial,'Integration input changed')
                    with guard.watch(sim.data):
                        if arm=='reassemble':
                            assemble()
                        cap=check_active_constraints(data,probe)
                        assembled=digests(native)
                        if first_assembled is None:
                            fixed=snapshot(native,wp)
                            first_assembled=assembled
                            write_json(directory/'first_assembled_sha256.json',assembled)
                        changed=sorted(k for k in assembled if assembled[k]!=first_assembled[k])
                        if arm=='fixed_assembly':
                            require(not changed,'Read-back assembled buffers differ on fixed-assembly arm')
                        write_json(directory/'active_fork.json',{'arm':arm,'index':i,'before_solve_array_sha256':assembled,'capacity':cap})
                        solve()
                    solved={k:native[k].numpy().copy() for k in SOLVE_FIELDS}
                    if not all(np.isfinite(a).all() for a in solved.values()):
                        np.savez(directory/'invalid_solved_output.npz',**solved)
                        raise FloatingPointError('Nonfinite direct native solve output')
                    with guard.watch(sim.data):
                        finish()
                    final,_=probe.sample_solve(data)
                    target=directory/f'{arm}_{i:02d}.npz'
                    np.savez(target,**final,**{'solve.'+k:v for k,v in solved.items()})
                    if baseline_final is None:
                        baseline_final,baseline_solve=final,solved
                    results[arm].append({'index':i,'capacity':cap,'before_solve_array_sha256':assembled,
                        'input_array_changes_from_first_assembly':changed,'file_sha256':sha(target),
                        'solve_changes':diff_arrays(baseline_solve,solved,SOLVE_FIELDS),
                        'poststep_changes':diff_arrays(baseline_final,final,stock_fields)})
                    write_json(directory/'partial.json',results)
            require(digests(model_arrays)==model_hashes,'Device model changed during replay')
        match=probe.bytes_digest(stock)==probe.bytes_digest(baseline_final)
        require(device!='cpu' or match,'CPU partition does not match the stock step bytes')
        return {'condition':case['condition'],'worlds':n,'physics_sha256':case['physics_sha256'],
                'verified_input_state_sha256':initial,'native_arrays_verified':len(native),
                'executed_graphs':device=='cuda:0','stock_archive_diff':against_archive,
                'stock_trace_sha256':sha(directory/'stock_step.npz'),'stock_matches_partition_bitwise':match,
                'stock_capacity':stock_cap,'records':results}
    finally:
        env.close()


def run_fixture(args, plan, device, output):
    from scripts.run_lp_acrl_cycle import sha, validate_runtime_provenance, write_json
    from src.mujoco_warp_runtime import configure_runtime, verify_runtime

    configure_runtime();runtime=verify_runtime();validate_runtime_provenance(runtime)
    import torch
    import warp as wp
    from mjlab.utils.torch import configure_torch_backends

    if device=='cpu':
        require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not torch.cuda.is_available() and not wp.is_cuda_available(),
                'CPU preflight must not see CUDA')
    configure_torch_backends()
    output.mkdir(exist_ok=False)
    probe=reference_tools(plan)
    result={'schema':SCHEMA,'status':'running','device':device,'runtime':runtime,'plan_sha256':sha(args.plan),
            'policy_loaded':False,'scored_trials':0,'cases':[]}
    write_json(output/'result.json',result)
    try:
        for case in plan['cases'][device]:
            check_hold(args)
            d=output/case['kind'];d.mkdir()
            result['cases'].append(replay_case(args,plan,probe,case,device,d))
            write_json(output/'result.json',result)
        result['status']='complete'
    except BaseException as e:
        result.update(status='failed',error=f'{type(e).__name__}: {e}')
        raise
    finally:
        write_json(output/'result.json',result)


def admit_cpu(plan, receipt, plan_sha256):
    require(receipt['schema']==SCHEMA and receipt['status']=='complete' and receipt['device']=='cpu' and
            receipt['plan_sha256']==plan_sha256 and not receipt['policy_loaded'] and receipt['scored_trials']==0,
            'Successful same-plan CPU verification is required')
    for expected,row in zip(plan['cases']['cpu'],receipt['cases'],strict=True):
        require(row['condition']==expected['condition'] and row['worlds']==expected['worlds'] and
                row['physics_sha256']==expected['physics_sha256'] and row['verified_input_state_sha256']==expected['input_state_sha256'] and
                row['stock_matches_partition_bitwise'] and not row['executed_graphs'] and row['native_arrays_verified']>0,
                'CPU split/stock equivalence and provenance are required')
        for arm in ARMS:
            require(len(row['records'][arm])==plan['forks_per_arm'] and
                    all(not r['input_array_changes_from_first_assembly'] for r in row['records'][arm] if arm=='fixed_assembly'),
                    'Incomplete or changed CPU input')


def supervise(args, root):
    from scripts.run_blind_locomotion_campaign import BudgetExceeded, Campaign, UserHold
    from scripts.run_lp_acrl_cycle import now, sha, write_json
    from src.experiment_control.server_runtime import GPU_LOCK, candidate_capacity_available

    class SolveCampaign(Campaign):
        def guard(self):
            check_hold(self.args);super().guard()

    with GPU_LOCK.open('a') as g,args.ledger.with_suffix('.lock').open('a') as l:
        for fd in (g,l):
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan=read_plan(args,root)
        require(sha(args.cpu_receipt)==args.cpu_sha256,'CPU receipt bytes do not match')
        admit_cpu(plan,read(args.cpu_receipt),args.plan_sha256)
        args.seed=plan['seed'];args.max_wall_hours=480/3600
        run=SolveCampaign(args);run.contract,run.contract_sha,run.ledger=read(args.contract),sha(args.contract),read(args.ledger)
        ledger,limits=run.ledger,run.contract['limits']
        if (ledger['contract_sha256']!=run.contract_sha or ledger['limit_gpu_seconds']!=limits['server_gpu_hours']*3600
                or ledger['limit_gpu_seconds']-ledger['consumed_gpu_seconds']<STOP_RESERVE
                or any(j['status']=='running' for j in ledger['jobs'])
                or not candidate_capacity_available(len(ledger['candidate_configurations']), limits['major_candidate_training_configurations'])):
            raise BudgetExceeded('GPU budget, stop margin, and clean ledger are required')
        run.fingerprints=plan['source_hashes']
        run.reused_artifacts=plan['immutable_inputs']|{str(args.plan):args.plan_sha256,str(args.cpu_receipt):args.cpu_sha256}
        run.guard();run.output.mkdir(exist_ok=False);run.owns_output=run.owns_ledger=True
        write_json(run.output/'plan.json',plan);write_json(run.output/'source_hashes.json',run.fingerprints)
        run.state.update(version='4.1',workflow=WORKFLOW,training_started=False,completed_updates=19001,
            assessment_only=True,preflight_complete=True,formal_goal_complete=False,parent_state=str(args.parent_state),
            gpu_reservation_seconds=STOP_RESERVE)
        run.publish()
        try:
            command=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'gpu-worker','--parent-state',str(args.parent_state),
                     '--parent-result-sha256',args.parent_result_sha256,'--cpu-reference',str(args.cpu_reference),
                     '--cpu-reference-sha256',args.cpu_reference_sha256,'--plan',str(args.plan),'--plan-sha256',args.plan_sha256,
                     '--output-dir',str(run.output)]
            run.run(STAGE,command,timeout_seconds=GPU_SECONDS);run.guard()
            result=run.output/STAGE/'result.json'
            require(read(result)['status']=='complete','Incomplete diagnostic')
            run.state.update(status='needs_diagnosis',stage='native_solve_boundary_review',result=str(result),result_sha256=sha(result),finished=now())
        except BaseException as e:
            run.state.update(status='paused_user' if isinstance(e,UserHold) else 'failed',
                             stage='native_solve_boundary_interrupted',error=f'{type(e).__name__}: {e}',finished=now())
            raise
        finally:
            run.stop_child();run.publish()


def main():
    if not __package__:
        sys.path.insert(0,str(Path.cwd()))
    from scripts.run_blind_locomotion_campaign import ROOT
    from src.experiment_control.server_runtime import require_server_workspace, require_supervised_job

    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('plan','cpu-fixture','supervise','gpu-worker'))
    for name in ('parent-state','parent-result-sha256','cpu-reference','cpu-reference-sha256','output-dir'):
        p.add_argument('--'+name,required=True,type=str if name.endswith('sha256') else Path)
    p.add_argument('--plan',type=Path);p.add_argument('--plan-sha256')
    p.add_argument('--cpu-receipt',type=Path);p.add_argument('--cpu-sha256')
    args=p.parse_args()
    args.parent_state,args.cpu_reference,args.output_dir=(v.resolve() for v in (args.parent_state,args.cpu_reference,args.output_dir))
    args.contract=args.parent_state.parent.parent/'goal_contract.json';args.ledger=args.contract.parent/'gpu_ledger.json'
    root=require_server_workspace(ROOT)
    require(Path.cwd()==root,'Run from frozen root')
    if args.mode=='plan':
        print(json.dumps(prepare_plan(args,root),indent=2,sort_keys=True,allow_nan=False));return
    if not (args.plan and args.plan_sha256):
        p.error('The exact immutable plan is required')
    args.plan=args.plan.resolve()
    if args.mode=='supervise':
        if not (args.cpu_receipt and args.cpu_sha256):
            p.error('The exact verified CPU receipt is required')
        args.cpu_receipt=args.cpu_receipt.resolve()
        def interrupt(signum,_frame):
            raise InterruptedError(f'Supervisor received signal {signum}')
        signal.signal(signal.SIGTERM,interrupt);signal.signal(signal.SIGINT,interrupt)
        supervise(args,root);return
    plan=read_plan(args,root)
    if args.mode=='cpu-fixture':
        run_fixture(args,plan,'cpu',args.plan.parent/'cpu_fixture')
    else:
        scope=require_supervised_job(args.ledger,STAGE,root=root,required_files=(
            'mujoco_warp.runtime.local.json','src/nan_diagnostics.py','src/benchmarks/him_tracking/runner.py'))
        require(Path(scope['campaign'])==args.output_dir and os.environ.get('CUDA_VISIBLE_DEVICES')=='0',
                'Matching locked server GPU job required')
        run_fixture(args,plan,'cuda:0',args.output_dir/STAGE)


if __name__=='__main__':
    main()
