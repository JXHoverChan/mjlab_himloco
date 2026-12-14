"""Supervised GPU contact-equivalence admission for persistent CCD scratch.

No policy, learning, reduced collision capacity, changed tolerance, or numerical
masking. Original and candidate dependencies run in separate fresh processes.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]


def read(path):return json.loads(Path(path).read_bytes())


def model_xml(stress=False, multiccd=True):
    import numpy as np
    kinds=[('sphere','size=".1"'),('capsule','size=".08 .08"'),
           ('ellipsoid','size=".13 .08 .09"'),('cylinder','size=".1 .09"'),
           ('box','size=".1 .09 .08"'),('mesh','mesh="cube"')]
    vertices=' '.join(f'{x} {y} {z}' for x in (-.1,.1) for y in (-.09,.09) for z in (-.08,.08))
    bodies=[]
    if stress:
        rng=np.random.default_rng(20261116)
        for i in range(48):
            kind,attributes=kinds[4+i%2]
            pos=' '.join(map(str,rng.uniform(-.08,.08,3)))
            angle=' '.join(map(str,rng.uniform(-30,30,3)))
            bodies.append(f'<body pos="{pos}" euler="{angle}"><freejoint/>'
                          f'<geom type="{kind}" {attributes}/></body>')
    else:
        group=0
        for i,(kind1,attributes1) in enumerate(kinds):
            for kind2,attributes2 in kinds[i:]:
                x,y=3*(group%7),3*(group//7)
                bodies.append(f'<geom type="{kind1}" {attributes1} pos="{x} {y} 0" euler="10 15 20"/>')
                bodies.append(f'<body pos="{x+.14} {y+.015} .01" euler="-10 8 5"><freejoint/>'
                              f'<geom type="{kind2}" {attributes2}/></body>')
                group+=1
    return ('<mujoco><compiler angle="degree"/><option timestep=".005" ccd_iterations="200">'
            f'<flag multiccd="{"enable" if multiccd else "disable"}"/></option>'
            f'<asset><mesh name="cube" vertex="{vertices}"/></asset>'
            '<worldbody>'+''.join(bodies)+'</worldbody></mujoco>')


def worker(plan, role):
    from src.experiment_control.server_runtime import require_server_workspace,require_supervised_job
    require_server_workspace(ROOT)
    require_supervised_job(plan['ledger'],'ccd_'+role,root=ROOT,
                           required_files=['scripts/probe_him_ccd_workspace.py'])
    from src.mujoco_warp_runtime import configure_runtime,verify_runtime
    configure_runtime(Path(plan[role+'_runtime']))
    runtime=verify_runtime()
    if runtime['collision_convex_sha256']!=plan[role+'_convex_sha256']:
        raise ValueError('Actual test dependency differs from the frozen manifest')
    import gc
    import time
    import numpy as np
    import mujoco
    import mujoco_warp as mjw
    import warp as wp
    import torch
    from src.experiment_control.ccd_workspace_admission import CONTACT_FLOATS,CONTACT_INTS,assert_workspace_layout,distinct_box_mesh_pairs
    from src.experiment_control.cuda_memory_audit import snapshot
    from scripts.run_lp_acrl_cycle import write_json
    out=Path(plan['output'])/role;out.mkdir()
    torch.set_num_threads(1)
    cases=[('convex_pairs_multiccd',False,True,64,512),
           ('convex_pairs_singlecontact',False,False,64,512),
           ('grid_stride_box_mesh',True,True,1024,2048)]
    records=[]
    with wp.ScopedDevice('cuda:0'):
        for name,stress,multiccd,nworld,capacity in cases:
            model=mujoco.MjModel.from_xml_string(model_xml(stress,multiccd))
            native=mujoco.MjData(model);mujoco.mj_kinematics(model,native)
            wm=mjw.put_model(model)
            from mujoco_warp._src.types import BroadphaseType
            wm.opt.broadphase=BroadphaseType.NXN
            wd=mjw.make_data(model,nworld=nworld,nconmax=capacity,nccdmax=capacity,njmax=256)
            basepos=np.broadcast_to(native.geom_xpos,(nworld,model.ngeom,3)).copy().astype(np.float32)
            basemat=np.broadcast_to(native.geom_xmat.reshape(model.ngeom,3,3),
                                    (nworld,model.ngeom,3,3)).copy().astype(np.float32)
            # Same seeded per-world contact poses for both processes. This tests
            # the collision function directly, not a substituted integrator.
            rng=np.random.default_rng(20261116)
            basepos+=rng.uniform(-.015,.015,basepos.shape).astype(np.float32)
            wd.geom_xpos.assign(wp.array(basepos,dtype=wp.vec3))
            wd.geom_xmat.assign(wp.array(basemat,dtype=wp.mat33))
            allocations=[];executed_grids=[]
            import mujoco_warp._src.collision_convex as convex
            original_grid=convex._ccd_grid_size
            def observed_grid(*args,**kwargs):
                width=original_grid(*args,**kwargs);executed_grids.append(int(width));return width
            original_empty=wp.empty
            def observed_empty(*args,**kwargs):
                array=original_empty(*args,**kwargs)
                if sys._getframe(1).f_code.co_name=='convex_narrowphase':
                    allocations.append(dict(shape=list(array.shape),bytes=array.size*wp.types.type_size_in_bytes(array.dtype),
                                            ccd_capacity=wd.naccdmax))
                return array
            snapshot(out/'memory.jsonl',name+'_before_capture')
            wp.empty=observed_empty;convex._ccd_grid_size=observed_grid
            try:
                with wp.ScopedCapture() as capture:mjw.collision(wm,wd)
            finally:
                wp.empty=original_empty;convex._ccd_grid_size=original_grid
            write_json(out/(name+'_allocations.json'),dict(allocations=allocations,executed_grid_sizes=executed_grids))
            layout=assert_workspace_layout(allocations,persistent=role=='persistent',executed_grid_sizes=executed_grids)
            graph=capture.graph
            snapshot(out/'memory.jsonl',name+'_captured')
            timing=[];counts=[]
            for repeat in range(3):
                t=time.perf_counter();wp.capture_launch(graph);wp.synchronize()
                timing.append(time.perf_counter()-t)
                overflow=wd.overflow.numpy()
                if np.any(overflow):raise RuntimeError(f'Collision overflow {name}: {np.unique(overflow)}')
                n=int(wd.nacon.numpy()[0]);candidates=int(wd.ncollision.numpy()[0])
                values={field:getattr(wd.contact,field).numpy()[:n].copy() for field in CONTACT_INTS+CONTACT_FLOATS}
                if n<=0:raise RuntimeError('No actual contacts tested')
                np.savez(out/f'{name}_{repeat}.npz',**values)
                actual_box_mesh_pairs=distinct_box_mesh_pairs(values,model.geom_type,
                    int(mujoco.mjtGeom.mjGEOM_BOX),int(mujoco.mjtGeom.mjGEOM_MESH)) if stress else 0
                counts.append(dict(contacts=n,candidates=candidates,actual_box_mesh_pairs=actual_box_mesh_pairs))
            snapshot(out/'memory.jsonl',name+'_launched')
            if stress and role=='persistent' and (candidates<=layout['rows'] or actual_box_mesh_pairs<=layout['rows']):
                raise RuntimeError('Stress case did not actually reuse a lane for multiple candidates')
            records.append(dict(name=name,nworld=nworld,nconmax=capacity,naccdmax=wd.naccdmax,
                                ccd_iterations=int(model.opt.ccd_iterations),multiccd=multiccd,
                                allocations=allocations,workspace=layout,executed_grid_sizes=executed_grids,counts=counts,seconds=timing))
            del graph,capture,wd,wm,native,model
            gc.collect();wp.synchronize()
    # Existing exact-depth and rotated-heightfield regression remains mandatory.
    from scripts.check_mujoco_warp_hfield_surface import run_suite
    surface=run_suite('cuda:0')
    if surface['passed'] is not True:raise RuntimeError('Heightfield analytical admission failed')
    write_json(out/'surface.json',surface)
    write_json(out/'result.json',dict(status='passed',runtime=runtime,cases=records,
                                     analytical_surface_cases=len(surface['cases']),no_learning_updates=True))


def compare(plan):
    import numpy as np
    from src.experiment_control.ccd_workspace_admission import compare_contacts
    from scripts.run_lp_acrl_cycle import write_json
    output=Path(plan['output']);a,b=(read(output/role/'result.json') for role in ('original','persistent'))
    if a['status']!=b['status'] or a['status']!='passed':raise ValueError('Incomplete worker results')
    if len(a['cases'])!=len(b['cases']):raise ValueError('Case population differs')
    rows=[]
    for left,right in zip(a['cases'],b['cases']):
        for key in ('name','nworld','nconmax','naccdmax','ccd_iterations','multiccd','counts'):
            if left[key]!=right[key]:raise ValueError('Physical test contract differs: '+key)
        for repeat in range(3):
            name=left['name']
            with np.load(output/'original'/f'{name}_{repeat}.npz') as x, np.load(output/'persistent'/f'{name}_{repeat}.npz') as y:
                equality=compare_contacts(dict(x),dict(y))
            rows.append(dict(case=name,repeat=repeat,**equality))
    first=sum(x['workspace']['bytes'] for x in a['cases']);second=sum(x['workspace']['bytes'] for x in b['cases'])
    if second>=first:raise ValueError('Actual scratch allocations did not shrink')
    result=dict(status='passed',comparison='all raw contact fields bitwise equal after record-order-only sorting',
                original_convex_sha256=a['runtime']['collision_convex_sha256'],
                prepared_convex_sha256=b['runtime']['collision_convex_sha256'],
                unchanged_capacity_and_iterations=True,no_learning_updates=True,contact_comparisons=rows,
                workspace_bytes_summed_over_cases=[first,second],relative_workspace_reduction=1-second/first,
                analytical_surface_cases_per_dependency=[a['analytical_surface_cases'],b['analytical_surface_cases']])
    write_json(output/'result.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--plan-sha256',required=True)
    parser.add_argument('--worker',choices=('original','persistent'))
    parser.add_argument('--preflight-only',action='store_true')
    args=parser.parse_args()
    from scripts.run_lp_acrl_cycle import sha,write_json,now
    from src.experiment_control.server_runtime import GPU_LOCK,require_server_workspace,validate_gpu_ledger_binding
    require_server_workspace(ROOT)
    if sha(args.plan)!=args.plan_sha256:raise ValueError('Probe plan changed')
    plan=read(args.plan)
    if str(ROOT)!=plan['source_root'] or ROOT.name!=plan['version']:raise ValueError('Wrong diagnostic release')
    if args.worker:return worker(plan,args.worker)
    from scripts.run_blind_locomotion_campaign import Campaign,UserHold
    output=Path(plan['output']);contract=Path(plan['contract']);ledger=Path(plan['ledger'])
    for signum in (signal.SIGINT,signal.SIGTERM):
        signal.signal(signum,lambda n,f: (_ for _ in ()).throw(RuntimeError(f'Signal {n}')))
    with GPU_LOCK.open('a') as gpu,ledger.with_name('gpu_ledger.lock').open('a') as lock:
        for handle in (gpu,lock):fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        c,l=read(contract),read(ledger);validate_gpu_ledger_binding(l,c,sha(contract))
        if plan['contract_sha256']!=sha(contract) or output.exists() or any(j['status']=='running' for j in l['jobs']):
            raise ValueError('Probe is not an unreserved fresh diagnostic')
        source=read(plan['source_manifest'])
        if any(sha(ROOT/k)!=v for k,v in source.items()) or any(sha(k)!=v for k,v in plan['immutable'].items()):
            raise ValueError('Frozen diagnostic sources or dependencies changed')
        owner=Campaign(SimpleNamespace(output_dir=output,contract=contract,ledger=ledger,max_wall_hours=1.5,seed=42))
        owner.ledger,owner.contract,owner.contract_sha,owner.fingerprints=l,c,sha(contract),source
        owner.reused_artifacts={**plan['immutable'],str(args.plan):args.plan_sha256}
        owner.guard()
        if args.preflight_only:
            if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('CPU-only preflight required')
            print('Probe sources, both exact dependencies, contract and GPU ledger verified.');return
        output.mkdir();owner.owns_output=owner.owns_ledger=True
        shutil.copyfile(args.plan,output/'plan.json');write_json(output/'source_hashes.json',source)
        owner.state.update(version=plan['version'],workflow='ccd_persistent_workspace_admission',completed_updates=22001,
                           training_started=False,formal_goal_complete=False,preflight_complete=True)
        try:
            owner.publish()
            for role in ('original','persistent'):
                owner.run('ccd_'+role,[sys.executable,'-u','-m','scripts.probe_him_ccd_workspace',
                    '--plan',str(args.plan),'--plan-sha256',args.plan_sha256,'--worker',role],timeout_seconds=2100)
            result=compare(plan)
            owner.state.update(status='needs_diagnosis',stage='ccd_workspace_admitted',result=str(output/'result.json'),
                               result_sha256=sha(output/'result.json'),finished=now())
            owner.publish()
        except BaseException as exc:
            owner.stop_child();owner.state.update(status='paused_user' if isinstance(exc,UserHold) else 'failed',
                stage='ccd_workspace_admission_stopped',error=repr(exc),finished=now());owner.publish();raise


if __name__=='__main__':main()
