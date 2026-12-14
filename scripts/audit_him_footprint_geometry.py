"""Read-only audit of the four nominal foot projections on native triangle surfaces.

No motion, policy inference, synthetic friction, or change to the frozen scorer.
A projected foot point is not evidence of contact or load during motion.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
from contextlib import closing

import numpy as np


LEGS = ('FR', 'FL', 'RR', 'RL')
CROSS_LEG = ((0, 1), (2, 3))
RAY_EPS_M = 1e-7
GRAD_EPS = 1e-7
EDGE_EPS_CELL = 1e-8


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def triangles(heights, uv, spacing):
    """Exact height and gradient of the native lower-left/upper-right split.

    uv indexes (column, row); heights is indexed (row, column). A point on a
    lattice edge has a well-defined height, but may have more than one normal.
    Flag it explicitly rather than silently treating an arbitrary side as truth.
    """
    z=np.asarray(heights, dtype=np.float64)
    uv=np.asarray(uv,dtype=np.float64); spacing=np.asarray(spacing,dtype=np.float64)
    require(z.ndim==2 and min(z.shape)>=2 and uv.ndim==2 and uv.shape[1]==2 and
            spacing.shape==(2,) and np.isfinite(uv).all() and np.isfinite(spacing).all() and (spacing>0).all(),
            'Invalid native triangle coordinates')
    ij=np.floor(uv).astype(np.int64); c,r=ij.T
    require((ij>=0).all() and (c+1<z.shape[1]).all() and (r+1<z.shape[0]).all(),
            'Nominal foot projection outside its declared heightfield')
    u,v=(uv-ij).T
    # Triangle [LL, LR, UR] below the diagonal, [LL, UL, UR] above it.
    below=u>=v
    ll=z[r,c]; lr=z[r,c+1]; ul=z[r+1,c]; ur=z[r+1,c+1]
    gradient_cell=np.column_stack((np.where(below,lr-ll,ur-ul), np.where(below,ur-lr,ul-ll)))
    height=ll+np.einsum('ni,ni->n', gradient_cell,uv-ij)
    boundary=np.minimum.reduce((u,v,1.-u,1.-v,np.abs(u-v)))<=EDGE_EPS_CELL
    interior=ij+np.where(below[:,None], (2./3.,1./3.),(1./3.,2./3.))
    return height,gradient_cell/spacing,interior,boundary


def seam_report(feet_xy, gradient, center, sign, boundary=None):
    """Find pairs on opposite sides AND with gradients facing opposite ways.

    ``sign`` indicates a ridge (+1) or trough (-1), not a commanded direction.
    This excludes straddling a flat platform or a slope aligned with the seam.
    """
    xy, g, center = map(np.asarray,(feet_xy,gradient,center))
    require(xy.shape==g.shape==(4,2) and center.shape==(2,) and sign in (-1,1) and
            np.isfinite(xy).all() and np.isfinite(g).all(), 'Expected four ordered foot probes on one surface')
    relative=xy-center
    signs=g*sign
    valid=np.ones(4,dtype=bool) if boundary is None else ~np.asarray(boundary,dtype=bool)
    negative=(relative<0.)&(signs>GRAD_EPS)&valid[:,None]
    positive=(relative>0.)&(signs<-GRAD_EPS)&valid[:,None]
    straddles=negative.any(axis=0)&positive.any(axis=0)
    pairs=[(negative[a]&positive[b]) | (positive[a]&negative[b]) for a,b in CROSS_LEG]
    cross_pair=pairs[0]&pairs[1]
    normal=np.column_stack((-g,np.ones(4)))
    normal/=np.linalg.norm(normal,axis=1,keepdims=True)
    pair_valid=np.triu(valid[:,None]&valid[None,:],k=1)
    angle=np.degrees(np.arccos(np.clip(normal@normal.T,-1.,1.)))
    return {'seam_axes':straddles.tolist(), 'any_opposite_facets':bool(straddles.any()),
            'both_left_right_pairs_on_opposite_facets':bool(cross_pair.any()),
            'ambiguous_foot_gradients':int((~valid).sum()),
            'all_foot_probes_flat':bool(valid.all() and (np.linalg.norm(g,axis=1)<=GRAD_EPS).all()),
            'grade_deg':np.degrees(np.arctan(np.linalg.norm(g,axis=1)))[valid].tolist(),
            'max_normal_opening_deg':float(angle[pair_valid].max()) if pair_valid.any() else None}


class NativeSurface:
    def __init__(self, model, data, gid):
        import mujoco as mj
        require(model.geom_type[gid]==mj.mjtGeom.mjGEOM_HFIELD and
                np.array_equal(data.geom_xmat[gid].reshape(3,3),np.eye(3)),
                'Wrong native shape/rotation for the authored square slopes')
        self.model,self.data,self.gid=model,data,int(gid)
        hid=int(model.geom_dataid[gid]); nr,nc=int(model.hfield_nrow[hid]),int(model.hfield_ncol[hid])
        base=int(model.hfield_adr[hid]); hx,hy,amp,_=model.hfield_size[hid]
        self.origin=data.geom_xpos[gid].copy(); self.corner=self.origin[:2]-np.array((hx,hy))
        self.spacing=np.array([2*hx/(nc-1),2*hy/(nr-1)])
        self.height=model.hfield_data[base:base+nr*nc].copy().reshape(nr,nc).astype('float64')*amp+self.origin[2]
        # Native generator authors the centre vertex at n//2; its compiled world
        # position need not be the MjCF geom centre when n is even.
        self.seam_xy=self.corner+np.array((nc//2,nr//2))*self.spacing
        self.z_ray=float(self.origin[2]+amp+2.)
        self.ray_checks=0; self.ray_error=0.; self.gradient_error=0.
        self._verified_facets=set()

    def _ray(self, uv):
        import mujoco as mj
        x,y=self.corner+uv*self.spacing
        d=mj.mj_rayHfield(self.model,self.data,self.gid,np.array([x,y,self.z_ray]),np.array([0.,0.,-1.]))
        require(math.isfinite(d) and d>=0.,'A declared native slope ray missed')
        self.ray_checks+=1
        return self.z_ray-d

    def sample(self, feet, sign):
        uv=(feet-self.corner)/self.spacing
        h,g,interior,boundary=triangles(self.height,uv,self.spacing)
        for coord,a,z,n in zip(uv,interior,h,g,strict=True):
            self.ray_error=max(self.ray_error,abs(z-self._ray(coord)))
            key=tuple(a)
            if key not in self._verified_facets:
                # Differences of two rays wholly inside the selected triangle
                # independently verify both gradient components, not just z.
                ref=self._ray(a); increment=.125
                ray_delta=np.array([self._ray(a+(increment,0.))-ref,self._ray(a+(0.,increment))-ref])
                self.gradient_error=max(self.gradient_error,float(np.max(abs(ray_delta/(increment*self.spacing)-n))))
                self._verified_facets.add(key)
        require(self.ray_error<=RAY_EPS_M and self.gradient_error<=GRAD_EPS,
                f'Native slope fixture diverged: height {self.ray_error} gradient {self.gradient_error}')
        return {**seam_report(feet,g,self.seam_xy,sign,boundary),
                'foot_z_delta_m':float(np.ptp(h)),
                'foot_surface_height_m':h.tolist(),
                'foot_surface_gradient':[None if b else row.tolist() for b,row in zip(boundary,g,strict=True)]}

    def evidence(self):
        return {'world_seam_xy_m':self.seam_xy.tolist(), 'sample_and_gradient_ray_checks':self.ray_checks,
                'checked_unique_triangle_gradients':len(self._verified_facets),
                'maximum_height_difference_m':self.ray_error,'maximum_gradient_difference':self.gradient_error}


def summary(poses):
    require(bool(poses),'Empty reset population')
    angles=[x for p in poses for x in p['grade_deg']]
    openings=[p['max_normal_opening_deg'] for p in poses if p['max_normal_opening_deg'] is not None]
    def qs(values):
        return np.quantile(values,[0,.1,.5,.9,1]).tolist() if values else None
    return {'poses':len(poses),'any_opposite_facets':sum(p['any_opposite_facets'] for p in poses),
            'both_left_right_pairs_on_opposite_facets':sum(p['both_left_right_pairs_on_opposite_facets'] for p in poses),
            'all_foot_probes_flat':sum(p['all_foot_probes_flat'] for p in poses),
            'ambiguous_foot_gradients':sum(p['ambiguous_foot_gradients'] for p in poses),
            'quantile_order':[0,.1,.5,.9,1], 'foot_grade_deg':qs(angles), 'max_normal_opening_deg':qs(openings),
            'foot_height_span_m':qs([p['foot_z_delta_m'] for p in poses])}


def nominal_feet(model, joint_pos=None):
    import mujoco as mj
    root,=np.flatnonzero(model.jnt_type==mj.mjtJoint.mjJNT_FREE)
    address=int(model.jnt_qposadr[root]); data=mj.MjData(model)
    data.qpos[:]=model.key('init_state').qpos
    require(np.array_equal(data.qpos[address+3:address+7],(1,0,0,0)),
            'Expected the frozen nominal reset quaternion')
    if joint_pos is not None:
        joints=model.jnt_qposadr[np.arange(model.njnt)!=root]
        require(np.array_equal(data.qpos[joints].astype('float32'), np.asarray(joint_pos,dtype='float32')),
                'Checkpoint nominal joints differ')
        data.qpos[joints]=joint_pos
    mj.mj_kinematics(model,data)
    ids=[model.geom(f'robot/{leg}_foot_collision').id for leg in LEGS]
    require((model.geom_type[ids]==mj.mjtGeom.mjGEOM_SPHERE).all(),'Foot proxy is not the frozen foot geometry')
    return data.geom_xpos[ids]-data.qpos[address:address+3]


def read_eval(layout, base, expected):
    from src.benchmarks.him_tracking.results import verify_run

    folder=base/f'campaign_4_1_mirror_pair/eval_mirror_{layout}'
    require(str(folder)==expected['directory'] and
            sha(folder/'artifact_manifest.json')==expected['manifest_sha256'] and
            sha(folder/'runtime.json')==expected['runtime_sha256'], 'Frozen evaluation archive changed')
    verified=verify_run(folder)
    m=read(folder/'manifest.json')
    require(verified['status']=='verified' and verified['trials']==expected['total_trials'] and
            m['protocol_sha256']==expected['protocol_sha256'] and
            m['execution_sha256']==expected['execution_sha256'], 'Frozen evaluation protocol changed')
    return folder,m


def audit(root, plan, output):
    import mujoco as mj
    import torch
    import mjlab
    import tyro
    from mjlab.scene import Scene
    from scripts.train import TrainConfig
    from src.tasks import register_tasks
    from src.tasks.velocity.mdp.lp_acrl import digest
    from src.tasks.velocity.mdp.reward_profiles import apply_him_reward_profile
    from src.terrain_bank import build_bank_tables
    from src.benchmarks.him_tracking.protocol import command_sha, conditions, terrain_bank, test_plan
    from src.benchmarks.him_tracking.terrains import make_environment_cfg, spawn_offsets
    from src.benchmarks.blind_loco.runner import array_sha, compiled_physics_sha
    from scripts.run_lp_acrl_cycle import validate_runtime_provenance

    base=Path(plan['server_base']); ck=Path(plan['checkpoint']); config=ck.parent/'params'
    validate_runtime_provenance(read(config/'runtime_rank0.json'))
    checkpoint=torch.load(ck,map_location='cpu',weights_only=True)
    lp=checkpoint['infos']['lp_acrl']; course=lp['contract']; meta=course['context']['initial_states']
    require(checkpoint['completed_learning_iterations']==19001 and digest(course)==lp['contract_sha256']==plan['course_sha256'],
            'Wrong training checkpoint/course')
    p=root/'artifacts/cache/initial_states'/(meta['key']+'.npz')
    require(meta['key']==plan['pose_cache_key'], 'Wrong authored pose catalogue')
    with np.load(p,allow_pickle=False) as z:
        table=z['poses']; span=z['surface_span']
        content=hashlib.sha256(table.tobytes()+span.tobytes()).hexdigest()
        require(content==str(z['content_sha256'])==meta['content_sha256']==plan['pose_content_sha256'] and
                table.shape==(10,7,256,7) and span.shape==table.shape[:-1] and
                np.isfinite(table).all() and np.isfinite(span).all(),'Pose cache content differs')
    command=read(base/'campaign_4_1_mirror_pair/train_mirror_19001.command.json')['argv']
    require(command[1:5]==['-u','-m','scripts.train','Unitree-Go2-HIM-LP-ACRL'],'Unexpected frozen trainer CLI')
    register_tasks()
    args=tyro.cli(TrainConfig,args=command[5:],default=TrainConfig.from_task(command[4]),config=mjlab.TYRO_FLAGS)
    cfg=args.env;cfg.seed=args.agent.seed;cfg.validate_task_geometry()
    apply_him_reward_profile(cfg,args.reward_profile)
    # Scene compilation does not allocate physics worlds or execute reset events.
    scene=Scene(cfg.scene,device='cpu'); model=scene.compile(); cfg.sim.mujoco.apply(model)
    tables=build_bank_tables(model,cfg.scene.terrain.terrain_generator,scene.terrain.terrain_origins.numpy())
    shape_names=list(cfg.scene.terrain.terrain_generator.sub_terrains)
    require(tables.content_sha256==meta['bank'] and list(dict.fromkeys(task['terrain'] for task in course['tasks']))==shape_names,
            'Reconstructed bank differs from the training checkpoint')
    bin_buf=np.empty(mj.mj_sizeModel(model),dtype=np.uint8); mj.mj_saveModel(model,buffer=bin_buf)
    actual_model=hashlib.sha256(bin_buf.tobytes()).hexdigest()
    require(actual_model==meta['model_sha256'],f'Training compiled model differs: expected {meta["model_sha256"]}, got {actual_model}')
    canon=nominal_feet(model,meta['joint_pos']); train={}; train_probes={}; rows=[]
    for level in range(table.shape[0]):
        tables.apply_cpu(model,level)
        data=mj.MjData(model); mj.mj_kinematics(model,data); mj.mj_comPos(model,data)
        for name,sign in [('hf_pyramid_slope',1),('hf_pyramid_slope_inv',-1)]:
            col=shape_names.index(name); gid=model.geom(f'terrain_bank_{name}/level0_slot0').id
            sample=NativeSurface(model,data,gid)
            origin=tables.origins[level,col].astype('float32')
            degree=float(np.degrees(np.arctan(cfg.scene.terrain.terrain_generator.sub_terrains[name].source.slope_range[-1]*level/(table.shape[0]-1))))
            poses=[]
            for k,v in enumerate(table[level,col].astype('float32')):
                rot=np.empty(9);mj.mju_quat2Mat(rot,v[3:].astype('float64'))
                xy=(origin[:2]+v[:2]).astype('float64')
                result=sample.sample(xy+(canon@rot.reshape(3,3).T)[:,:2],sign)
                poses.append(result)
                rows.append({'split':'training_catalogue','level':level,'sign':sign,'test':k,'root_xy_m':xy.tolist(),**result})
            train.setdefault(str(level),{})[str(sign)]={'nominal_slope_deg':degree,**summary(poses)}
            train_probes[f'{level}/{sign}']=sample.evidence()
    checks={}; bench={}; bank=terrain_bank('slopes'); n=int(plan['tests_per_condition'])
    for seed,expected in plan['eval_manifests'].items():
        seed=int(seed); folder,m=read_eval(seed,base,expected)
        require(m['protocol']['tests_per_condition']==n and m['protocol']['trials_per_test']==1 and
                m['protocol']['seed']==seed and m['checkpoint']['sha256']==plan['checkpoint_sha256'],
                'Frozen evaluation scope differs')
        validate_runtime_provenance(read(folder/'runtime.json'))
        require(list(bank)==m['protocol']['terrain_bank']['slopes'], 'Evaluation slope bank differs')
        cfg_e=make_environment_cfg(bank, m['batch_size'], m['checkpoint']['history_length'], seed)
        scene=Scene(cfg_e.scene,device='cpu'); mm=scene.compile();cfg_e.sim.mujoco.apply(mm)
        require(compiled_physics_sha(mm)==m['compiled_physics']['slopes'],'Frozen evaluation slope model differs')
        data=mj.MjData(mm);mj.mj_kinematics(mm,data);mj.mj_comPos(mm,data)
        o=scene.terrain.terrain_origins[0].numpy()
        canon_e=nominal_feet(mm)[:,:2]
        free,=np.flatnonzero(mm.jnt_type==mj.mjtJoint.mjJNT_FREE)
        root_q=int(mm.jnt_qposadr[free]); nominal_q=mm.key('init_state').qpos.astype('float32')
        v0=np.zeros(mm.nv,dtype='float32')
        require(np.array_equal(nominal_q[root_q:root_q+3],
                               np.asarray(cfg_e.scene.entities['robot'].init_state.pos,dtype='float32')),
                'Evaluation nominal root differs from reset source')
        gids=[i for i in range(mm.ngeom) if mm.geom_type[i]==mj.mjtGeom.mjGEOM_HFIELD and mm.geom_bodyid[i]==mm.body('terrain').id]
        require(len(gids)==len(bank)==8,'Unexpected evaluation slope columns')
        require(np.allclose(data.geom_xpos[gids,:2],o[:,:2],rtol=0,atol=1e-6),'Evaluation terrain columns misaligned')
        surfaces=[NativeSurface(mm,data,g) for g in gids]
        bench[str(seed)]={}
        for c in [x for x in conditions(('slopes',)) if x.name in plan['cases']]:
            commands,jitters,levels,types=test_plan(c,n,0,seed)
            roots=nominal_q[root_q:root_q+3]+(o[types]+spawn_offsets(bank,types,jitters))
            with closing(sqlite3.connect((folder/'trials.sqlite').as_uri()+'?mode=ro&immutable=1',uri=True)) as db:
                accepted=db.execute('SELECT test,repeat,level,terrain,command_sha,initial_sha,samples,survival,linear_error,failure,end_time_s FROM trials WHERE condition=? ORDER BY repeat,test',(c.name,)).fetchall()
            require(len(accepted)==n,'Incomplete stored trial population')
            strat={}; audit_groups={}
            for i,(t,rep,lev,name,h,initial,samples,survival,err,failure,end_time) in enumerate(accepted):
                typ=int(types[i]); entry=bank[typ];sign=int(entry['sign'])
                require((t,rep,lev,name,h)==(i,0,int(levels[i]),entry['name'],command_sha(commands[i])), 'Frozen trial differs')
                q=nominal_q.copy(); q[root_q:root_q+3]=roots[i]
                require(array_sha(q,v0)==initial,f'Frozen reset state differs: {seed}/{c.name}/{i}')
                obs=surfaces[typ].sample(roots[i,:2].astype('float64')+canon_e,sign)
                key=str(lev),str(sign);strat.setdefault(key,[]).append(obs)
                audit_groups.setdefault(key,[]).append((err,survival))
                rows.append({'split':'frozen_evaluation','seed':seed,'condition':c.name,'level':lev,'sign':sign,
                             'test':i,'root_xy_m':roots[i,:2].tolist(),'command':commands[i].tolist(),
                             'linear_error_m_s':err,'survival':bool(survival),'samples':samples,
                             'failure':failure,'end_time_s':end_time,**obs})
            grouped={}
            for (lev,sign), r in strat.items():
                vals=audit_groups[lev,sign]
                measured=[a for a,_ in vals if a is not None]
                grouped.setdefault(lev,{})[sign]={**summary(r),'nominal_slope_deg':bank[(int(lev)-1)*2]['slope_degrees'],
                                                 'archived_linear_error_m_s':math.fsum(measured)/len(measured) if measured else None,
                                                 'archived_zero_sample_trials':len(vals)-len(measured),
                                                 'archived_failures':sum(1-s for _,s in vals)}
            bench[str(seed)][c.name]=grouped
        require(set(bench[str(seed)])==set(plan['cases']),'Missing frozen slope cases')
        checks[str(seed)]={'compiled_slope_model_sha256':m['compiled_physics']['slopes'],
                           'reset_state_identities_verified':n*len(plan['cases']),
                           'native':{b['name']:s.evidence() for b,s in zip(bank,surfaces,strict=True)}}
    require(len(rows)==len(plan['eval_manifests'])*len(plan['cases'])*n + table.shape[0]*2*table.shape[2],
            'Did not preserve all authored poses and frozen trials')
    raw=output/'footprint_rows.jsonl'
    with raw.open('x') as f:
        for row in rows:
            f.write(json.dumps(row,allow_nan=False)+'\n')
    require(not torch.cuda.is_initialized(), 'CUDA unexpectedly initialized')
    return {'schema':'him-native-footprint-geometry-audit-v1','training_catalogue':train,'frozen_evaluation':bench,
            'training_compiled_model_sha256':actual_model,'training_bank_sha256':tables.content_sha256,
            'pose_content_sha256':content,'native_training_probes':train_probes,'native_evaluation_checks':checks,
            'raw_rows_sha256':sha(raw),'raw_rows':len(rows),'foot_order':list(LEGS),'gpu_used':False,
            'policy_rollouts':0,'optimizer_updates':0}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--plan-sha256',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and sha(args.plan)==args.plan_sha256,'CPU isolation or plan identity differs')
    plan=read(args.plan); root=Path(plan['root']); base=Path(plan['server_base'])
    require(root.name=='4.1' and Path(__file__).resolve().name=='audit_him_footprint_geometry.py' and sha(__file__)==plan['audit_sha256'], 'Unexpected audit code or release')
    require(not any((d/m).exists() for d in (base,base/'event_driven_wait') for m in ('MANUAL_GOAL_HOLD','PAUSE','STOP')),'Explicit hold is active')
    for name,h in plan['immutable'].items():
        require(sha(name)==h,'Immutable input differs: '+name)
    rs=read(base/'diagnosis_4_1_tracking_repeatability/plan.json')
    for rel,h in rs['source_hashes'].items():
        require(sha(root/rel)==h,'Frozen source differs: '+rel)
    sys.path.insert(0,str(root)); os.chdir(root)
    from scripts.run_lp_acrl_cycle import validate_runtime_provenance,validate_selected_runtime
    from src.experiment_control.server_runtime import require_server_workspace
    from src.mujoco_warp_runtime import configure_runtime,verify_runtime
    require_server_workspace(root)
    config=root/'mujoco_warp.runtime.local.json'
    validate_selected_runtime(config);configure_runtime(config)
    runtime=verify_runtime(config);validate_runtime_provenance(runtime)
    import mujoco
    import mjlab
    core=Path(mujoco.__file__).resolve().parent/'libmujoco.so.3.11.0'
    recipe=Path(mjlab.__file__).resolve().parent/'terrains/heightfield_terrains.py'
    require(mujoco.mj_versionString()=='3.11.0' and sha(core)==plan['core_sha256'] and
            sha(recipe)==plan['installed_slope_author_sha256'],'Native geometry source fingerprint differs')
    args.output.mkdir(exist_ok=False)
    result=audit(root,plan,args.output)
    result.update(plan_sha256=args.plan_sha256,source_files_verified=len(rs['source_hashes']),
                  installed_slope_author_sha256=sha(recipe),core_sha256=sha(core),runtime=runtime)
    with (args.output/'result.json').open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False)


if __name__=='__main__':
    main()
