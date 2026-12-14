"""Author same-surface slope reset controls by static native collision only.

No policy inference, optimizer, integration, or benchmark change. The static
vertical contact bracket is not MuJoCo-Warp replay qualification.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
import time

import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def integer_shift_cells(root_y_relative_to_seam, y_bounds, spacing):
    """Smallest common positive integer translation clearing both sides."""
    yy = np.asarray(root_y_relative_to_seam, dtype=np.float64)
    bounds = np.asarray(y_bounds, dtype=np.float64)
    require(yy.ndim == 1 and len(yy) and np.isfinite(yy).all() and
            bounds.shape == (2,) and np.isfinite(bounds).all() and
            bounds[0] < 0 < bounds[1] and math.isfinite(spacing) and spacing > 0,
            'Bad synchronized reset footprint')
    needed = max(float(-np.min(yy + bounds[0])), float(np.max(yy + bounds[1])))
    cells = math.floor(needed / spacing) + 1
    # World-value arithmetic is checked again after the actual float32 reset.
    require(cells > 0 and np.min(yy + cells*spacing + bounds[0]) > 0 and
            np.max(yy - cells*spacing + bounds[1]) < 0, 'Cannot clear seam on lattice')
    return cells


def contact_bracket(hit, low, high, resolution):
    """Return a colliding/non-colliding bracket for a fixed vertical sweep."""
    require(math.isfinite(low) and math.isfinite(high) and
            math.isfinite(resolution) and 0 < resolution < high-low,
            'Invalid vertical search interval')
    require(hit(low) and not hit(high), 'Native collider does not bracket first contact')
    while high-low > resolution:
        mid = (low+high)/2
        require(low < mid < high, 'Vertical bracket exceeds representable precision')
        if hit(mid):
            low = mid
        else:
            high = mid
    return low, high


def clear_matched_root_z(original_z, original_bracket, target_bracket):
    """Match fall distance of the fixed nominal shape, then round as in reset."""
    a, b = original_bracket
    c, d = target_bracket
    require(all(map(math.isfinite, (a,b,c,d,original_z))) and a<b and c<d,
            'Invalid native contact bracket for clearance matching')
    exact = float(original_z) + ((c+d) - (a+b))/2
    rounded = np.float32(exact)
    observed_difference_bound = abs(float(rounded)-exact) + ((b-a)+(d-c))/2
    return rounded, observed_difference_bound


def foot_sphere_contact_lower_bound(surface_heights, foot_centers_z, radii):
    """At this root height at least one foot's bottom point touches the graph.

    First contact can occur higher, at a tangent point away from the vertical
    projection or at another collider; the native search still tests all geoms.
    """
    h, z, r = (np.asarray(v,dtype=np.float64) for v in (surface_heights,foot_centers_z,radii))
    require(h.shape==z.shape==r.shape==(4,) and np.isfinite([h,z,r]).all() and (r>0).all(),
            'Invalid certified sphere-bottom witness')
    return float(max(h + r - z))


def native_prequantized_grid(surface, model, entry, author_cfg):
    """Reproduce the frozen authoring's unrounded grid; seal against native data."""
    hid = int(model.geom_dataid[surface.gid])
    nr, nc = surface.height.shape
    step = author_cfg.vertical_scale
    patch = author_cfg.size[0]
    require(nr == nc and nr == int(patch/author_cfg.horizontal_scale) and
            author_cfg.border_width == 0 and author_cfg.size[0] == author_cfg.size[1] and
            author_cfg.inverted == (entry['sign'] < 0), 'Not the sealed square-pyramid recipe')
    center = nr//2
    ramp = (center - abs(center-np.arange(nr)))/center
    height_max = int(entry['sign'] * author_cfg.slope_range[0] * (patch / 2) / step)
    raw = height_max * ramp[:, None] * ramp[None, :]
    pf = center-int(author_cfg.platform_width/author_cfg.horizontal_scale/2)
    cap = raw[pf,pf]
    raw = np.clip(raw, min(0,cap), max(0,cap))
    quantized = np.rint(raw)
    span = quantized.max()-quantized.min()
    offset = int(model.hfield_adr[hid])
    found = model.hfield_data[offset:offset+nr*nc].reshape(nr,nc)
    expected = ((quantized-quantized.min())/span).astype(found.dtype)
    require(span > 0 and np.array_equal(expected,found) and
            float(span*step) == model.hfield_size[hid,2],
            f'Pre-quantized derivation disagrees with native bytes for {entry["name"]}')
    return raw*step, step


class StaticWorld:
    def __init__(self, mj, model, bounds, nominal, root, robot, feet_z, foot_radii,
                 resolution, contact_capacity, constraint_capacity):
        self.mj = mj
        self.model = model
        self.data = mj.MjData(model)
        self.bounds = bounds
        self.nominal = nominal
        self.root = root
        self.robot = set(robot)
        self.feet_z = feet_z
        self.foot_radii = foot_radii
        self.resolution = resolution
        self.contact_capacity = contact_capacity
        self.constraint_capacity = constraint_capacity
        self.probes = 0
        self.peak_contacts = 0
        self.peak_constraints = 0

    def probe(self, xyz, gid):
        self.data.qpos[:] = self.nominal
        self.data.qpos[self.root:self.root+3] = xyz
        self.mj.mj_fwdPosition(self.model,self.data)
        self.probes += 1
        self.peak_contacts = max(self.peak_contacts, self.data.ncon)
        self.peak_constraints = max(self.peak_constraints, self.data.nefc)
        require(self.data.ncon < self.contact_capacity and self.data.nefc < self.constraint_capacity and
                not np.any(self.data.warning.number),
                f'Native static warning or capacity failure: pose={list(xyz)} field_gid={gid} '
                f'ncon={self.data.ncon}/{self.contact_capacity} nefc={self.data.nefc}/{self.constraint_capacity} '
                f'warnings={self.data.warning.number.tolist()}')
        contacts = []
        for c in self.data.contact[:self.data.ncon]:
            a,b = (int(i) for i in c.geom)
            one_robot = (a in self.robot) != (b in self.robot)
            if not one_robot:
                continue
            target, foot = (b,a) if a in self.robot else (a,b)
            require(target == gid and math.isfinite(c.dist), 'Unexpected or invalid static contact')
            contacts.append((foot,float(c.dist)))
        return contacts

    def threshold(self, surface, xy, height_step, surface_heights):
        low_xyz, high_xyz = self.bounds
        corners = np.array([xy+low_xyz[:2],xy+high_xyz[:2]])
        uv = (corners-surface.corner)/surface.spacing
        ij0 = np.floor(uv[0]).astype(int)
        ij1 = np.ceil(uv[1]).astype(int)
        require((ij0>=0).all() and ij1[0]<surface.height.shape[1] and
                ij1[1]<surface.height.shape[0], 'Collision footprint leaves the assigned heightfield')
        local = surface.height[ij0[1]:ij1[1]+1,ij0[0]:ij1[0]+1]
        zlo = foot_sphere_contact_lower_bound(surface_heights,self.feet_z,self.foot_radii) - self.resolution
        zhi = local.max() - low_xyz[2] + height_step
        return contact_bracket(lambda z: any(d <= 0 for _,d in self.probe([*xy,z],surface.gid)),
                               zlo,zhi,self.resolution)


def collect(helper, parent, plan):
    import mujoco as mj
    from mjlab.scene import Scene
    from mjlab.terrains import HfPyramidSlopedTerrainCfg
    from scripts.run_lp_acrl_cycle import validate_runtime_provenance
    from src.benchmarks.blind_loco.runner import array_sha, compiled_physics_sha
    from src.benchmarks.him_tracking.protocol import command_sha, conditions, terrain_bank, test_plan, PATCH_SIZE
    from src.benchmarks.him_tracking.terrains import make_environment_cfg, spawn_offsets
    from src.terrain_initial_states import geom_bounds

    base = Path(parent['server_base'])
    bank = terrain_bank('slopes')
    nominal_conditions = {c.name:c for c in conditions(('slopes',))}
    all_layouts = []
    lattice_spacings, rel_y, lateral_bounds = set(), [], []
    for seed, expected in parent['eval_manifests'].items():
        seed = int(seed)
        folder,manifest = helper.read_eval(seed,base,expected)
        validate_runtime_provenance(read(folder/'runtime.json'))
        require(manifest['checkpoint']['sha256']==parent['checkpoint_sha256'] and
                manifest['checkpoint']['path']==parent['checkpoint'] and
                manifest['protocol']['seed']==seed and manifest['protocol']['trials_per_test']==1 and
                manifest['protocol']['tests_per_condition']==parent['tests_per_condition'] and
                manifest['protocol']['terrain_bank']['slopes']==list(bank), 'Frozen eval identity differs')
        cfg=make_environment_cfg(bank,manifest['batch_size'],manifest['checkpoint']['history_length'],seed)
        scene=Scene(cfg.scene,device='cpu')
        model=scene.compile()
        cfg.sim.mujoco.apply(model)
        physics=compiled_physics_sha(model)
        require(physics==manifest['compiled_physics']['slopes'], 'Rebuilt frozen slope model differs')
        data=mj.MjData(model)
        mj.mj_kinematics(model,data)
        mj.mj_comPos(model,data)
        gids=[i for i in range(model.ngeom) if model.geom_type[i]==mj.mjtGeom.mjGEOM_HFIELD
              and model.geom_bodyid[i]==model.body('terrain').id]
        origins=scene.terrain.terrain_origins[0].numpy()
        require(len(gids)==len(bank)==8 and
                np.allclose(data.geom_xpos[gids,:2],origins[:,:2],rtol=0,atol=1e-6), 'Bad native slope columns')
        targets={i:helper.NativeSurface(model,data,gid) for i,gid in enumerate(gids)
                 if bank[i]['level'] in plan['grades']}
        raws={}
        for i,s in targets.items():
            angle=bank[i]['slope_degrees']
            g=math.tan(math.radians(angle))
            author=HfPyramidSlopedTerrainCfg(size=(PATCH_SIZE,PATCH_SIZE),platform_width=3.,
                     slope_range=(g,g),inverted=bank[i]['sign']<0)
            raws[i] = native_prequantized_grid(s,model,bank[i],author)
            lattice_spacings.add(float(s.spacing[1]))
        nominal = model.key('init_state').qpos.astype(np.float32)
        f,=np.flatnonzero(model.jnt_type==mj.mjtJoint.mjJNT_FREE)
        free = int(model.jnt_qposadr[f])
        carrier = int(model.jnt_bodyid[f])
        roots = {carrier}
        for i,parent_id in enumerate(model.body_parentid):
            if i != parent_id and parent_id in roots:
                roots.add(i)
        robots = np.flatnonzero(np.isin(model.geom_bodyid,list(roots)) &
                                ((model.geom_contype | model.geom_conaffinity)!=0))
        require(len(robots)>0 and np.array_equal(nominal[free:free+3],
                    np.asarray(cfg.scene.entities['robot'].init_state.pos,dtype=np.float32)), 'Bad robot reset identity')
        data.qpos[:]=nominal
        mj.mj_kinematics(model,data)
        low,high=geom_bounds(model,data,robots)
        bounds=(low.min(0)-nominal[free:free+3], high.max(0)-nominal[free:free+3])
        lateral_bounds.append((float(bounds[0][1]),float(bounds[1][1])))
        feet=helper.nominal_feet(model)
        foot_ids=[model.geom(f'robot/{leg}_foot_collision').id for leg in helper.LEGS]
        require(set(foot_ids)<=set(robots) and (model.geom_type[foot_ids]==mj.mjtGeom.mjGEOM_SPHERE).all(),
                'First-contact lower bound requires the four original collidable spheres')
        v0=np.zeros(model.nv,dtype=np.float32)
        world=StaticWorld(mj,model,bounds,nominal,free,robots,feet[:,2],model.geom_size[foot_ids,0],
                          plan['height_search_resolution_m'],cfg.sim.nconmax,cfg.sim.njmax)
        worlds=[]
        with closing(sqlite3.connect((folder/'trials.sqlite').as_uri()+'?mode=ro&immutable=1',uri=True)) as db:
            db.row_factory=sqlite3.Row
            for condition in plan['cases']:
                c=nominal_conditions[condition]
                cmds,jitters,levels,types=test_plan(c,parent['tests_per_condition'],0,seed)
                offsets=spawn_offsets(bank,types,jitters)
                xyzs=nominal[free:free+3]+(origins[types]+offsets)
                trials=db.execute('SELECT * FROM trials WHERE condition=? ORDER BY repeat,test',(condition,)).fetchall()
                require(len(trials)==len(cmds), 'Missing archived cases')
                for i,r in enumerate(trials):
                    if int(levels[i]) not in plan['grades']:
                        continue
                    typ=int(types[i]); s=targets[typ]; p=xyzs[i].copy()
                    q=nominal.copy(); q[free:free+3]=p
                    require((r['test'],r['repeat'],r['level'],r['terrain'],r['command_sha'],r['initial_sha'])==
                            (i,0,int(levels[i]),bank[typ]['name'],command_sha(cmds[i]),array_sha(q,v0)),
                            f'Archived baseline {seed}/{condition}/{i} is not exact')
                    worlds.append((condition,typ,p,cmds[i],dict(r)))
                    rel_y.append(float(p[1])-s.seam_xy[1])
        require(len(worlds)==plan['base_trials_per_layout'],'Incomplete frozen grade set')
        all_layouts.append((seed,physics,world,targets,raws,feet[:,:2],v0,worlds))
    spacing,=lattice_spacings
    y_bounds=(min(-plan['spawn_footprint_half_width_m'],*(s[0] for s in lateral_bounds)),
              max(plan['spawn_footprint_half_width_m'],*(s[1] for s in lateral_bounds)))
    cells=integer_shift_cells(rel_y,y_bounds,spacing)
    return all_layouts, bank, cells, spacing, y_bounds


def compare(helper, parent, plan, output):
    from src.benchmarks.blind_loco.runner import array_sha
    t0=time.perf_counter()
    layouts,bank,cells,spacing,y_bounds=collect(helper,parent,plan)
    counts=Counter()
    issues=Counter()
    errors=[]
    details={}
    dest=output/'paired_reset_controls.jsonl'
    with dest.open('x',encoding='utf-8') as stream:
        for seed,physics,world,targets,raws,feet,v0,trials in layouts:
            for condition,typ,root,cmd,r in trials:
                surface,entry=targets[typ],bank[typ]
                macro,height_step=raws[typ]
                controls={}
                reference_contact=None
                input_key=f'{seed}/{condition}/{r["test"]}'
                for side, label in ((0,'original'),(-1,'negative_side'),(1,'positive_side')):
                    xyz=root.copy()
                    if side:
                        xyz[1]=np.float32(float(root[1])+side*cells*spacing)
                    xy=xyz[:2].astype(float)
                    distance_to_seam=float(xy[1]-surface.seam_xy[1])
                    clear_seam = (distance_to_seam+y_bounds[0] if side>0 else
                                 -(distance_to_seam+y_bounds[1])) if side else None
                    feet_xy=xy+feet
                    foot=surface.sample(feet_xy,entry['sign'])
                    uv=(feet_xy-surface.corner)/surface.spacing
                    _,g0,_,_=helper.triangles(macro,uv,surface.spacing)
                    ok=[]
                    b=world.threshold(surface,xy,height_step,foot['foot_surface_height_m'])
                    if not side:
                        reference_contact=b
                        z_change_bound=0.
                        if not foot['both_left_right_pairs_on_opposite_facets']:
                            ok.append('original_not_opposed')
                    else:
                        xyz[2],z_change_bound=clear_matched_root_z(root[2],reference_contact,b)
                        if clear_seam<=0 or foot['any_opposite_facets']:
                            ok.append('control_not_one_sided')
                    if foot['ambiguous_foot_gradients']:
                        ok.append('nonunique_projected_normal')
                    else:
                        actual=np.asarray(foot['foot_surface_gradient'])
                        if not np.array_equal(np.sign(actual),np.sign(g0)):
                            ok.append('native_macro_gradient_sign_differs')
                        # Each generator vertex is rounded by <= one half step;
                        # triangle slopes use adjacent vertex differences.
                        vf=np.finfo(np.float32).eps * float(np.ptp(surface.height))
                        if (np.abs(actual-g0)>(height_step+vf)/surface.spacing).any():
                            ok.append('not_explained_by_height_quantization')
                    hits=world.probe(xyz.astype(float),surface.gid)
                    if float(xyz[2]) <= b[1] or any(d<=0 for _,d in hits):
                        ok.append('nominal_reset_not_above_contact_bracket')
                    q=world.nominal.copy()
                    q[world.root:world.root+3]=xyz
                    assigned=array_sha(q,v0)
                    require(xyz[0]==root[0] and (side or assigned==r['initial_sha']), 'Control changed frozen inputs')
                    counts[label]+=1
                    counts[f'{label}_clean']+=not ok
                    issues.update(ok)
                    if ok:
                        errors.append({'id':input_key,'arm':label,'issues':ok})
                    controls[label]={'root_xyz_m':xyz.tolist(),'reset_state_sha256':assigned,
                       'contact_threshold_bracket_m':list(b),'nominal_vertical_gap_m':float(xyz[2])-sum(b)/2,
                       'difference_from_original_gap_upper_bound_m':z_change_bound,
                       'unilateral_lateral_footprint_clearance_m':clear_seam,
                       'static_contacts':hits,'prequantized_foot_surface_gradient':g0.tolist(),
                       'checks_failed':ok,**foot}
                stream.write(json.dumps({'seed':seed,'condition':condition,'level':r['level'],
                     'sign':entry['sign'],'terrain':entry['name'],'test':r['test'],'repeat':r['repeat'],
                     'command':cmd.tolist(),'command_sha256':r['command_sha'],
                     'initial_archive_sha256':r['initial_sha'],'archive_failure':r['failure'],
                     'archive_samples':r['samples'],'archive_survival':r['survival'],
                     'archive_linear_error_m_s':r['linear_error'],'arms':controls},allow_nan=False)+'\n')
            details[str(seed)]={'compiled_slope_physics_sha256':physics,'native_static_probes':world.probes,
                'native_peak_contacts':world.peak_contacts,
                'native_peak_constraints':world.peak_constraints,
                'surfaces':{bank[i]['name']:s.evidence() for i,s in targets.items()}}
    require(counts['original']==counts['negative_side']==counts['positive_side']==
            len(layouts)*plan['base_trials_per_layout'], 'Incomplete matched controls')
    return {'schema':'him-slope-reset-static-controls-result-v1','finalized_utc':datetime.now(timezone.utc).isoformat(),
            'native_geometry_and_static_clearance_pass':not issues,'counts':dict(counts),
            'failures':dict(issues),'bad_rows':errors,'common_translation_cells':cells,
            'mesh_lateral_spacing_m':spacing, 'common_translation_m':cells*spacing,
            'covered_lateral_bounds_m':list(y_bounds),'layout_receipts':details,
            'raw_pairs_sha256':sha(dest),'elapsed_cpu_walltime_s':time.perf_counter()-t0,
            'role':'ordinary-slope matched start-location diagnostic only',
            'policy_rollouts':0,'gpu_used':False,'formal_score_changed':False}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--plan-sha256',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and sha(args.plan)==args.plan_sha256,
            'CPU isolation or plan identity differs')
    plan=read(args.plan)
    here=Path(__file__).resolve().parent
    parent_path=here/'parent_footprint_plan.json'
    helper_path=here/'audit_him_footprint_geometry.py'
    require(sha(__file__)==plan['audit_sha256'] and sha(parent_path)==plan['parent_plan_sha256'] and
            sha(helper_path)==plan['helper_sha256'], 'Frozen audit source or input differs')
    parent=read(parent_path)
    require(sha(plan['parent_result'])==plan['parent_result_sha256'] and
            plan['helper_sha256']==parent['audit_sha256'], 'Prior verified geometry diverged')
    base,root=Path(parent['server_base']),Path(parent['root'])
    require(root.name=='4.1' and not any((d/m).exists() for d in (base,base/'event_driven_wait')
        for m in ('MANUAL_GOAL_HOLD','PAUSE','STOP')), 'Unexpected source release or explicit hold')
    for name,h in parent['immutable'].items():
        require(sha(name)==h,'Frozen input differs: '+name)
    frozen=read(base/'diagnosis_4_1_tracking_repeatability/plan.json')
    for name,h in frozen['source_hashes'].items():
        require(sha(root/name)==h,'Frozen source differs: '+name)
    os.chdir(root)
    sys.path.insert(0,str(root))
    from scripts.run_lp_acrl_cycle import validate_runtime_provenance,validate_selected_runtime
    from src.experiment_control.server_runtime import require_server_workspace
    from src.mujoco_warp_runtime import configure_runtime,verify_runtime
    require_server_workspace(root)
    config=root/'mujoco_warp.runtime.local.json'
    validate_selected_runtime(config)
    configure_runtime(config)
    runtime=verify_runtime(config)
    validate_runtime_provenance(runtime)
    import mjlab
    import mujoco
    import torch
    core=Path(mujoco.__file__).resolve().parent/'libmujoco.so.3.11.0'
    recipe=Path(mjlab.__file__).resolve().parent/'terrains/heightfield_terrains.py'
    require(mujoco.mj_versionString()=='3.11.0' and sha(core)==parent['core_sha256'] and
            sha(recipe)==parent['installed_slope_author_sha256'], 'Native geometry source fingerprint differs')
    spec=importlib.util.spec_from_file_location('frozen_footprint_audit',helper_path)
    helper=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    args.output.mkdir(exist_ok=False)
    result=compare(helper,parent,plan,args.output)
    require(not torch.cuda.is_initialized(),'CUDA unexpectedly initialized')
    result.update(plan_sha256=args.plan_sha256,source_files_verified=len(frozen['source_hashes']),
                  installed_slope_author_sha256=sha(recipe),core_sha256=sha(core),runtime=runtime)
    with (args.output/'result.json').open('x',encoding='utf-8') as f:
        json.dump(result,f,indent=2,allow_nan=False)


if __name__=='__main__':
    main()
