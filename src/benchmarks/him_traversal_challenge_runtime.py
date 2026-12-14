"""Matched geometry and inference-only collection for the random-approach challenge."""
from pathlib import Path

import mujoco
import numpy as np
import torch

from src.benchmarks import him_traversal as base, him_traversal_challenge as protocol
from src.benchmarks.him_traversal_runtime import RouteTerrain, place_compiled_template_at_approach


def _place_compiled_template(spec):
    place_compiled_template_at_approach(spec)
    # An even number of terrain columns: start in the lower of the two middle lanes.
    spec.body('robot/base_link').pos[1] -= base.PATCH_SIZE[1]/2


def make_cfg(seed, history):
    from mjlab.sensor import ContactMatch, ContactSensorCfg
    from src.benchmarks.blind_loco.environment import make_environment_cfg

    routes = protocol.routes()
    cfg = make_environment_cfg((), len(base.SPEEDS)*base.TRIALS_PER_CASE, history, seed)
    gen = cfg.scene.terrain.terrain_generator
    gen.size = base.PATCH_SIZE
    gen.sub_terrains = {r.name: RouteTerrain(route=r, evaluation_seed=seed, size=gen.size) for r in routes}
    cfg.scene.spec_fn = _place_compiled_template
    terrain = ContactMatch(mode='body', pattern='terrain')
    cfg.scene.sensors = (
        ContactSensorCfg(name='foot_support', primary=ContactMatch(mode='geom', entity='robot',
                         pattern=tuple(f'{leg}_foot_collision' for leg in ('FR','FL','RR','RL'))),
                         secondary=terrain, fields=('found','force','pos','normal'), reduce='maxforce',
                         num_slots=protocol.MAX_CONTACTS_PER_FOOT),
        ContactSensorCfg(name='upper_contact', primary=ContactMatch(mode='geom', entity='robot',
                         pattern=('base[123]_collision','.*_hip_collision','.*_thigh_collision')),
                         secondary=terrain, fields=('found','force'), reduce='maxforce', num_slots=1,
                         history_length=cfg.decimation),
    )
    if cfg.auto_reset or cfg.observations['actor'].history_length != history:
        raise RuntimeError('Challenge requires the exact blind history and no auto-reset')
    return cfg


def summarize_contacts(route, origins, found, force, pos, normal):
    """Select the furthest *qualified* support; a capped contact list is invalid."""
    load = force[...,0].abs()
    local = pos - origins[:,None,:]
    invalid = (~torch.isfinite(found).all(1) | (found < 0).any(1) | (found > protocol.MAX_CONTACTS_PER_FOOT).any(1)
               | (~torch.isfinite(torch.cat((force,pos,normal), dim=-1)).all(2) & (found > 0)).any(1))
    loaded = (found > 0) & (load > base.CONTACT_N) & (normal[...,2] < -protocol.MIN_UPWARD_NORMAL)
    pit = ((loaded & (local[...,2] < -base.LANDING_HEIGHT_TOL_M)).any(1) if route.kind=='gap'
           else torch.zeros_like(invalid))
    qualified = loaded & protocol.destination_support(route, local[...,0], local[...,1], local[...,2])
    present = qualified.any(1)
    order = torch.where(qualified, local[...,0], -torch.inf).argmax(1)
    rows = torch.arange(len(found),device=found.device)
    return (present, torch.where(present[:,None], local[rows,order], 0.),
            torch.where(present, load[rows,order], 0.), pit, invalid)


def _upper_contacts_are_absent(model, data):
    suffixes = ('base1_collision','base2_collision','base3_collision','_hip_collision','_thigh_collision')
    return not any(any(model.geom(g).name.startswith('robot/') and model.geom(g).name.endswith(suffixes)
                       for g in contact.geom) for contact in data.contact)


def _static_contact_probe(model, qpos, qadr, route, origin, foot_name, ray_x):
    """Read the actual compiled contact sensor with the robot posed above a surface."""
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    data.qpos[qadr:qadr+3] += origin
    mujoco.mj_kinematics(model,data)
    foot = model.geom(f'robot/{foot_name}')
    elevation = route.destination_height if ray_x > route.gates[0] else 0.
    center = origin + np.array([ray_x,0.,elevation+float(foot.size[0])-.001])
    data.qpos[qadr:qadr+3] += center - data.geom_xpos[foot.id]
    mujoco.mj_forward(model,data)
    names = ('found','force','pos','normal')
    fields = [data.sensor(f'foot_support_{foot_name}_{field}').data.copy() for field in names]
    found,force,pos,normal = [torch.from_numpy(f.reshape(1,-1) if i == 0 else f.reshape(1,-1,3))
                              for i,f in enumerate(fields)]
    has,where,load,pit,invalid = summarize_contacts(route,torch.from_numpy(origin[None]),found,force,pos,normal)
    valid_native = (found[0] > 0) & (force[0,:,0].abs() > base.CONTACT_N) & (normal[0,:,2] < -.99)
    if not bool(valid_native.any()) or bool(invalid.item()) or bool(pit.item()):
        raise ValueError(f'Invalid measured contact fixture on {route.name}')
    if bool(has.item()) != (ray_x > route.gates[0]):
        raise ValueError(f'Compiled contact classification differs on {route.name}')
    i=int(torch.nonzero(valid_native)[0,0]); native_load=float(force[0,i,0].abs())
    return {'qualifies':bool(has.item()),'max_slots_reported':int(found.max()),
            'position_local_m':(pos[0,i].numpy()-origin).tolist(),
            'normal_z':float(normal[0,i,2]),'force_n':native_load}


def verify_scene(seed, history):
    """CPU only: check exact assembled geometry, every planned reset, and real sensor samples."""
    from mjlab.scene import Scene
    from src.benchmarks.blind_loco.runner import array_sha, compiled_physics_sha

    cfg=make_cfg(seed,history)
    scene=Scene(cfg.scene,device='cpu'); model=scene.compile()
    cfg.sim.mujoco.apply(model)
    if np.count_nonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE) != 1:
        raise ValueError('Expected one Go2 free body')
    qadr=int(model.jnt_qposadr[model.jnt_type == mujoco.mjtJoint.mjJNT_FREE][0])
    key=model.key('init_state').qpos.copy()
    origins=scene.terrain.terrain_origins[0].numpy().astype(np.float64)
    routes=protocol.routes()
    if origins.shape != (len(routes),3) or not np.allclose(model.qpos0[qadr:qadr+2],
            origins[len(routes)//2-1,:2], rtol=0, atol=1e-6):
        raise ValueError('Compiled template is not on the designated approach')
    # Reject any world/other-object geoms; routes are the only outside surfaces.
    terrain_ids=np.flatnonzero(model.geom_bodyid == model.body('terrain').id)
    other_ids=np.flatnonzero(model.geom_bodyid != model.body('terrain').id)
    if not (model.body_rootid[model.geom_bodyid[other_ids]] == model.body('robot/base_link').id).all():
        raise ValueError('Unplanned geometry outside the declared robot and lanes')
    foot_names=scene['foot_support'].primary_names
    if (len(foot_names) != 4 or len(scene['upper_contact'].primary_names) != 11 or
            any(model.geom(f'robot/{name}').type[0] != mujoco.mjtGeom.mjGEOM_SPHERE for name in foot_names)):
        raise ValueError('Compiled contact catalogue differs')
    data=mujoco.MjData(model)
    def solve_checked():
        mujoco.mj_forward(model,data)  # no integration, only static kinematics and contacts
        if not np.isfinite(data.sensordata).all() or not _upper_contacts_are_absent(model,data):
            raise ValueError('Nonfinite sensor or upper body contact at initial pose')
        if data.ncon >= cfg.sim.nconmax or data.nefc >= cfg.sim.njmax:
            raise ValueError('The unchanged contact or constraint capacity is insufficient')
        return np.array([data.ncon,data.nefc], dtype=int)
    template=solve_checked()
    geom_positions=data.geom_xpos.copy(); geom_rotations=data.geom_xmat.copy()
    reset_counts=np.zeros(2,dtype=int)
    layout=protocol.trial_layout(seed)
    distances=base.APPROACH_M-layout[:,0].astype(np.float64)
    lo,hi=protocol.APPROACH_RANGE_M
    bins=np.floor((distances-lo)/(hi-lo)*len(layout))
    if (not np.array_equal(np.sort(bins),np.arange(base.TRIALS_PER_CASE)) or
            not ((distances>lo)&(distances<hi)).all() or (abs(layout[:,1])>protocol.SPAWN_HALF_WIDTH_M).any()):
        raise ValueError('Random approach population differs from the planned strata')
    geometry={}; probes={}; seen=0
    for route,origin in zip(routes,origins):
        center=geom_positions[terrain_ids]-origin
        inside=abs(center[:,1]) < base.HALF_WIDTH
        ids=terrain_ids[inside][np.argsort(center[inside,0])]
        box=geom_positions[ids]-origin
        radii=model.geom_size[ids]
        profile=np.column_stack((box[:,0]-radii[:,0],box[:,0]+radii[:,0],box[:,2]+radii[:,2]))
        if (len(ids)!=len(base.box_profile(route)) or
            not np.allclose(profile,base.box_profile(route),rtol=0,atol=2e-6) or
            not np.allclose(radii[:,1],base.PATCH_SIZE[1]/2,rtol=0,atol=2e-6) or
            not np.allclose(geom_rotations[ids],np.eye(3).reshape(1,9),rtol=0,atol=1e-7) or
            not (model.geom_type[ids]==mujoco.mjtGeom.mjGEOM_BOX).all()):
            raise ValueError(f'Realized obstacle geometry differs on {route.name}')
        geometry[route.name]={'origin_m':origin.tolist(),'profile_m':profile.tolist(),'geom_names':[model.geom(i).name for i in ids]}
        seen+=len(ids)
        for dx,dy in layout:
            data.qpos[:]=key
            data.qpos[qadr:qadr+3] += origin+np.array([dx,dy,0.])
            if not np.allclose(data.qpos[qadr:qadr+2]-origin[:2],(dx,dy),rtol=0,atol=1e-7):
                raise ValueError('Planned initial local offsets were not applied')
            data.qvel[:]=0.
            data.qacc_warmstart[:]=0.
            reset_counts=np.maximum(reset_counts,solve_checked())
        probes[route.name]={
            'near':_static_contact_probe(model,key,qadr,route,origin,foot_names[0],.5),
            'far':_static_contact_probe(model,key,qadr,route,origin,foot_names[0],route.gates[0]+.60),
        }
    if seen!=len(terrain_ids):
        raise ValueError('Unaccounted terrain geometry')
    return {'geometry':geometry,'compiled_physics_sha256':compiled_physics_sha(model),
            'checked_unique_resets':len(layout)*len(routes),'layout_sha256':array_sha(layout),
            'distance_range_observed_m':[float(distances.min()),float(distances.max())],
            'template_ncon_nefc':template.tolist(),'max_reset_ncon_nefc':reset_counts.tolist(),
            'unchanged_nconmax_njmax':[cfg.sim.nconmax,cfg.sim.njmax],
            'static_native_contact_probes':probes}


@torch.inference_mode()
def evaluate_route(env, actor, route, seed, clip_actions, output: Path, physics_sha):
    """Collect each seeded logical episode once; a reset never contributes to a score."""
    from tensordict import TensorDict
    from src.benchmarks.blind_loco.environment import validate_observation
    from src.benchmarks.blind_loco.runner import array_sha
    from src.experiment_control.server_runtime import SERVER_REPOSITORY, require_supervised_job
    from src.nan_diagnostics import TrainingNanGuard

    root=Path(__file__).resolve().parents[2]
    ledger=SERVER_REPOSITORY/'artifacts/experiment/blind_locomotion_v2/2026-11-10/gpu_ledger.json'
    scope=require_supervised_job(ledger,output.parent.name,root=root,required_files=(
        'src/benchmarks/him_traversal_challenge.py','src/benchmarks/him_traversal_challenge_runtime.py',
        'src/nan_diagnostics.py','mujoco_warp.runtime.local.json'))
    if output.resolve()!=Path(scope['campaign'])/output.parent.name/route.name:
        raise ValueError('Cannot collect outside the supervised campaign')
    guard=env.sim.nan_guard
    if not isinstance(guard,TrainingNanGuard) or not env.cfg.sim.nan_guard.enabled or not hasattr(env.sim.wp_data,'overflow'):
        raise RuntimeError('Detailed numerical diagnostics and native capacity counters are required')
    n,device=env.num_envs,env.device
    ncase=base.TRIALS_PER_CASE
    if n != ncase*len(base.SPEEDS) or env.step_dt!=base.STEP_DT or env.cfg.auto_reset:
        raise ValueError('Actual world population, timestep, or reset semantics differ')
    tmax=base.SETTLE_STEPS+base.ACTIVE_STEPS
    trials=np.tile(protocol.trial_layout(seed),(len(base.SPEEDS),1))
    col=protocol.routes().index(route)
    command=env.command_manager.get_term('twist')
    command.schedule=torch.zeros((n,tmax+1,3),device=device)
    for i,speed in enumerate(base.SPEEDS):
        command.schedule[i*ncase:(i+1)*ncase,base.SETTLE_STEPS:,0]=speed
    command.active.fill_(True)
    terrain=env.scene.terrain
    terrain.terrain_types.fill_(col); terrain.terrain_levels.zero_()
    terrain.env_origins[:]=terrain.terrain_origins[0,col]
    offsets=np.column_stack((trials,np.zeros(n,dtype=np.float32)))
    env.benchmark_initial_offsets=torch.as_tensor(offsets,device=device)
    env.benchmark_initial_pitch=torch.zeros(n,device=device)
    values,_=env.reset(seed=seed)
    obs=TensorDict(values,batch_size=[n]); validate_observation(obs,actor.history_length)
    robot=env.scene['robot']; foot=env.scene['foot_support']; upper=env.scene['upper_contact']
    if len(foot.primary_names)!=4 or len(upper.primary_names)!=11:
        raise RuntimeError('Compiled contact catalogue differs')
    initial_qpos=env.sim.data.qpos.cpu().numpy().copy()
    initial_qvel=env.sim.data.qvel.cpu().numpy().copy()
    initial_xy=(robot.data.root_link_pos_w-terrain.env_origins)[:,:2].cpu().numpy()
    if not np.allclose(initial_xy,trials,rtol=0,atol=2e-6) or not all(np.isfinite(a).all() for a in (initial_qpos,initial_qvel)):
        raise ValueError('Realized episode resets do not match the planned positions')
    schedule=command.schedule.cpu().numpy().copy()
    trace=torch.zeros((tmax,n,len(base.TRACE_FIELDS)),device=device)
    active=torch.ones(n,dtype=torch.bool,device=device)
    count=torch.zeros(n,dtype=torch.int64,device=device)
    scored_x=torch.zeros(n,device=device)
    progress=protocol.Progress(torch.zeros_like(active), torch.zeros_like(count), torch.zeros_like(active))
    for k in range(tmax):
        if k in (0,base.SETTLE_STEPS):
            if not torch.equal(obs['actor'][active,-1,6:9],command.schedule[active,k]):
                raise RuntimeError('Blind history did not receive exactly the declared command')
        if k==base.SETTLE_STEPS:
            scored_x.copy_(torch.where(active,robot.data.root_link_pos_w[:,0]-terrain.env_origins[:,0],0.))
        action=actor(obs)
        if not bool(torch.isfinite(action[active]).all()):
            np.savez_compressed(output/'nonfinite_policy.npz',step=k,ids=active.nonzero().cpu().numpy(),
                                action=action[active].cpu().numpy(),actor_obs=obs['actor'][active].cpu().numpy())
            raise FloatingPointError('Nonfinite policy action; current inputs retained')
        if clip_actions is not None:
            action=action.clamp(-clip_actions,clip_actions)
        values,_,terminated,timeout,_=env.step(torch.where(active[:,None],action,0.))
        obs=TensorDict(values,batch_size=[n])
        root=robot.data.root_link_pos_w-terrain.env_origins
        upright=-robot.data.projected_gravity_b[:,2]
        upper_data=upper.data
        body_force=torch.maximum(torch.linalg.vector_norm(upper_data.force,dim=-1).amax(1),
                                 torch.linalg.vector_norm(upper_data.force_history,dim=-1).amax((1,2)))
        contact=foot.data
        has,pos,load,pit,invalid=summarize_contacts(route,terrain.env_origins,contact.found,contact.force,contact.pos,contact.normal)
        frame=torch.column_stack((root,upright,body_force,has,pos,load,pit,terminated|timeout))
        finite=(torch.isfinite(frame).all(1)&torch.isfinite(env.sim.data.qpos).all(1)&
                torch.isfinite(env.sim.data.qvel).all(1)&torch.isfinite(obs['actor']).flatten(1).all(1))
        overflow=env.sim.data.overflow | guard._overflow_seen
        bad=active & (~finite | invalid | (overflow!=0))
        if bool(bad.any()):
            np.savez_compressed(output/'invalid_route_state.npz',step=k,ids=bad.nonzero().cpu().numpy(),
                                qpos=env.sim.data.qpos[bad].cpu().numpy(),qvel=env.sim.data.qvel[bad].cpu().numpy(),
                                found=contact.found[bad].cpu().numpy(),force=contact.force[bad].cpu().numpy(),
                                pos=contact.pos[bad].cpu().numpy(),normal=contact.normal[bad].cpu().numpy(),
                                overflow=overflow[bad].cpu().numpy(),trace=trace[:k,bad].cpu().numpy())
            raise FloatingPointError('Invalid route state or contact overflow; do not score or retry')
        trace[k]=torch.where(active[:,None],frame,0.)
        count+=active
        progress,_,terminal,_=protocol.advance(route,progress,frame,k,scored_x)
        ended=active & terminal
        active &= ~ended
        command.active.copy_(active)
        if not bool(active.any()):
            break
        ids=ended.nonzero(as_tuple=True)[0]
        if ids.numel():
            values,_=env.reset(env_ids=ids)
            obs=TensorDict(values,batch_size=[n])
    archive=trace[:k+1].cpu().numpy(); steps=count.cpu().numpy(); onset=scored_x.cpu().numpy()
    np.savez_compressed(output/'trace.npz',trace=archive,steps=steps,onset_x=onset,
                        initial_qpos=initial_qpos,initial_qvel=initial_qvel,schedule=schedule)
    rows=protocol.score_batch(route,archive,steps,onset)
    for i,row in enumerate(rows):
        case=base.case_id(route,base.SPEEDS[i//ncase]); trial=i%ncase
        init_hash=array_sha(initial_qpos[i],initial_qvel[i]); command_hash=array_sha(schedule[i])
        row.update(case=case,test=trial,evaluation_seed=seed,initial_sha256=init_hash,schedule_sha256=command_hash,
                   trial_key=protocol.trial_key(route,seed,case,trial,init_hash,command_hash,physics_sha))
    return rows
