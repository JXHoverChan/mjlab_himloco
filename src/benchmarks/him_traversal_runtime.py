"""Geometry and sandboxed inference for the frozen traversal protocol."""
from dataclasses import dataclass
import math
from pathlib import Path

import mujoco
import numpy as np
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput

from src.benchmarks import him_traversal as p
from src.benchmarks.blind_loco.protocol import stable_seed


@dataclass(kw_only=True)
class RouteTerrain(SubTerrainCfg):
    route: p.Route
    evaluation_seed: int

    def function(self, difficulty, spec, rng):
        del difficulty, rng
        body = spec.body('terrain')
        if tuple(self.size)!=p.PATCH_SIZE:
            raise ValueError('Geometry size differs from the frozen corridor')
        lx,ly=self.size
        geometries=[]
        rgba=(.45,.5,.44,1.)
        if self.route.kind=='rough':
            # A flat 1 m approach followed by a fixed ascending/descending incline.
            # Independent 0.20 m roughness anchors, bilinearly interpolated on a 0.05 m grid.
            # The roughness ramps in over the first 0.20 m of the incline, not the spawn area.
            fine_x = np.linspace(0,lx,round(lx/.05)+1)
            fine_y = np.linspace(0,ly,round(ly/.05)+1)
            anchor_x = np.linspace(0,lx,round(lx/.2)+1)
            anchor_y = np.linspace(0,ly,round(ly/.2)+1)
            gen = np.random.default_rng(stable_seed(p.PROTOCOL,self.evaluation_seed,self.route.name,'height'))
            a = gen.uniform(-self.route.roughness,self.route.roughness,size=(len(anchor_y),len(anchor_x)))
            x_interp = np.array([np.interp(fine_x,anchor_x,v) for v in a])
            noise = np.array([np.interp(fine_y,anchor_y,v) for v in x_interp.T]).T
            ramp = np.maximum(0.,fine_x-p.START_LOCAL_X-1.)
            h = self.route.direction*math.tan(math.radians(self.route.severity))*ramp + noise*np.minimum(1.,ramp/.2)
            low,span = float(h.min()),float(h.max()-h.min())
            field = spec.add_hfield(name=self.route.name,size=[lx/2,ly/2,span,.40], nrow=len(fine_y),ncol=len(fine_x),
                                    userdata=((h-low)/span).astype(np.float32).ravel().tolist())
            geom = body.add_geom(type=mujoco.mjtGeom.mjGEOM_HFIELD,hfieldname=field.name,pos=[lx/2,ly/2,low])
            geometries.append(TerrainGeometry(geom=geom,hfield=field,color=rgba))
        else:
            boxes=p.box_profile(self.route)
            bottom=min(top for _,_,top in boxes)-.30
            for a,b,top in boxes:
                geom=body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX,
                        size=[(b-a)/2,ly/2,(top-bottom)/2],pos=[p.START_LOCAL_X+(a+b)/2,ly/2,(top+bottom)/2])
                geometries.append(TerrainGeometry(geom=geom,color=rgba))
        return TerrainOutput(origin=np.array([p.START_LOCAL_X,ly/2,0.]),geometries=geometries)


def verify_geometry():
    """Compile exact test obstacles and ray-check the realized route; no simulation/physics stepping."""
    result={}
    for seed in p.SEEDS:
        for route in p.routes():
            spec=mujoco.MjSpec()
            spec.worldbody.add_body(name='terrain')
            terrain=RouteTerrain(route=route,evaluation_seed=seed,size=p.PATCH_SIZE)
            origin=terrain.function(0,spec,None).origin
            model=spec.compile()
            data=mujoco.MjData(model)
            # Only static kinematics, to verify the geometry rather than a nominal input dict.
            mujoco.mj_kinematics(model,data)
            mujoco.mj_comPos(model,data)
            down=np.array([0.,0.,-1.]); geom=np.array([-1],dtype=np.int32)
            def elevation(x,y):
                z=12.
                d=mujoco.mj_ray(model,data,origin+np.array([x,y,z]),down,None,1,-1,geom)
                if d < 0 or geom[0]<0:
                    raise RuntimeError(f'No compiled terrain at monitored point: {route.name} {(x,y)}')
                return z-d
            for y in (-p.HALF_WIDTH,0.,p.HALF_WIDTH):
                for x in (-.60,0.,.60):
                    if abs(elevation(x,y))>2e-5:
                        raise RuntimeError(f'Nonflat run-up at {route.name}')
                if route.kind!='rough':
                    for a,b,expected in p.box_profile(route):
                        for x in (a+.005,(a+b)/2,b-.005):
                            if abs(elevation(x,y)-expected)>2e-5:
                                raise RuntimeError(f'Compiled box surface differs: {route.name}')
                else:
                    for x in route.gates:
                        expected=route.direction*math.tan(math.radians(route.severity))*(x-1.)
                        if abs(elevation(x,y)-expected)>route.roughness+2e-5:
                            raise RuntimeError(f'Compiled incline differs: {route.name}')
            # At a vertical boundary there are two one-sided elevations; sample bin
            # centers here and separately verify both interior sides of every box above.
            result[f'{seed}/{route.name}']={'geoms':model.ngeom,'hfields':model.nhfield,
                'centreline_profile':[[float(x),elevation(float(x),0.)] for x in (-.475+np.arange(180)*.05)]}
    return result


def place_compiled_template_at_approach(spec):
    """Place qpos0's free body at the central lane's flat approach.

    MjLab forwards qpos0 on the CPU before the first scripted reset and before
    copying data to Warp. This model pose is distinct from the relative
    EntityCfg init_state used by every actual trial reset.
    """
    body=spec.body('robot/base_link')
    if body is None:
        raise ValueError('Expected the frozen Go2 free body')
    body.pos[0] += p.START_LOCAL_X - p.PATCH_SIZE[0]/2


def verify_scene_initialization():
    from mjlab.scene import Scene
    counts={}
    upper=('base1_collision','base2_collision','base3_collision','_hip_collision','_thigh_collision')
    for seed in p.SEEDS:
        cfg=make_cfg(p.routes(),seed,5)
        scene=Scene(cfg.scene,device='cpu');model=scene.compile()
        cfg.sim.mujoco.apply(model)
        qaddrs=model.jnt_qposadr[model.jnt_type==mujoco.mjtJoint.mjJNT_FREE]
        if len(qaddrs)!=1:
            raise ValueError('Expected a single compiled Go2 free body')
        j=int(qaddrs[0])
        origins=scene.terrain.terrain_origins[0].numpy()
        if not np.allclose(model.qpos0[j:j+2],origins[len(origins)//2,:2],rtol=0,atol=1e-6):
            raise ValueError('Compiled qpos0 is not on the central approach')
        key=model.key('init_state').qpos
        def snapshot(data):
            mujoco.mj_forward(model,data)  # static contact solve only; no simulator step
            if data.ncon>cfg.sim.nconmax or data.nefc>cfg.sim.njmax:
                raise ValueError('Compiled init/reset exceeds the unchanged contact or constraint limits')
            for contact in data.contact:
                pair=[mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,g) or '' for g in contact.geom]
                if any(name.startswith('robot/') and name.endswith(upper) for name in pair):
                    raise ValueError(f'Initial torso/hip/thigh contact in compiled scene: {pair}')
            return [int(data.ncon),int(data.nefc)]
        init=snapshot(mujoco.MjData(model)); planned=[]
        for origin in origins:
            for dx,dy in ((0.,0.),(-.15,-.12),(-.15,.12),(.15,-.12),(.15,.12)):
                data=mujoco.MjData(model);data.qpos[:]=key
                data.qpos[j:j+3]+=origin+np.array([dx,dy,0.])
                planned.append(snapshot(data))
        counts[seed]={'template_qpos0':model.qpos0[j:j+7].tolist(),'template_ncon':init[0],
                      'template_nefc':init[1],'maximum_planned_ncon':max(x[0] for x in planned),
                      'maximum_planned_nefc':max(x[1] for x in planned),'checked_route_resets':len(planned),
                      'nconmax':cfg.sim.nconmax,'njmax':cfg.sim.njmax}
    return counts


def make_cfg(routes, seed, history):
    from mjlab.sensor import ContactMatch, ContactSensorCfg
    from src.benchmarks.blind_loco.environment import make_environment_cfg
    cfg=make_environment_cfg((),len(p.SPEEDS)*p.TRIALS_PER_CASE,history,seed)
    cfg.scene.terrain.terrain_generator.size=p.PATCH_SIZE
    if len(routes)%2!=1:
        raise ValueError('A single row with a central reference lane is required')
    cfg.scene.spec_fn=place_compiled_template_at_approach
    cfg.scene.terrain.terrain_generator.sub_terrains={r.name:RouteTerrain(route=r,evaluation_seed=seed,size=p.PATCH_SIZE)
                                                       for r in routes}
    legs=('FR','FL','RR','RL')
    terrain=ContactMatch(mode='body',pattern='terrain')
    cfg.scene.sensors=(
        ContactSensorCfg(name='foot_support',primary=ContactMatch(mode='geom',entity='robot',
                         pattern=tuple(f'{leg}_foot_collision' for leg in legs)),secondary=terrain,
                         fields=('found','force','pos','normal'),reduce='maxforce',num_slots=2),
        ContactSensorCfg(name='upper_contact',primary=ContactMatch(mode='geom',entity='robot',
                         pattern=('base[123]_collision','.*_hip_collision','.*_thigh_collision')),secondary=terrain,
                         fields=('found','force'),reduce='maxforce',num_slots=1,history_length=cfg.decimation),
    )
    if cfg.auto_reset or cfg.observations['actor'].history_length!=history:
        raise RuntimeError('Each recorded route must be a fresh, no-autoreset blind trial')
    return cfg


def evaluate_route(env, actor, route, terrain_col, seed, clip_actions, output, physics_sha,
                   *, capture_root_quaternion=False):
    import torch
    from tensordict import TensorDict
    from src.benchmarks.blind_loco.environment import validate_observation
    from src.benchmarks.blind_loco.runner import array_sha

    with torch.inference_mode():
        n,device=env.num_envs,env.device
        tmax=p.SETTLE_STEPS+p.ACTIVE_STEPS
        ncase=p.TRIALS_PER_CASE
        if n!=ncase*len(p.SPEEDS):
            raise ValueError('Allocated worlds differ from the fixed experiment population')
        trials=np.tile(p.trial_layout(route,seed),(len(p.SPEEDS),1))
        offset=np.column_stack((trials,np.zeros(n,dtype=np.float32)))
        command=env.command_manager.get_term('twist')
        command.schedule=torch.zeros((n,tmax+1,3),device=device)
        for speed_i,speed in enumerate(p.SPEEDS):
            command.schedule[speed_i*ncase:(speed_i+1)*ncase,p.SETTLE_STEPS:,0]=speed
        command.active.fill_(True)
        terrain=env.scene.terrain
        terrain.terrain_types[:]=terrain_col
        terrain.terrain_levels[:]=0
        terrain.env_origins[:]=terrain.terrain_origins[0,terrain_col]
        env.benchmark_initial_offsets=torch.as_tensor(offset,device=device)
        env.benchmark_initial_pitch=torch.zeros(n,device=device)
        values,_=env.reset(seed=seed)
        obs=TensorDict(values,batch_size=[n]);validate_observation(obs,actor.history_length)
        robot=env.scene['robot']
        foot=env.scene['foot_support'];upper=env.scene['upper_contact']
        if len(foot.primary_names)!=4 or len(upper.primary_names)!=11:
            raise RuntimeError('Compiled contact catalogue is incomplete')
        positions=env.sim.data.qpos.cpu().numpy(); velocities=env.sim.data.qvel.cpu().numpy()
        initial_hashes=[array_sha(a,b) for a,b in zip(positions,velocities)]
        schedule=command.schedule.cpu().numpy()
        # Store all logical traces, excluding tail/reset data after first terminal state.
        raw=torch.zeros((tmax,n,len(p.TRACE_FIELDS)),device=device)
        attitude=torch.zeros((tmax,n,4),device=device) if capture_root_quaternion else None
        steps=torch.zeros(n,device=device,dtype=torch.int64)
        crossed=torch.zeros((n,len(route.gates)),device=device,dtype=torch.bool)
        gates=torch.tensor(route.gates,device=device)
        recovery=torch.zeros_like(steps)
        active=torch.ones(n,device=device,dtype=torch.bool)
        scored_x=torch.zeros(n,device=device)
        world_ids=torch.arange(n,device=device)
        for k in range(tmax):
            if k in (0,p.SETTLE_STEPS):
                if not torch.equal(obs['actor'][active,-1,6:9],command.command[active]):
                    raise RuntimeError('Fixed command and blind actor history disagree')
            if k==p.SETTLE_STEPS:
                scored_x.copy_(robot.data.root_link_pos_w[:,0]-terrain.env_origins[:,0])
            action=actor(obs)
            if not bool(torch.isfinite(action[active]).all()):
                np.savez_compressed(output/'nonfinite_policy.npz',step=k,ids=world_ids[active].cpu().numpy(),
                                    action=action[active].cpu().numpy(),actor_obs=obs['actor'][active].cpu().numpy())
                raise FloatingPointError('Nonfinite policy action; full active input saved')
            if clip_actions is not None:
                action=action.clamp(-clip_actions,clip_actions)
            values,_,terminated,timeout,_=env.step(torch.where(active[:,None],action,0.))
            obs=TensorDict(values,batch_size=[n])
            root=robot.data.root_link_pos_w-terrain.env_origins
            upright=-robot.data.projected_gravity_b[:,2]
            body_force=torch.linalg.vector_norm(upper.data.force_history,dim=-1).amax(dim=(1,2))
            foot_data=foot.data
            # Contact frame axis zero is normal force; normal in world points foot -> terrain.
            force=foot_data.force[...,0].abs()
            local=foot_data.pos-terrain.env_origins[:,None,:]
            support=(foot_data.found>0)&(force>p.CONTACT_N)&(foot_data.normal[...,2]<-.5)
            pit=(support&(local[...,2]<-p.LANDING_HEIGHT_TOL_M)).any(dim=1) if route.kind=='gap' else torch.zeros_like(active)
            support &= local[...,1].abs()<=p.HALF_WIDTH
            if route.extension:
                support &= local[...,2]>=route.destination_height-p.LANDING_HEIGHT_TOL_M
            has=support.any(dim=1)
            feet_x=torch.where(support,local[...,0],-torch.inf)
            idx=feet_x.argmax(dim=1)
            pos=torch.where(has[:,None],local[world_ids,idx],0.)
            load=torch.where(has,force[world_ids,idx],0.)
            state=torch.column_stack((root,upright,body_force,has,pos,load,pit,terminated|timeout))
            finite=(torch.isfinite(state).all(1)&torch.isfinite(env.sim.data.qpos).all(1)&
                    torch.isfinite(env.sim.data.qvel).all(1)&torch.isfinite(obs['actor']).flatten(1).all(1))
            if not bool((finite|~active).all()):
                bad=active&~finite
                np.savez_compressed(output/'nonfinite_physics.npz',step=k,ids=world_ids[bad].cpu().numpy(),
                    qpos=env.sim.data.qpos[bad].cpu().numpy(),qvel=env.sim.data.qvel[bad].cpu().numpy())
                raise FloatingPointError('Nonfinite route state; original failure saved; no scoring or rerun')
            raw[k]=torch.where(active[:,None],state,0.)
            if attitude is not None:
                attitude[k]=torch.where(active[:,None],robot.data.root_link_quat_w,0.)
            steps+=active
            fail=(upright<p.UPRIGHT_Z_MIN)|(body_force>p.CONTACT_N)|(root[:,1].abs()>p.HALF_WIDTH)|pit|terminated|timeout
            if route.kind=='gap':
                fail |= root[:,2]<-.25
            success=torch.zeros_like(active)
            if k>=p.SETTLE_STEPS:
                crossed |= active[:,None]&has[:,None]&(pos[:,0,None]>=gates)&(root[:,0,None]>=gates)
                success=((root[:,0]-scored_x)>=p.ROUTE_LENGTH)&(crossed.sum(1)>=route.minimum_crossings)
                if route.extension:
                    holding=crossed[:,0]&(root[:,0]>=gates[-1]+p.LANDING_MARGIN_M)
                    recovery=torch.where(holding,recovery+1,0)
                    success &= recovery>=p.LANDING_STEPS
            ended=active&(fail|success|(k==tmax-1))
            active &= ~ended
            command.active.copy_(active)
            if not bool(active.any()):
                break
            ids=ended.nonzero().flatten()
            if ids.numel():
                # Reset only after the logical episode is frozen; no reset can add score.
                values,_=env.reset(env_ids=ids)
                obs=TensorDict(values,batch_size=[n])
        archive=raw[:k+1].cpu().numpy()
        count=steps.cpu().numpy(); origin=scored_x.cpu().numpy()
        np.savez_compressed(output/'trace.npz',trace=archive,steps=count,onset_x=origin)
        if attitude is not None:
            np.savez_compressed(output/'root_attitude.npz',quaternion_wxyz=attitude[:k+1].cpu().numpy())
        results=[]
        for i in range(n):
            case=p.case_id(route,p.SPEEDS[i//ncase]);test=i%ncase
            command_hash=array_sha(schedule[i]); initial_hash=initial_hashes[i]
            results.append({'case':case,'test':test,'evaluation_seed':seed,'initial_sha256':initial_hash,
                            'schedule_sha256':command_hash,'trial_key':p.trial_key(route,seed,case,test,initial_hash,command_hash,physics_sha),
                            **p.score_trace(route,archive[:,i],int(count[i]),float(origin[i]))})
        return results
