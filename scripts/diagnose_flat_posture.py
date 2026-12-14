"""Bounded nominal MuJoCo-Warp posture measurement on the authorized server.

The CPU reference and this worker share saved robot, actuator and solver settings.
All 28 command/orientation groups are retained; all worlds execute without reset,
filtering or diagnostic-only action modifications. The saved checkpoint action
interface is replayed before physics and action history. This is separate from
the frozen tracking benchmark.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def _action_clip(value):
    import math
    if value is None:
        return None
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError('Action clipping must be None or a finite positive number')
    return float(value)


def posture_policy_contract(history, info, saved_history, agent, bundle, *, physical_only):
    """Separate a reusable physical reference from the evaluated policy interface."""
    if type(history) is not int or history < 1 or history != saved_history:
        raise ValueError('Policy history differs from saved environment')
    clip = _action_clip(info['clip_actions'])
    saved_clip = _action_clip(agent['clip_actions'])
    reference_clip = _action_clip(bundle['control']['action_clip'])
    if clip != saved_clip:
        raise ValueError('Policy action clipping differs from saved agent')
    if not physical_only and clip != reference_clip:
        raise ValueError('Same-policy reference action clipping differs')
    return {'history_length': history, 'clip_actions': clip,
            'reference_clip_actions': reference_clip,
            'physical_reference_only': physical_only,
            'action_interface': 'checkpoint wrapper before physics and history; no diagnostic override'}


def apply_checkpoint_action_interface(raw_actions, clip_actions):
    """Replay the saved wrapper, never convert nonfinite policy output to a bound."""
    import torch
    if not torch.isfinite(raw_actions).all():
        raise FloatingPointError('Policy nonfinite; do not mask with action clipping')
    return (raw_actions if clip_actions is None else
            raw_actions.clamp(-clip_actions, clip_actions))


def reset_nominal_root(env, env_ids):
    import torch
    from mjlab.utils.lab_api.math import quat_from_euler_xyz
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
    robot = env.scene['robot']
    state = robot.data.default_root_state[ids].clone()
    state[:, :3] += env.scene.env_origins[ids]
    yaw = env.posture_yaw[ids]
    state[:, 3:7] = quat_from_euler_xyz(torch.zeros_like(yaw),torch.zeros_like(yaw),yaw)
    state[:, 7:13] = 0.
    robot.write_root_link_pose_to_sim(state[:, :7],env_ids=ids)
    robot.write_root_link_velocity_to_sim(state[:, 7:13],env_ids=ids)


def capture_substep(env):
    env.posture_trace.capture_substep()
    return -env.scene['feet_ground_contact'].data.force[...,2].sum(-1)


def configuration(saved, num_envs, history, output):
    from mjlab.actuator import BuiltinPositionActuatorCfg
    from mjlab.actuator.actuator import TransmissionType
    from mjlab.managers.event_manager import EventTermCfg
    from mjlab.managers.metrics_manager import MetricsTermCfg
    from mjlab.sensor import ContactMatch, ContactSensorCfg
    from mjlab.sim import MujocoCfg
    from mjlab.terrains import TerrainEntityCfg
    from mjlab.utils.spec_config import CollisionCfg
    from src.assets.robots.unitree_go2.go2_constants import get_go2_robot_cfg
    from src.benchmarks.blind_loco.environment import make_environment_cfg
    from src.benchmarks.blind_loco.protocol import TerrainSpec
    robot = saved['scene']['entities']['robot']
    cfg = make_environment_cfg((TerrainSpec('flat','flat'),),num_envs,history,20261113)
    entity = deepcopy(get_go2_robot_cfg())
    for key,value in robot['init_state'].items():setattr(entity.init_state,key,value)
    entity.collisions = tuple(CollisionCfg(**value) for value in robot['collisions'])
    entity.articulation.actuators = tuple(BuiltinPositionActuatorCfg(
        **{**value,'transmission_type':TransmissionType.JOINT}) for value in robot['articulation']['actuators'])
    entity.sort_actuators=robot['sort_actuators']
    cfg.scene.entities={'robot':entity}
    # Scene copies its spacing into TerrainEntityCfg during construction. Each
    # world is isolated; use the CPU reference's common nominal world origin.
    cfg.scene.env_spacing=0.
    cfg.scene.terrain=TerrainEntityCfg(terrain_type='plane',env_spacing=0.,
        collisions=(CollisionCfg(geom_names_expr=('.*',),priority=0,contype=0,conaffinity=1,condim=3,
                                 friction=(1.,.005,.0001)),))
    sensors=[s for s in saved['scene']['sensors'] if s['name']=='feet_ground_contact']
    if len(sensors)!=1:raise ValueError('Require the saved foot-ground contact sensor')
    value=deepcopy(sensors[0])
    value['primary']=ContactMatch(**value['primary']);value['secondary']=ContactMatch(**value['secondary'])
    sensor=ContactSensorCfg(**value)
    if (not sensor.track_air_time or sensor.num_slots!=1 or set(sensor.fields)!={'found','force'}
        or sensor.reduce!='netforce'):
        raise ValueError('Unsupported saved foot sensor layout')
    cfg.scene.sensors=(sensor,)
    cfg.sim.mujoco=MujocoCfg(**saved['sim']['mujoco'])
    for key in ('nconmax','njmax','contact_sensor_maxmatch'):
        setattr(cfg.sim,key,saved['sim'][key])
    cfg.sim.nan_guard.enabled=True
    cfg.sim.nan_guard.buffer_size=200
    cfg.sim.nan_guard.output_dir=str(output/'nan_guard')
    cfg.events['reset_root']=EventTermCfg(func=reset_nominal_root,mode='reset')
    cfg.terminations={}
    cfg.metrics={'posture_substep':MetricsTermCfg(func=capture_substep,per_substep=True)}
    if cfg.auto_reset or cfg.rewards or cfg.decimation!=saved['decimation']:
        raise ValueError('Nominal probe must have unchanged control rate and no rewards or resets')
    if cfg.actions['joint_pos'].scale!=saved['actions']['joint_pos']['scale']:
        raise ValueError('Saved action scale differs')
    return cfg


def core_physics_check(expected, actual):
    """Compare the named robot and native drive; static terrain topology is separate."""
    import mujoco
    import numpy as np
    checked=[]
    def equal(label,left,right):
        if not np.array_equal(left,right):raise ValueError('CPU/Warp nominal model differs: '+label)
        checked.append(label)
    for kind,fields in ((mujoco.mjtObj.mjOBJ_BODY,('body_mass','body_inertia','body_ipos','body_iquat')),
                       (mujoco.mjtObj.mjOBJ_GEOM,('geom_type','geom_size','geom_friction','geom_condim','geom_priority','geom_solref','geom_solimp'))):
        count=expected.nbody if kind==mujoco.mjtObj.mjOBJ_BODY else expected.ngeom
        for i in range(1 if kind==mujoco.mjtObj.mjOBJ_BODY else 0,count):
            name=mujoco.mj_id2name(expected,kind,i)
            if not name or name=='audit_floor':continue
            matches=[j for j in range(actual.nbody if kind==mujoco.mjtObj.mjOBJ_BODY else actual.ngeom)
                     if mujoco.mj_id2name(actual,kind,j) in (name,'robot/'+name)]
            if len(matches)!=1:raise ValueError('Ambiguous robot object: '+name)
            for field in fields:equal(name+'/'+field,getattr(expected,field)[i],getattr(actual,field)[matches[0]])
    floor=int(np.flatnonzero(expected.geom_type==mujoco.mjtGeom.mjGEOM_PLANE)[0])
    planes=np.flatnonzero(actual.geom_type==mujoco.mjtGeom.mjGEOM_PLANE)
    if len(planes)!=1:raise ValueError('Require one nominal plane')
    for field in ('geom_friction','geom_condim','geom_priority','geom_contype','geom_conaffinity','geom_solref','geom_solimp','geom_pos','geom_quat'):
        equal('floor/'+field,getattr(expected,field)[floor],getattr(actual,field)[planes[0]])
    for name in ('timestep','iterations','ls_iterations','ccd_iterations','integrator','solver','cone','impratio','tolerance','ls_tolerance','gravity','density','viscosity','wind'):
        equal('solver/'+name,getattr(expected.opt,name),getattr(actual.opt,name))
    for i in range(expected.nu):
        joint=int(expected.actuator_trnid[i,0]);name=mujoco.mj_id2name(expected,mujoco.mjtObj.mjOBJ_JOINT,joint)
        actual_joint=mujoco.mj_name2id(actual,mujoco.mjtObj.mjOBJ_JOINT,'robot/'+name)
        if actual_joint<0:raise ValueError('Missing action joint: '+name)
        ids=np.flatnonzero(actual.actuator_trnid[:,0]==actual_joint)
        if len(ids)!=1:raise ValueError('Actuator/joint mapping is not bijective')
        for field in ('actuator_gainprm','actuator_biasprm','actuator_forcerange','actuator_ctrlrange','actuator_gear'):
            equal(name+'/'+field,getattr(expected,field)[i],getattr(actual,field)[ids[0]])
        ea=int(expected.jnt_dofadr[joint]);aa=int(actual.jnt_dofadr[actual_joint])
        for field in ('dof_damping','dof_armature','dof_frictionloss'):
            equal(name+'/'+field,getattr(expected,field)[ea],getattr(actual,field)[aa])
    return {'named_checks':len(checked),'status':'passed','robot_and_drive_equal':True}


def check_nominal_initial_states(model, qpos, qvel, robot, yaws):
    """Compare reset states with the CPU collector's declared initial contract.

    The archived CPU trace starts after the first control step and stores only
    named actuated joints. It is not an initial-state/full-qpos reference.
    """
    import mujoco
    import numpy as np
    free = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
    if len(free) != 1:
        raise ValueError('Nominal probe requires one free base')
    expected = np.tile(model.qpos0, (len(yaws), 1))
    base = int(model.jnt_qposadr[free[0]])
    expected[:, base:base+3] = robot['initial_root_state']['pos']
    expected[:, base+3:base+7] = np.stack((np.cos(yaws/2),np.zeros_like(yaws),
        np.zeros_like(yaws),np.sin(yaws/2)),axis=1)
    for name in robot['action_joint_names']:
        joint = mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,'robot/'+name)
        if joint < 0:
            raise ValueError('Missing named initial-state joint: '+name)
        expected[:, model.jnt_qposadr[joint]] = robot['default_joint_pos'][name]
    if (qpos.shape != expected.shape or qvel.shape != (len(yaws), model.nv)
        or not np.allclose(qpos, expected, atol=1e-6, rtol=0)
        or not np.array_equal(qvel, np.zeros_like(qvel))):
        detail={'actual_qpos_shape':list(qpos.shape),'expected_qpos_shape':list(expected.shape),
            'first_actual_qpos':qpos[0].tolist(),'first_expected_qpos':expected[0].tolist(),
            'velocity_max_abs':float(np.abs(qvel).max())}
        raise ValueError('Nominal reset differs from the archived collector initial contract: '+json.dumps(detail))
    return {'status':'passed','groups':len(yaws),'reference':'CPU collector declared initial contract',
        'named_joints':robot['action_joint_names'],'qpos_max_abs_difference':float(np.abs(qpos-expected).max()),
        'velocity_max_abs_difference':float(np.abs(qvel).max())}


class Trace:
    def __init__(self,env,ids,legs):
        import torch
        self.env=env;self.ids=torch.tensor(ids,device=env.device);self.legs=legs
        self.forces=[];self.signed_force_z=[];self.found=[];self.air=[]
    def selected(self,tensor):
        return tensor.index_select(0,self.ids).detach().cpu().numpy().copy()
    def capture_substep(self):
        data=self.env.scene['feet_ground_contact'].data
        # netforce is a global wrench from primary (foot) toward secondary
        # (floor). Reaction on the foot has the opposite sign. Preserve both.
        signed=self.selected(data.force[:,self.legs,2])
        self.signed_force_z.append(signed)
        self.forces.append(-signed)
        self.found.append(self.selected(data.found[:,self.legs]))
        self.air.append(self.selected(data.current_air_time[:,self.legs]))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','cpu-reference','output-dir','ledger'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--stage',required=True)
    parser.add_argument('--num-envs',type=int,default=16384)
    parser.add_argument('--preflight',action='store_true')
    parser.add_argument('--physical-reference-only',action='store_true',
        help='Use the CPU reference only for the unchanged physical model and reset contract; evaluate the supplied checkpoint independently')
    args=parser.parse_args()
    from src.experiment_control.server_runtime import require_server_workspace,require_supervised_job
    require_server_workspace(ROOT)
    from src.experiment_control.posture_probe import nominal_plan,CASES,LEGS
    plan=nominal_plan(args.num_envs)
    try:
        from sim2sim.snapshot import read_snapshot
    except ModuleNotFoundError:
        from src.snapshot import read_snapshot
    saved=read_snapshot(args.checkpoint.parent/'params/env.yaml')
    agent=read_snapshot(args.checkpoint.parent/'params/agent.yaml')
    history_length=saved['observations']['actor']['history_length']
    if not args.preflight:
        # configuration() imports mjlab, which imports MuJoCo-Warp. Select and
        # verify the supervised dependency before that first transitive import.
        scope=require_supervised_job(args.ledger,args.stage,root=ROOT,required_files=(
            'scripts/diagnose_flat_posture.py','scripts/run_posture_backend_probe.py',
            'src/experiment_control/posture_probe.py','src/experiment_control/posture_quality.py',
            'src/nan_diagnostics.py','src/mujoco_warp_runtime.py','mujoco_warp.runtime.local.json',
            'sim2sim/snapshot.py'))
        output=args.output_dir.resolve()
        if output!=Path(scope['campaign'])/args.stage:raise ValueError('Worker output differs from supervised stage')
        output.mkdir()
        from src.mujoco_warp_runtime import configure_runtime,write_runtime_provenance
        configure_runtime()
    cfg=configuration(saved,args.num_envs,history_length,args.output_dir)
    if args.preflight:
        import torch
        if torch.cuda.is_initialized():raise RuntimeError('CPU preflight initialized CUDA')
        print(json.dumps({'status':'passed','num_envs':args.num_envs,'groups':28,'nan_guard':cfg.sim.nan_guard.enabled,
            'sensor':cfg.scene.sensors[0].name,'track_air_time':cfg.scene.sensors[0].track_air_time,'cuda_initialized':False}))
        return
    import mujoco
    import numpy as np
    import torch
    from tensordict import TensorDict
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.utils.os import dump_yaml
    from mjlab.utils.torch import configure_torch_backends
    from src.benchmarks.blind_loco.policy import load_policy,state_sha
    from src.experiment_control.posture_quality import assess_flat_posture_with_onset
    from src.nan_diagnostics import install_nan_diagnostics
    from scripts.run_lp_acrl_cycle import validate_runtime_provenance
    configure_torch_backends()
    provenance=write_runtime_provenance(output/'runtime.json',role='original_backend_nominal_posture_diagnosis')
    validate_runtime_provenance(provenance)
    cpu=args.cpu_reference/'native_posture_16001'
    original=json.loads((cpu/'manifest.json').read_text());hashes=json.loads((cpu/'SHA256.json').read_text())
    if (original['status']!='passed' or (not args.physical_reference_only
        and original['checkpoint_sha256']!=sha(args.checkpoint)) or hashes['model.mjb']!=sha(cpu/'model.mjb')):
        raise ValueError('CPU reference identity differs')
    bundle_path=args.cpu_reference/'diagnostic_bundle_16001/manifest.json'
    bundle=json.loads(bundle_path.read_text())
    if str(bundle_path.parent)!=original['bundle']:
        raise ValueError('CPU initial-state bundle differs')
    if (set(bundle['control']['action_scale'].values())!={cfg.actions['joint_pos'].scale}
        or bundle['control']['decimation']!=cfg.decimation
        or bundle['control']['physics_dt']!=cfg.sim.mujoco.timestep):
        raise ValueError('Reference action/control contract differs')
    write(output/'cpu_initial_contract.json',bundle)
    expected=mujoco.MjModel.from_binary_path(str(cpu/'model.mjb'))
    actor,history,info=load_policy(args.checkpoint,'cuda:0')
    before=state_sha(actor)
    policy_contract=posture_policy_contract(history,info,history_length,agent,bundle,
        physical_only=args.physical_reference_only)
    write(output/'policy_action_contract.json',policy_contract)
    dump_yaml(output/'env.yaml',cfg)
    env=ManagerBasedRlEnv(cfg,device='cuda:0')
    frames=[]
    try:
        guard=install_nan_diagnostics(env,task_id='Unitree-Go2-HIM-nominal-posture',log_dir=output)
        if guard is None:raise RuntimeError('Detailed numerical diagnostics are required')
        physical=core_physics_check(expected,env.sim.mj_model)
        sensor=env.scene['feet_ground_contact']
        primary=[name.rsplit('/',1)[-1] for name in sensor.primary_names]
        order=[primary.index(leg+'_foot_collision') for leg in LEGS]
        if len(primary)!=4 or len(set(order))!=4:raise ValueError('Foot sensor names are not bijective')
        actual=env.sim.mj_model
        geom_ids=[mujoco.mj_name2id(actual,mujoco.mjtObj.mjOBJ_GEOM,'robot/'+leg+'_foot_collision') for leg in LEGS]
        if any(g<0 or actual.geom_type[g]!=mujoco.mjtGeom.mjGEOM_SPHERE for g in geom_ids):
            raise ValueError('Clearance requires four named spherical feet')
        radii=torch.tensor(actual.geom_size[geom_ids,0],device=env.device,dtype=torch.float32)
        env.posture_yaw=torch.as_tensor(plan['yaws'],device=env.device,dtype=torch.float32)
        command=env.command_manager.get_term('twist')
        command.schedule=torch.as_tensor(plan['schedule'],device=env.device)
        command.active.fill_(True)
        trace=Trace(env,plan['trace_ids'],order);env.posture_trace=trace
        values,_=env.reset(seed=20261113)
        obs=TensorDict(values,batch_size=[env.num_envs])
        initial_check=check_nominal_initial_states(actual,trace.selected(env.sim.data.qpos),
            trace.selected(env.sim.data.qvel),bundle['robot'],plan['yaws'][:28])
        write(output/'initial_state_check.json',initial_check)
        joint_ids=[mujoco.mj_name2id(actual,mujoco.mjtObj.mjOBJ_JOINT,'robot/'+name)
            for name in bundle['robot']['action_joint_names']]
        joint_q=actual.jnt_qposadr[joint_ids];joint_v=actual.jnt_dofadr[joint_ids]
        for step in range(plan['duration_steps']):
            if not torch.equal(obs['actor'][:,-1,6:9],command.command):raise RuntimeError('Command/history misalignment')
            applied_command=trace.selected(command.command)
            with torch.inference_mode():raw_actions=actor(obs)
            try:
                actions=apply_checkpoint_action_interface(raw_actions,policy_contract['clip_actions'])
            except FloatingPointError:
                torch.save({'obs':obs,'action':raw_actions},output/'policy_nonfinite.pt')
                raise
            values,*_=env.step(actions)
            obs=TensorDict(values,batch_size=[env.num_envs])
            q=env.scene['robot'].data.root_link_quat_w
            w,x,y,z=q.unbind(-1)
            roll=torch.atan2(2*(w*x+y*z),1-2*(x*x+y*y))
            pitch=torch.asin(torch.clamp(2*(w*y-z*x),-1,1))
            yaw=torch.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
            frames.append({'command':applied_command,'rpy':trace.selected(torch.stack((roll,pitch,yaw),-1)),
                'clearance':trace.selected(env.sim.data.geom_xpos[:,geom_ids,2]-radii),
                'qpos':trace.selected(env.sim.data.qpos[:,joint_q]),'qvel':trace.selected(env.sim.data.qvel[:,joint_v]),
                'full_qpos':trace.selected(env.sim.data.qpos),'full_qvel':trace.selected(env.sim.data.qvel),
                'actions':trace.selected(actions),'raw_actions':trace.selected(raw_actions),'sensor_air_time':trace.selected(sensor.data.current_air_time[:,order])})
        if len(trace.forces)!=4000 or state_sha(actor)!=before:raise RuntimeError('Incomplete physical clocks or changed policy')
        forces=np.stack(trace.forces);found=np.stack(trace.found);air=np.stack(trace.air)
        controls={name:np.stack([f[name] for f in frames]) for name in frames[0]}
        np.savez_compressed(output/'contact_substeps.npz',normal_force=forces,
            sensor_signed_force_z=np.stack(trace.signed_force_z),found=found,sensor_air_time=air)
        # Publish every raw group before computing behavioral acceptance. A
        # parser/criterion error must not discard the other captured trajectories.
        for group in range(28):
            case,seed=CASES[group//4],group%4
            arrays={name:array[:,group] for name,array in controls.items()}
            arrays.update(time=(np.arange(1000)+1)*.02,substep_time=(np.arange(4000)+1)*.005,
                substep_normal_force=forces[:,group])
            path=output/f'{case}_seed{seed}.npz';np.savez_compressed(path,**arrays)
        results=[]
        for group in range(28):
            case,seed=CASES[group//4],group%4
            path=output/f'{case}_seed{seed}.npz'
            with np.load(path,allow_pickle=False) as arrays:
                assessment=assess_flat_posture_with_onset(arrays,physics_dt=.005,standing=case=='stand')
            assessment.update(case=case,orientation_seed=seed,trace=path.name,trace_sha256=sha(path),
                sensor_air_time_max_s=controls['sensor_air_time'][:,group].max(0).tolist(),
                nominal_sensor_violation_cost_mean=float(np.square(np.maximum(controls['sensor_air_time'][:,group]-1,0)).sum(-1).mean()))
            results.append(assessment)
        result={'schema':'original-backend-nominal-posture-v2-onset','status':'collected','checkpoint_sha256':sha(args.checkpoint),
            'backend':'mjlab MuJoCo-Warp','num_envs':env.num_envs,'groups':28,'runs':results,
            'accepted':all(r['accepted'] for r in results),'accepted_runs':sum(r['accepted'] for r in results),
            'robot_drive_solver_check':physical,'nan_guard_class':type(env.sim.nan_guard).__name__,
            'policy_unchanged':state_sha(actor)==before,'cpu_reference':str(cpu),'runtime_sha256':sha(output/'runtime.json'),
            'cpu_reference_role':'physical_model_and_reset_only' if args.physical_reference_only else 'same_checkpoint_and_physical_model',
            'policy_action_contract':policy_contract,
            'sensor_primary_order':primary,'measurement_leg_order':list(LEGS),
            'state_sample_phase':'post-control; command is the applied pre-control reference',
            'contact_sample_phase':'original scene.update after mj_step; no extra substep forward',
            'support_force_definition':'negative world-z of foot-to-floor netforce; original signed value retained',
            'initial_state_check':initial_check,'joint_state_names':bundle['robot']['action_joint_names'],
            'found_without_positive_force_samples':int(((found>0)&(forces<=0)).sum()),
            'scope':'Nominal plane with saved robot/actuator/solver and original training batch; not the frozen terrain benchmark or a real-robot acceptance.'}
        write(output/'posture_quality.json',result)
        write(output/'artifact_hashes.json',{p.name:sha(p) for p in output.iterdir() if p.is_file()})
        print(json.dumps({'status':'collected','accepted':result['accepted'],'accepted_runs':result['accepted_runs']}))
    finally:
        env.close()


if __name__=='__main__':main()
