"""Supervised full-batch terrain admission and explicit curriculum re-authoring.

Only episode/curriculum statistics are rebuilt from the actual new environment.
Learned policy, estimator, optimizer, normalizers and successful-update counter
are byte-equivalent. This does not update weights or bypass strict resume checks.
"""
from __future__ import annotations
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import sys
from types import SimpleNamespace

from scripts.run_blind_locomotion_campaign import Campaign, UserHold, campaign_source_paths
from scripts.run_lp_acrl_cycle import now,sha,write_json,validate_runtime_provenance
from src.experiment_control.server_runtime import GPU_LOCK,require_server_workspace,require_supervised_job,validate_gpu_ledger_binding

ROOT=Path(__file__).resolve().parents[1]


class TerrainAdmission(Campaign):
    def guard(self):
        for folder in (self.args.contract.parent/'event_driven_wait', Path(self.plan['previous_state']).parent):
            for marker in ('PAUSE','STOP','MANUAL_GOAL_HOLD'):
                if (folder/marker).exists():raise UserHold(f'Explicit hold: {folder/marker}')
        super().guard()


def read(path):return json.loads(Path(path).read_bytes())


def capture_configuration(argv):
    import scripts.train as train
    captured=[]
    old_argv,old_launch=sys.argv,train.launch_training
    try:
        train.launch_training=lambda task_id,args:captured.append(args)
        sys.argv=['scripts/train.py',*argv[4:]]
        train.main()
    finally:sys.argv,train.launch_training=old_argv,old_launch
    if len(captured)!=1:raise ValueError('Expected exactly one real CLI configuration')
    args=captured[0]
    train.apply_him_reward_profile(args.env,args.reward_profile)
    cfg=args.env
    if (cfg.lp_acrl.terrain_profile!='complete_v1' or cfg.lp_acrl.command_profile!='tracking_v1_3_intent'
            or cfg.scene.num_envs!=16384 or args.agent.num_steps_per_env!=24
            or cfg.terrain_ray_bvh_leaf_size!=8 or args.reward_profile!='paper_stable_rest' or cfg.observations['actor'].history_length!=5
            or cfg.commands['twist'].preparation_seconds!=(.5,1.5)
            or args.enable_nan_guard is not True or args.agent.logger!='tensorboard'):
        raise ValueError('Unreviewed terrain-transfer recipe')
    # Mirror run_train's explicit guard activation after the parser boundary.
    cfg.sim.nan_guard.enabled=True
    cfg.seed=cfg.scene.terrain.terrain_generator.seed=args.agent.seed
    cfg.validate_task_geometry()
    return args


def worker(plan,plan_path):
    require_supervised_job(plan['ledger'],'terrain_transfer_admission',root=ROOT,
        required_files=['scripts/prepare_him_terrain_transfer.py','src/training_terrains.py'])
    from src.mujoco_warp_runtime import configure_runtime,write_runtime_provenance
    configure_runtime()
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from src.nan_diagnostics import install_nan_diagnostics
    from src.tasks.velocity.mdp.lp_acrl_terms import controller,_contract_value
    from scripts.migrate_him_curriculum_score import learned_state_digest
    from scripts.run_lp_acrl_cycle import validate_checkpoint
    destination=Path(plan['output'])/'worker';destination.mkdir()
    runtime=write_runtime_provenance(destination/'runtime.json',role='full_batch_terrain_transfer_admission')
    validate_runtime_provenance(runtime)
    if runtime['distribution_versions']!=read(plan['parent_runtime'])['distribution_versions']:
        raise ValueError('Parent and target physical dependency versions differ')
    args=capture_configuration(plan['train_argv']);cfg=args.env
    cfg.sim.nan_guard.output_dir=str(destination/'nan_guard')
    from src.experiment_control.cuda_memory_audit import snapshot
    memory_log=destination/'cuda_memory.jsonl'
    snapshot(memory_log,'before_environment')
    env=None
    try:
        env=ManagerBasedRlEnv(cfg,device='cuda:0')
        snapshot(memory_log,'environment_constructed')
        if install_nan_diagnostics(env,task_id='Unitree-Go2-HIM-LP-ACRL',log_dir=destination) is None:
            raise RuntimeError('Detailed numerical diagnostics are required')
        course=controller(env)
        fresh=course.sampler.state_dict()
        if len(course.sampler.tasks)!=1701 or course.sampler.clock!=0:
            raise ValueError('Complete nine-terrain intent catalogue or fresh statistics differ')
        snapshot(memory_log,'before_first_reset')
        env.reset(seed=42)
        snapshot(memory_log,'first_reset_completed')
        terrain=env.scene.terrain
        expected=course.initial_states.poses[terrain.terrain_levels,terrain.terrain_types,course.initial_states.selected_pose].clone()
        expected[:,:2]+=terrain.env_origins[:,:2]
        torch.testing.assert_close(env.scene['robot'].data.root_link_pos_w,expected[:,:3],rtol=0,atol=2e-4)
        before=env.sim.data.qpos.clone();ids=torch.arange(0,env.num_envs,2,device=env.device)
        env._reset_idx(ids)
        torch.testing.assert_close(env.sim.data.qpos[1::2],before[1::2],rtol=0,atol=0)
        contact=torch.zeros(env.num_envs,device=env.device,dtype=torch.bool)
        ended=body_failures=body_nonfailures=0
        for _ in range(240):
            obs,reward,terminated,truncated,extras=env.step(torch.zeros(env.num_envs,12,device=env.device))
            if any(not torch.isfinite(v).all() for v in obs.values()) or not torch.isfinite(reward).all():
                raise RuntimeError('Nonfinite observation/reward in full-batch terrain admission')
            force=env.scene['feet_ground_contact'].data.force
            if force is None or not torch.isfinite(force).all():raise RuntimeError('Invalid physical contact sensor')
            contact|=force.reshape(env.num_envs,-1).abs().amax(-1)>0
            body=env.termination_manager.get_term('body_ground_contact')
            body_failures+=int(body.count_nonzero());body_nonfailures+=int((body&~terminated).count_nonzero())
            ended+=int((terminated|truncated).sum())
        torch.cuda.synchronize()
        if float(contact.float().mean())<.99 or body_nonfailures or not body_failures:
            raise RuntimeError('Full-batch contact/reset/failure admission was not demonstrated')
        proof=dict(status='passed',num_envs=env.num_envs,control_steps=240,
            terrain_profile='complete_v1',num_tasks=1701,initial_states=course.initial_states.signature,
            terminations=_contract_value(cfg.terminations),contact_fraction=float(contact.float().mean()),
            partial_reset_preserves_other_worlds=True,root_positions_match_authored_distribution=True,
            ended_episodes=ended,body_ground_failed_episodes=body_failures,body_ground_nonfailures=body_nonfailures,
            runtime_sha256=sha(destination/'runtime.json'),no_learning_updates=True)
        proof_path=destination/'result.json';write_json(proof_path,proof)
        package=torch.load(plan['parent_checkpoint'],map_location='cpu',weights_only=False)
        before=learned_state_digest(package)
        prepared={**package,'infos':{**package['infos'],'lp_acrl':fresh}}
        target=Path(plan['prepared_checkpoint']);torch.save(prepared,target)
        reopened=torch.load(target,map_location='cpu',weights_only=False)
        if learned_state_digest(reopened)!=before or reopened['completed_learning_iterations']!=22001:
            raise RuntimeError('Terrain transfer modified learned state or successful-update count')
        course.sampler.load_state_dict(fresh)
        check=validate_checkpoint(target,22001,mini_batches=8,initial_state_proof=proof_path,curriculum_score='epte_sp')
        write_json(destination/'checkpoint_preparation.json',dict(status='passed',parent_checkpoint=plan['parent_checkpoint'],
            parent_checkpoint_sha256=sha(plan['parent_checkpoint']),prepared_checkpoint=str(target),
            prepared_checkpoint_sha256=sha(target),completed_updates=22001,learned_state_sha256=before,
            learned_state_preserved=True,strict_curriculum_roundtrip=True,num_tasks=1701,converted=check,
            curriculum_reset_reason='Explicit complete_v1 terrain definition; actual new physical resources and reset distribution.'))
        print('Full-batch terrain/reset/failure admission and exact learned-state transfer passed.',flush=True)
    finally:
        snapshot(memory_log,'worker_finished_or_failed')
        if env is not None:env.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,required=True);p.add_argument('--plan-sha256',required=True)
    p.add_argument('--worker',action='store_true');p.add_argument('--preflight-only',action='store_true')
    args=p.parse_args();require_server_workspace(ROOT)
    if sha(args.plan)!=args.plan_sha256:raise ValueError('Admission plan identity differs')
    plan=read(args.plan)
    if Path(plan['source_root'])!=ROOT:raise ValueError('Wrong frozen source root')
    if args.worker:return worker(plan,args.plan)
    output=Path(plan['output']);base=output.parent
    with GPU_LOCK.open('a') as gpu,(base/'gpu_ledger.lock').open('a') as ledger_lock:
        for lock in (gpu,ledger_lock):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        contract=read(base/'goal_contract.json');ledger=read(base/'gpu_ledger.json')
        validate_gpu_ledger_binding(ledger,contract,sha(base/'goal_contract.json'))
        if plan['contract_sha256']!=sha(base/'goal_contract.json') or any(j['status']=='running' for j in ledger['jobs']):
            raise ValueError('Contract/reservation mismatch')
        if output.exists() or any(sha(Path(k))!=v for k,v in plan['immutable'].items()):
            raise ValueError('Existing output or changed immutable admission inputs')
        source=read(plan['source_manifest'])
        if any(sha(ROOT/k)!=v for k,v in source.items()):raise ValueError('Frozen source changed')
        parent=read(plan['previous_state'])
        if (parent['status']!='needs_diagnosis' or parent['child_pid'] is not None
                or Path('/proc/'+str(parent['driver_pid'])).exists()
                or parent['posture_assessments']['22001']['accepted'] is not True):
            raise ValueError('Starting policy must have completed review and passed posture')
        capture_configuration(plan['train_argv'])
        # Execute the next release's actual posture dispatcher before any GPU allocation.
        from scripts.run_blind_locomotion_campaign import Campaign as Dispatcher
        class WorkerReached(Exception):pass
        def reached(*a,**k):raise WorkerReached
        owner=SimpleNamespace(posture_reference={'admitted_num_envs':[16384],'cpu_reference_directory':'unused'},
            state={'selected_num_envs':16384},output=Path('/tmp'),args=SimpleNamespace(ledger='unused'),run=reached)
        try:Dispatcher.measure_posture(owner,26001,Path('unused'))
        except WorkerReached:pass
        else:raise RuntimeError('Native posture dispatcher did not reach worker')
        if args.preflight_only:
            if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise RuntimeError('CPU-only preflight required')
            print('Exact CLI, posture dispatcher, dependencies, prior review and all frozen inputs verified; no GPU work.')
            return
        c=TerrainAdmission(SimpleNamespace(contract=base/'goal_contract.json',ledger=base/'gpu_ledger.json',
            output_dir=output,max_wall_hours=1.25,seed=42))
        c.plan=plan
        c.contract,c.ledger,c.contract_sha,c.fingerprints=contract,ledger,plan['contract_sha256'],source
        c.reused_artifacts={**plan['immutable'],str(args.plan):args.plan_sha256}
        output.mkdir();c.owns_output=c.owns_ledger=True
        c.state.update(version='5.4',workflow='complete_terrain_transfer_admission',training_started=False,
            completed_updates=22001,selected_num_envs=16384,preflight_complete=True,formal_goal_complete=False)
        write_json(output/'source_hashes.json',source);write_json(output/'plan.json',plan)
        def interrupted(signum,frame):raise RuntimeError(f'Signal {signum}; preserve evidence, no retry')
        for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,interrupted)
        try:
            c.publish()
            c.run('terrain_bvh_layout_probe',[sys.executable,'-u','-m','scripts.probe_terrain_bvh_layout',
                '--plan',str(args.plan)],timeout_seconds=300)
            c.state['bvh_layout_proof']=read(output/'bvh_probe/result.json')
            c.run('terrain_transfer_admission',[sys.executable,'-u','-m','scripts.prepare_him_terrain_transfer',
                '--plan',str(args.plan),'--plan-sha256',args.plan_sha256,'--worker'],timeout_seconds=3600)
            proof=read(output/'worker/checkpoint_preparation.json')
            c.state.update(status='needs_diagnosis',stage='terrain_transfer_admitted',finished=now(),
                prepared_checkpoint=plan['prepared_checkpoint'],prepared_checkpoint_sha256=proof['prepared_checkpoint_sha256'])
        except BaseException as exc:
            c.stop_child();c.state.update(status='paused_user' if isinstance(exc,UserHold) else 'failed',stage='terrain_transfer_stopped',error=str(exc),finished=now());raise
        finally:c.publish()


if __name__=='__main__':main()
