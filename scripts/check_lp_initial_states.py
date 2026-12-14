"""Server-only admission test of the new initial distribution, not a learning claim."""
from __future__ import annotations
import argparse
from dataclasses import replace
import json
from pathlib import Path
from src.experiment_control.him_interface_recipe import USE_EPTE_SCORE
import time

ROOT=Path(__file__).resolve().parents[1]


def check(args):
    from src.experiment_control.server_runtime import require_server_workspace
    require_server_workspace(ROOT)
    from src.mujoco_warp_runtime import configure_runtime,write_runtime_provenance
    configure_runtime()
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from src.nan_diagnostics import install_nan_diagnostics
    from src.tasks.velocity.config.go2.env_cfgs import HIMloco_Go2_LPACRL_env_cfg
    from src.tasks.velocity.mdp.reward_profiles import apply_him_reward_profile
    from src.tasks.velocity.mdp.lp_acrl_terms import controller, _contract_value
    from scripts.run_lp_acrl_cycle import validate_runtime_provenance,write_json,now,source_paths,sha
    args.output_dir.mkdir(parents=True,exist_ok=False)
    runtime=write_runtime_provenance(args.output_dir/'runtime.json',role='terrain_initial_states_admission')
    validate_runtime_provenance(runtime)
    cfg=HIMloco_Go2_LPACRL_env_cfg()
    cfg=replace(cfg,terminate_body_ground_contact=args.terminate_body_ground_contact,
        lp_acrl=replace(cfg.lp_acrl,terrain_representation='bank',
        patch_size=128.,command_profile='tracking_v1_1',initial_state_profile='terrain_poses_v1',
        temperature=.1,use_epte_sp=USE_EPTE_SCORE))
    cfg.scene.num_envs=args.num_envs
    cfg.seed=cfg.scene.terrain.terrain_generator.seed=args.seed
    cfg.sim.nan_guard.enabled=True
    cfg.sim.nan_guard.buffer_size=200
    cfg.sim.nan_guard.output_dir=str(args.output_dir/'nan_guard')
    apply_him_reward_profile(cfg,args.reward_profile)
    cfg.validate_task_geometry()
    record={'status':'initializing','started':now(),'num_envs':args.num_envs,
            'reward_profile':args.reward_profile,
            'terminate_body_ground_contact':cfg.terminate_body_ground_contact,
            'terminations':_contract_value(cfg.terminations),
            'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in source_paths()}}
    write_json(args.output_dir/'result.json',record)
    started=time.monotonic()
    env=ManagerBasedRlEnv(cfg,device='cuda:0')
    try:
        if install_nan_diagnostics(env,task_id='Unitree-Go2-HIM-LP-ACRL',log_dir=args.output_dir) is None:
            raise RuntimeError('Detailed numerical diagnostics must stay enabled')
        course=controller(env)
        record['initial_states']=course.initial_states.signature
        env.reset(seed=args.seed)
        levels=env.scene.terrain.terrain_levels
        kinds=env.scene.terrain.terrain_types
        selected=course.initial_states.selected_pose
        expected=course.initial_states.poses[levels,kinds,selected].clone()
        expected[:,:2]+=env.scene.terrain.env_origins[:,:2]
        torch.testing.assert_close(env.scene['robot'].data.root_link_pos_w,expected[:,:3],rtol=0,atol=2e-4)
        initial_origins=env.scene.terrain.env_origins.clone()
        before=env.sim.data.qpos.clone()
        ids=torch.arange(0,args.num_envs,2,device=env.device)
        env._reset_idx(ids)
        torch.testing.assert_close(env.sim.data.qpos[1::2],before[1::2],rtol=0,atol=0)
        seen_contacts=torch.zeros(args.num_envs,device=env.device,dtype=torch.bool)
        body_contacts=torch.zeros((),device=env.device,dtype=torch.long)
        body_nonfailures=torch.zeros_like(body_contacts)
        feet=env.scene['feet_ground_contact']
        ended=0
        torch.cuda.synchronize()
        sampling_started=time.monotonic()
        for _ in range(args.steps):
            obs,reward,terminated,truncated,extras=env.step(torch.zeros(args.num_envs,12,device=env.device))
            if any(not torch.isfinite(t).all() for t in obs.values()) or not torch.isfinite(reward).all():
                raise RuntimeError('Nonfinite observation/reward during admission')
            forces=feet.data.force
            if forces is None or not torch.isfinite(forces).all():
                raise RuntimeError('Contact sensor unavailable or nonfinite')
            seen_contacts |= (forces.reshape(args.num_envs,-1).abs().amax(-1)>0)
            ended+=int((terminated|truncated).sum())
            if cfg.terminate_body_ground_contact:
                body=env.termination_manager.get_term('body_ground_contact')
                body_contacts+=body.count_nonzero()
                body_nonfailures+=(body & ~terminated).count_nonzero()
        torch.cuda.synchronize()
        elapsed=time.monotonic()-sampling_started
        if float(seen_contacts.float().mean()) < .99:
            raise RuntimeError('More than 1% of worlds never made recorded terrain contact; inspect instead of training')
        if cfg.terminate_body_ground_contact:
            record['body_ground_failed_episodes']=int(body_contacts)
            record['body_ground_nonfailures']=int(body_nonfailures)
            if not record['body_ground_failed_episodes'] or record['body_ground_nonfailures']:
                raise RuntimeError('Admission did not verify a live body-ground failure signal')
        # All collision-authoring checks happened before any integration, and all
        # worlds (including failed episodes) remain in the measured sample.
        record.update(status='passed',finished=now(),elapsed_seconds=time.monotonic()-started,
            partial_reset_preserves_other_worlds=True,root_positions_match_authored_distribution=True,
            contact_fraction=float(seen_contacts.float().mean()),ended_episodes=ended,
            control_steps=args.steps,control_seconds=elapsed,environment_steps_per_second=args.num_envs*args.steps/elapsed,
            peak_torch_allocated_bytes=torch.cuda.max_memory_allocated(),
            initial_noncentral_fraction=float((expected[:,:2]-initial_origins[:,:2]).abs().amax(-1).gt(1.5).float().mean()))
        write_json(args.output_dir/'result.json',record)
        print(json.dumps(record,indent=2))
    except BaseException as error:
        record.update(status='failed',error=repr(error));write_json(args.output_dir/'result.json',record);raise
    finally:env.close()


def build_parser():
    from src.experiment_control.blind_training import BLIND_REWARD_PROFILES

    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--num-envs',type=int,default=12288)
    p.add_argument('--steps',type=int,default=240)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--reward-profile',choices=BLIND_REWARD_PROFILES,default='planar_v3')
    p.add_argument('--terminate-body-ground-contact',action='store_true')
    return p


def main(argv=None):
    check(build_parser().parse_args(argv))


if __name__=='__main__':
    main()
