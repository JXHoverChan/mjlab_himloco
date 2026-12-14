"""Server-only paired one-step physics/raycast check of atlas vs terrain bank.

The bank receives the atlas pre-step integration state at each comparison. This
is a differential-test input fixture, NOT an intervention in training dynamics.
Both simulations keep numerical guards and the pinned dependency checks enabled.
"""
from src.mujoco_warp_runtime import configure_runtime, write_runtime_provenance
configure_runtime()

import argparse
import faulthandler
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
import warp as wp

from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.event_manager import EventTermCfg, requires_model_fields
from mjlab.sensor import RayCastSensorCfg
from src.nan_diagnostics import install_nan_diagnostics
from src.tasks.velocity.config.go2.env_cfgs import HIMloco_Go2_LPACRL_env_cfg
from src.tasks.velocity.mdp.lp_acrl import TERRAIN_NAMES
from src.tasks.velocity.mdp.reward_profiles import RewardProfile, apply_him_reward_profile
from src.tasks.velocity.mdp.lp_acrl_terms import controller
from src.terrain_bank import preload_heightfield_assets
from src.terrain_asset_cache import HeightfieldAssetCache


class PairedValidationEnv(ManagerBasedRlEnv):
    def __init__(self,cfg,*,device,shared_terrain_assets):
        self.shared_terrain_assets=shared_terrain_assets
        super().__init__(cfg,device=device)


@requires_model_fields("geom_pos")
def declare_aligned_reference_storage(env, env_ids):
    """Declare the field that the test's coordinate transform writes below.

    A fixture resource declaration, not a training event or randomization. It
    lets the normal manager allocate all fields in one pass, without rebuilding
    the costly unchanged heightfield assets a third time later in this check.
    """
    del env, env_ids


def contact_groups(env, canonical, translation):
    """Identify contacts by world and physical geometry, not backend slot IDs."""
    count=int(env.sim.wp_data.nacon.numpy()[0])
    contact=env.sim.wp_data.contact
    worlds=contact.worldid.numpy()[:count]
    ids=contact.geom.numpy()[:count]
    pairs=canonical[worlds[:,None],ids]
    if np.any(pairs<0):
        raise AssertionError('A fixture contacts geometry outside the retained task region')
    flipped=pairs[:,0]>pairs[:,1]
    pairs=np.sort(pairs,axis=1)
    positions=contact.pos.numpy()[:count]-translation[worlds]
    normals=contact.frame.numpy()[:count,0].copy()
    normals[flipped]*=-1
    distances=contact.dist.numpy()[:count]
    groups={}
    for i,(world,pair) in enumerate(zip(worlds,pairs)):
        groups.setdefault((int(world),int(pair[0]),int(pair[1])),[]).append(i)
    return {key:(positions[ids],normals[ids],distances[ids]) for key,ids in groups.items()}


def check(args):
    from scripts.run_lp_acrl_cycle import validate_runtime_provenance
    from src.experiment_control.server_runtime import require_server_workspace
    require_server_workspace(Path(__file__).resolve().parents[1])
    args.output_dir.mkdir(parents=True, exist_ok=False)
    runtime = write_runtime_provenance(args.output_dir / 'runtime.json', role='terrain_bank_equivalence')
    validate_runtime_provenance(runtime)
    base = [(l,t) for t,name in enumerate(TERRAIN_NAMES)
            for l in (range(1) if name == 'flat' else range(args.levels))]
    edge = args.patch_size/2 - 1.15
    points = {'center':(0.,0.), 'interior':(2.2,.3),
              'x_minus':(-edge,.17), 'x_plus':(edge,.17),
              'y_minus':(.17,-edge), 'y_plus':(.17,edge)}
    fixtures = [(l,t,key) for key in args.positions for l,t in base]
    identity = [(l,t) for l,t,key in fixtures]
    count = len(identity)
    levels = torch.tensor([l for l,t in identity], device='cuda:0')
    types = torch.tensor([t for l,t in identity], device='cuda:0')
    env_ids = torch.arange(count, device='cuda:0')
    envs = []
    shared_assets=HeightfieldAssetCache(args.output_dir/'heightfield_assets',writable=True)
    report = {'scope': 'Independent seeded paired one-step fixtures; sensor inputs compared before integration. No learning or state intervention in training',
              'identities': fixtures, 'steps': args.steps, 'positions': args.positions,
              'patch_size_m': args.patch_size, 'levels':args.levels,
              'reward_profile': args.reward_profile, 'compared_raycast_sensors': [],
              'terminate_body_ground_contact': args.terminate_body_ground_contact,
              'source_sha256':{p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in
                 ('src/terrain_bank.py','src/terrain_initial_states.py','src/terrain_asset_cache.py','src/nan_diagnostics.py','src/tasks/velocity/mdp/lp_acrl.py',
                  'src/tasks/velocity/mdp/lp_acrl_terms.py','src/tasks/velocity/config/go2/env_cfgs.py',
                  'src/tasks/velocity/mdp/terminations.py','src/tasks/velocity/mdp/reward_profiles.py',
                  'src/tasks/velocity/mdp/rewards.py','scripts/check_terrain_bank.py')}, 'failures': [], 'max_errors': {}, 'models': {}}
    try:
        for representation in ('atlas','bank'):
            cfg = HIMloco_Go2_LPACRL_env_cfg()
            cfg = replace(cfg, lp_acrl=replace(cfg.lp_acrl, levels=args.levels,
                patch_size=args.patch_size, terrain_representation=representation),
                episode_length_s=args.episode_length_s,
                terminate_body_ground_contact=args.terminate_body_ground_contact)
            apply_him_reward_profile(cfg, args.reward_profile)
            ray_names = [s.name for s in cfg.scene.sensors if isinstance(s, RayCastSensorCfg)]
            if representation == 'atlas':
                report['compared_raycast_sensors'] = ray_names
            elif ray_names != report['compared_raycast_sensors']:
                raise RuntimeError('Atlas and bank must compare the same reward/observation sensors')
            if representation=='atlas' and args.reference_frame=='aligned':
                cfg.events['reference_field_storage']=EventTermCfg(func=declare_aligned_reference_storage,mode='startup')
            cfg.scene.num_envs = count
            cfg.seed = cfg.scene.terrain.terrain_generator.seed = 42
            cfg.sim.nan_guard.enabled = True
            cfg.sim.nan_guard.output_dir = str(args.output_dir / representation / 'nan')
            cfg.validate_task_geometry()
            faulthandler.dump_traceback_later(120,repeat=True)
            try:
                env = PairedValidationEnv(cfg, device='cuda:0',shared_terrain_assets=shared_assets)
            finally:
                faulthandler.cancel_dump_traceback_later()
            envs.append(env)
            if representation=='atlas':
                # All original assets already exist in its native context.
                # Avoid baking the same triangles again for the bank check.
                with wp.ScopedDevice(env.sim.wp_device):
                    preload_heightfield_assets(env.sim.mj_model,env.sim._sensor_context.render_context,shared_assets=shared_assets)
            if install_nan_diagnostics(env, task_id='Unitree-Go2-HIM-LP-ACRL', log_dir=args.output_dir / representation) is None:
                raise RuntimeError('Detailed numerical diagnostics must stay enabled')
            env.reset(seed=42)
            course = controller(env)
            if representation == 'bank':
                course.terrain_bank.activate(env_ids, levels, types)
            else:
                terrain = env.scene.terrain
                terrain.terrain_levels[:] = levels
                terrain.terrain_types[:] = types
                terrain.env_origins[:] = terrain.terrain_origins[levels, types]
            qpos = wp.to_torch(env.sim.wp_data.qpos)
            qpos[:] = torch.as_tensor(env.sim.mj_model.qpos0, device='cuda:0')
            qpos[:, :3] = env.scene.env_origins + torch.tensor([0.,0.,.32], device='cuda:0')
            qpos[:, 3:7] = torch.tensor([1.,0.,0.,0.], device='cuda:0')
            qpos[:, 7:] = env.scene['robot'].data.default_joint_pos
            for name in ('qvel','qacc_warmstart','qfrc_applied','xfrc_applied'):
                wp.to_torch(getattr(env.sim.wp_data, name)).zero_()
            wp.to_torch(env.sim.wp_data.ctrl)[:] = env.scene['robot'].data.default_joint_pos
            torch.cuda.synchronize()
            env.sim.forward()
            env.sim.sense()
            env.scene.update(env.step_dt)
            report['models'][representation] = {'ngeom':env.sim.mj_model.ngeom,
                'candidate_pairs':int(env.sim.wp_model.nxn_geom_pair_filtered.shape[0])}
        atlas, bank = envs
        shared_assets.release_memory()
        # Force the bank onto freshly reconstructed disk-cache meshes before
        # any paired fixture. This verifies the exact path used by the sweep.
        disk_assets=HeightfieldAssetCache(shared_assets.directory)
        with wp.ScopedDevice(bank.sim.wp_device):
            preload_heightfield_assets(bank.sim.mj_model,bank.sim._sensor_context.render_context,
                                       shared_assets=disk_assets)
        report['heightfield_asset_cache']=str(shared_assets.directory.resolve())
        report['disk_assets_reloaded']=True
        translation = bank.scene.env_origins - atlas.scene.env_origins
        reference_shift = translation.clone()
        if args.reference_frame == 'aligned':
            # Express the complete atlas in each world's bank coordinate frame.
            # Do arithmetic on native float64 authoring data before float32
            # upload. Translating already-rounded large GPU coordinates would
            # compare different inputs at contact/ray discontinuities.
            sim = atlas.sim
            if 'geom_pos' not in sim.expanded_fields:
                raise RuntimeError('Aligned reference field was not declared before manager setup')
            native_model = sim.mj_model
            native_data = mujoco.MjData(native_model)
            mujoco.mj_kinematics(native_model,native_data)
            fixed_ids = np.flatnonzero(native_model.body_weldid[native_model.geom_bodyid] == 0)
            shift = translation.cpu().numpy().astype(np.float64)
            values = np.broadcast_to(native_model.geom_pos,(count,native_model.ngeom,3)).copy()
            values[:,fixed_ids] += shift[:,None,:]
            sim.model.geom_pos[:] = torch.as_tensor(values,device='cuda:0',dtype=torch.float32)
            positions = native_data.geom_xpos[fixed_ids][None] + shift[:,None,:]
            sim.data.geom_xpos[:,fixed_ids] = torch.as_tensor(positions,device='cuda:0',dtype=torch.float32)
            wp.to_torch(sim.wp_data.qpos)[:,:3] += translation
            atlas.scene.terrain.env_origins[:] += translation
            torch.cuda.synchronize()
            translation = bank.scene.env_origins - atlas.scene.env_origins
            report['reference_alignment'] = 'Complete atlas, common rigid translation in float64 before GPU upload; no geometry removed'
        else:
            reference_shift.zero_()
            report['reference_alignment'] = 'Original absolute atlas coordinates; includes float32 coordinate-rounding effects'
        # Avoid comparing unrelated initial DR draws: the robot DR must already
        # match. Terrain slots have different structural IDs, so select robot IDs.
        for name in ('body_mass','body_inertia','geom_friction'):
            if name.startswith('body'):
                ia = atlas.scene['robot'].indexing.body_ids
                ib = bank.scene['robot'].indexing.body_ids
            else:
                ia = atlas.scene['robot'].indexing.geom_ids
                ib = bank.scene['robot'].indexing.geom_ids
            va = getattr(atlas.sim.model,name)[:,ia]
            vb = getattr(bank.sim.model,name)[:,ib]
            torch.testing.assert_close(va, vb, rtol=0, atol=0)
        def record(name, delta, tolerance):
            maximum = float(delta.abs().max())
            report['max_errors'][name] = max(maximum,report['max_errors'].get(name,0.))
            if not torch.isfinite(delta).all() or maximum > tolerance:
                report['failures'].append({'field':name,'max_abs':maximum,'tolerance':tolerance,
                    'step':step, 'max_index':[int(i) for i in np.unravel_index(int(delta.abs().argmax()),tuple(delta.shape))]})
        # Query each test position's authored surface, not its platform height.
        # Native reference robot is moved away solely for the ray-query fixture.
        native = mujoco.MjData(atlas.sim.mj_model)
        native.qpos[2] = -1e6
        mujoco.mj_kinematics(atlas.sim.mj_model, native)
        fixture = wp.to_torch(atlas.sim.wp_data.qpos).clone()
        fixture_cpu = fixture.cpu().numpy()
        ceiling = float((atlas.sim.mj_model.geom_pos[:,2] + atlas.sim.mj_model.geom_rbound).max()+10.)
        for i,(_,_,key) in enumerate(fixtures):
            fixture_cpu[i,:2] += points[key]
            point = fixture_cpu[i,:3].astype(float) - reference_shift[i].cpu().numpy()
            point[2] = ceiling
            distance = mujoco.mj_ray(atlas.sim.mj_model,native,point,np.array([0.,0.,-1.]),None,1,-1,
                                     np.empty(1,dtype=np.int32))
            if distance < 0:
                raise RuntimeError(f'Authored terrain missing under fixture {fixtures[i]}')
            fixture_cpu[i,2] = ceiling-distance+.30+float(reference_shift[i,2])
        fixture = torch.as_tensor(fixture_cpu,device='cuda:0')
        # Compare every selected terrain slot's authored and cached parameters.
        # IDs may differ, so map by (terrain type, difficulty, slot).
        atlas_ids, bank_ids, cursor = [], [], 0
        for key, sub in bank.cfg.scene.terrain.terrain_generator.sub_terrains.items():
            slots = sub._payload['fields']['geom_pos'].shape[1]
            atlas_ids.append([[atlas.sim.mj_model.geom(f'terrain_{cursor+l*slots+slot}').id
                               for slot in range(slots)] for l,t in identity])
            bank_ids.extend([bank.sim.mj_model.geom(f'terrain_bank_{key}/level0_slot{slot}').id
                             for slot in range(slots)])
            cursor += args.levels*slots
        ai,bi = np.concatenate(atlas_ids,axis=1),np.array(bank_ids)
        worlds=np.arange(count)[:,None]
        for name in ('geom_pos','geom_quat','geom_size','geom_aabb','geom_rbound','geom_dataid'):
            av=getattr(atlas.sim.wp_model,name).numpy()
            bv=getattr(bank.sim.wp_model,name).numpy()
            av=av[worlds % av.shape[0],ai]
            bv=bv[worlds % bv.shape[0],bi[None,:]]
            if name=='geom_pos': bv=bv-translation.cpu().numpy()[:,None,:]
            np.testing.assert_allclose(av,bv,rtol=0,atol=2e-4 if name=='geom_pos' else 0,
                                       err_msg=name)
        for name in ('hfield_data','hfield_size','hfield_nrow','hfield_ncol','hfield_adr'):
            np.testing.assert_array_equal(getattr(atlas.sim.mj_model,name),getattr(bank.sim.mj_model,name),err_msg=name)
        report['authored_geometry_and_assets_match'] = True
        canonical_a=np.full((count,atlas.sim.mj_model.ngeom),-1,dtype=np.int32)
        canonical_b=np.broadcast_to(np.arange(bank.sim.mj_model.ngeom),(count,bank.sim.mj_model.ngeom))
        canonical_a[worlds,ai]=bi[None,:]
        bank_names={bank.sim.mj_model.geom(i).name:i for i in range(bank.sim.mj_model.ngeom)}
        for i in range(atlas.sim.mj_model.ngeom):
            name=atlas.sim.mj_model.geom(i).name
            if not name.startswith('terrain'):
                canonical_a[:,i]=bank_names[name]
        for i in range(4):
            canonical_a[:,atlas.sim.mj_model.geom(f'terrain_{cursor+i}').id]=bank.sim.mj_model.geom(f'terrain_{len(bi)+i}').id
        from scipy.optimize import linear_sum_assignment
        generator = torch.Generator(device='cuda:0').manual_seed(246)
        for step in range(args.steps):
            # Independent inputs, not a free-running trajectory: isolating a
            # single operator avoids amplifying coordinate-rounding differences
            # in subsequent collision/raycast discontinuities.
            source_qpos = wp.to_torch(atlas.sim.wp_data.qpos)
            source_qpos.copy_(fixture)
            source_qpos[:,:2] += torch.rand((count,2),generator=generator,device='cuda:0')*.16-.08
            yaw = torch.rand((count,),generator=generator,device='cuda:0')*6.-3.
            source_qpos[:,3] = torch.cos(yaw/2)
            source_qpos[:,4:6] = 0.
            source_qpos[:,6] = torch.sin(yaw/2)
            for name in ('qvel','qacc_warmstart','ctrl','qfrc_applied','xfrc_applied'):
                wp.to_torch(getattr(atlas.sim.wp_data,name)).zero_()
            for name in ('qpos','qvel','qacc_warmstart','ctrl','qfrc_applied','xfrc_applied','time'):
                source = wp.to_torch(getattr(atlas.sim.wp_data,name))
                target = wp.to_torch(getattr(bank.sim.wp_data,name))
                target.copy_(source)
                if name == 'qpos':
                    target[:,:3] += translation
            torch.cuda.synchronize()  # Complete paired test inputs before either Warp stream reads them.
            for env in envs:
                env.sim.forward()
                env.sim.sense()
                env.scene.update(env.step_dt)
            torch.cuda.synchronize()
            for name in report['compared_raycast_sensors']:
                da,db = (e.scene[name].data.distances for e in envs)
                if not torch.equal(da < 0, db < 0):
                    report['failures'].append({'field':name+'.miss_mask','step':step})
                record(name, da-db, 2e-4)
            atlas.sim.step()
            bank.sim.step()
            torch.cuda.synchronize()
            qa, qb = (wp.to_torch(e.sim.wp_data.qpos).clone() for e in envs)
            qb[:,:3] -= translation
            record('qpos', qa-qb, 2e-4)
            record('qvel', wp.to_torch(atlas.sim.wp_data.qvel)-wp.to_torch(bank.sim.wp_data.qvel), 5e-3)
            ca,cb = [int(wp.to_torch(e.sim.wp_data.nacon).item()) for e in envs]
            report['max_contacts'] = max(ca, report.get('max_contacts',0))
            if ca != cb:
                report['failures'].append({'field':'nacon','step':step,'atlas':ca,'bank':cb})
            groups_a=contact_groups(atlas,canonical_a,np.zeros((count,3)))
            groups_b=contact_groups(bank,canonical_b,translation.cpu().numpy())
            if set(groups_a)!=set(groups_b):
                report['failures'].append({'field':'contact_pair_identity','step':step})
            for key in groups_a.keys() & groups_b.keys():
                a,b=groups_a[key],groups_b[key]
                if len(a[0])!=len(b[0]):
                    report['failures'].append({'field':'contact_pair_count','step':step,'pair':key})
                    continue
                row,col=linear_sum_assignment(np.linalg.norm(a[0][:,None]-b[0][None],axis=-1))
                for field,va,vb in zip(('contact.pos','contact.normal','contact.dist'),a,b):
                    record(field,torch.from_numpy(va[row]-vb[col]),2e-4)
            report['contact_pairs_verified'] = True
            if report['failures']:
                for representation,env in zip(('atlas','bank'),envs):
                    np.savez_compressed(args.output_dir/f'{representation}_mismatch.npz',
                        qpos=wp.to_torch(env.sim.wp_data.qpos).cpu().numpy(),
                        qvel=wp.to_torch(env.sim.wp_data.qvel).cpu().numpy(),
                        origins=env.scene.env_origins.cpu().numpy(),
                        **{name: env.scene[name].data.distances.cpu().numpy()
                           for name in report['compared_raycast_sensors']})
                break
        if not report['failures']:
            # Exercise the real partial-reset lifecycle after physics fixtures.
            # Other worlds must keep their parameters and fixed-geom caches.
            reset_ids=torch.tensor([1,count//2],device='cuda:0')
            untouched=torch.ones(count,dtype=torch.bool,device='cuda:0')
            untouched[reset_ids]=False
            before={name:wp.to_torch(getattr(bank.sim.wp_model,name)).clone()
                    for name in ('geom_pos','geom_size','geom_dataid')}
            cached=wp.to_torch(bank.sim.wp_data.geom_xpos).clone()
            bank.reset(env_ids=reset_ids)
            torch.cuda.synchronize()
            for name,value in before.items():
                torch.testing.assert_close(wp.to_torch(getattr(bank.sim.wp_model,name))[untouched],value[untouched],rtol=0,atol=0)
            # Only fixed terrain slots; moving robot transforms rightly change.
            torch.testing.assert_close(wp.to_torch(bank.sim.wp_data.geom_xpos)[untouched][:,bi],cached[untouched][:,bi],rtol=0,atol=0)
            report['partial_reset_preserves_other_worlds']=True
        report['status'] = 'failed' if report['failures'] else 'passed'
        (args.output_dir/'result.json').write_text(json.dumps(report,indent=2))
        if report['failures']:
            raise RuntimeError(json.dumps(report['failures']))
        print(json.dumps(report,indent=2),flush=True)
    except BaseException as exc:
        report['status'] = 'error'
        report['exception'] = f'{type(exc).__name__}: {exc}'
        (args.output_dir/'result.json').write_text(json.dumps(report,indent=2))
        raise
    finally:
        for env in reversed(envs):
            env.close()


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,required=True)
    from typing import get_args
    p.add_argument('--reward-profile', choices=get_args(RewardProfile), default='legacy')
    p.add_argument('--patch-size',type=float,default=8.)
    p.add_argument('--levels',type=int,default=10)
    p.add_argument('--episode-length-s',type=float,default=.8)
    p.add_argument('--steps',type=int,default=32)
    p.add_argument('--terminate-body-ground-contact',action='store_true')
    p.add_argument('--reference-frame',choices=('aligned','original'),default='aligned')
    p.add_argument('--positions',nargs='+',choices=('center','interior','x_minus','x_plus','y_minus','y_plus'),
                   default=['center','interior','x_minus','x_plus','y_minus','y_plus'])
    check(p.parse_args())
