"""Server CPU admission for the versioned gap/platform evaluator. Never starts a GPU job."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import socket

from scripts.run_lp_acrl_cycle import sha, validate_runtime_provenance, validate_selected_runtime
from src.benchmarks import him_traversal as base, him_traversal_challenge as challenge
from src.benchmarks.blind_loco.protocol import digest
from src.experiment_control.server_runtime import SERVER_REPOSITORY

ROOT=Path(__file__).resolve().parents[1]
BASE=SERVER_REPOSITORY/'artifacts/experiment/blind_locomotion_v2/2026-11-10'
PARENT=BASE/'campaign_3_5_hard_terrain'
CONTRACT=BASE/'goal_contract.json'
ADDENDUM=BASE/'status_checks/2026-11-13_193615+0800_goal_motion_terrain_start/goal_addendum_v3.json'
NEW_FILES=('scripts/preflight_him_traversal_challenge.py','src/benchmarks/him_traversal_challenge.py',
           'src/benchmarks/him_traversal_challenge_runtime.py','tests/test_him_traversal_challenge.py')
BOOTSTRAP_FILES=('src/__init__.py','src/assets/__init__.py','src/assets/robots/__init__.py','scripts/__init__.py')


def read(path):
    return json.loads(path.read_text())


def validate_plan(path, expected_sha):
    if sha(path) != expected_sha:
        raise ValueError('Challenge plan hash differs')
    plan=read(path)
    if (plan['schema']!='him-gap-platform-challenge-plan-v1' or
            plan['protocol_sha256']!=digest(challenge.protocol_contract()) or plan['training_started'] is not False):
        raise ValueError('Wrong or altered challenge protocol')
    inputs=(CONTRACT,ADDENDUM,PARENT/'plan.json',PARENT/'protocol.json',PARENT/'state.json',PARENT/'source_hashes.json')
    if plan['immutable_input_sha256']!={str(p):sha(p) for p in inputs}:
        raise ValueError('Goal, old traversal protocol, or old source release changed')
    ter=read(ADDENDUM)['terrain_adaptability']
    spec=ter['existing_protocol']; target=ter['challenge_extension']['staged_targets']
    if (spec['command_forward_m_s']!=list(base.SPEEDS) or spec['required_projected_distance_m']!=base.ROUTE_LENGTH or
            spec['deadline_s']!=base.DEADLINE_SECONDS or spec['maximum_lateral_deviation_m']!=base.HALF_WIDTH or
            ter['existing_acceptance']['formal_trials_per_case_per_training_seed']!=base.TRIALS_PER_CASE or
            ter['challenge_extension']['gap_widths_m']!=[r.severity for r in challenge.routes() if r.kind=='gap'] or
            ter['challenge_extension']['single_platform_heights_m']!=[r.severity for r in challenge.routes() if r.kind=='platform'] or
            challenge.TARGET_CASES!=tuple(base.case_id(r,v) for r in challenge.routes() for v in base.SPEEDS
                                         if r.severity==target['gap_width_m' if r.kind=='gap' else 'platform_height_m']) or
            target['per_case_success_min']!=challenge.TARGET_SUCCESS_RATE):
        raise ValueError('Motion/terrain goal and challenge do not agree')
    parent=read(PARENT/'plan.json')
    state=read(PARENT/'state.json')
    if (state['training_started'] is not False or state.get('result_sha256')!=sha(PARENT/'result.json') or
            read(PARENT/'protocol.json')!=base.protocol_contract() or
            plan['policies']!=parent['policies'] or set(plan['policies'])!=set(base.POLICIES)):
        raise ValueError('The two ordinary HIM baselines and unchanged LP comparator must be frozen')
    for label, data in plan['policies'].items():
        cp=Path(data['checkpoint'])
        if cp.resolve()!=cp or SERVER_REPOSITORY.parent not in cp.parents or sha(cp)!=data['sha256'] or sha(cp.parent/'params/agent.yaml')!=data['agent_config_sha256']:
            raise ValueError('Checkpoint or agent configuration fingerprint differs: '+label)
    files=read(PARENT/'source_hashes.json')
    new=plan['new_source_sha256']
    if files.keys() & new.keys() or set(new)!=set(NEW_FILES):
        raise ValueError('Incomplete challenge source or attempted change to the original release')
    files.update(new)
    bootstrap=plan['inherited_bootstrap_sha256']
    parent_root=SERVER_REPOSITORY.parent/'himloco_versions/3.5'
    if (set(bootstrap)!=set(BOOTSTRAP_FILES) or files.keys() & bootstrap.keys() or
            any(sha(parent_root/n)!=v for n,v in bootstrap.items())):
        raise ValueError('Package bootstrap files differ from the immutable 3.5 checkout')
    files.update(bootstrap)
    for relative,fingerprint in files.items():
        name=Path(relative)
        if name.is_absolute() or '..' in name.parts or sha(ROOT/name)!=fingerprint:
            raise ValueError('Frozen source differs: '+relative)
    return plan, files


def run_cpu(path, expected_sha):
    host=socket.gethostname()
    if host!='runner-29155727' and not host.startswith('runner-29155727-'):
        raise RuntimeError('This admission is performed on the original experiment server')
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise RuntimeError('CPU preflight requires CUDA_VISIBLE_DEVICES to be empty before startup')
    plan,files=validate_plan(path,expected_sha)
    runtime_config=validate_selected_runtime(ROOT/'mujoco_warp.runtime.local.json')
    from src.mujoco_warp_runtime import configure_runtime, verify_runtime
    configure_runtime()
    runtime=verify_runtime(); validate_runtime_provenance(runtime)
    import mujoco
    import mujoco_warp
    import torch
    from tensordict import TensorDict
    from src.benchmarks.blind_loco.environment import validate_observation
    from src.benchmarks.blind_loco.policy import load_policy, state_sha
    from src.benchmarks.blind_loco.runner import software_snapshot
    from src.benchmarks.him_traversal_challenge_runtime import verify_scene
    core=Path(mujoco.__file__).resolve().parent/'libmujoco.so.3.11.0'
    contact_source=Path(mujoco_warp.__file__).resolve().parent/'_src/sensor.py'
    if (mujoco.__version__!=mujoco.mj_versionString() or mujoco.__version__!='3.11.0' or
            sha(core)!=plan['native_core_sha256'] or sha(contact_source)!=plan['warp_contact_sensor_sha256']):
        raise ValueError('CPU binary or sensor implementation is not the frozen dependency')
    software,_=software_snapshot('cpu')
    parent_plan=read(PARENT/'plan.json')
    reference=BASE/'campaign_3_3_tracking_calibration/repeat_frozen_20261010/manifest.json'
    if sha(reference)!=parent_plan['immutable_inputs'][str(reference)]:
        raise ValueError('Frozen reference evaluator changed')
    baseline=read(reference)['software']
    if (any(software[k]!=baseline[k] for k in ('python','packages','torch_cuda')) or
            any(files.get(k)!=v for k,v in (software['source_sha256']|software['robot_asset_sha256']).items())):
        raise ValueError('Imported package or inference/robot source identity differs')
    policies={}
    for label,pin in plan['policies'].items():
        actor,history,info=load_policy(Path(pin['checkpoint']),'cpu')
        actor_sha=state_sha(actor)
        obs=TensorDict({'actor':torch.zeros(2,history,info['obs_dim'])},batch_size=[2])
        obs['actor'][:, -1,6]=torch.tensor(base.SPEEDS)
        validate_observation(obs,history)
        with torch.inference_mode():
            action=actor(obs)
        if action.shape!=(2,12) or not bool(torch.isfinite(action).all()) or state_sha(actor)!=actor_sha:
            raise ValueError('Incorrect blind policy action interface: '+label)
        policies[label]={**pin,'actor_state_sha256':actor_sha,'history_length':history,'input_dim':info['obs_dim'],
                         'action_dim':12,'clip_actions':info['clip_actions']}
    histories=set(v['history_length'] for v in policies.values())
    scenes={str(seed):{str(h):verify_scene(seed,h) for h in sorted(histories)} for seed in base.SEEDS}
    if len({scene['compiled_physics_sha256'] for layouts in scenes.values() for scene in layouts.values()})!=1:
        raise ValueError('Different policy history lengths or layouts changed compiled physics')
    if torch.cuda.is_initialized():
        raise RuntimeError('CPU preflight unexpectedly initialized CUDA')
    return {'schema':'him-gap-platform-cpu-preflight-v1','status':'passed_cpu_preflight',
            'plan_sha256':expected_sha,'protocol_sha256':plan['protocol_sha256'],
            'source_sha256':files,'software':software,'runtime':runtime,
            'runtime_fingerprints':runtime_config['expected_sha256'],
            'native_core_sha256':sha(core),'warp_contact_sensor_sha256':sha(contact_source),
            'policies':policies,'scenes':scenes,'gpu_used':False,'gpu_admitted':False,
            'optimizer_updates':0,'evaluated_trials':0,'source_root':str(ROOT)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--plan-sha256',required=True)
    args=parser.parse_args()
    print(json.dumps(run_cpu(args.plan,args.plan_sha256),indent=2,allow_nan=False))


if __name__=='__main__':
    main()
