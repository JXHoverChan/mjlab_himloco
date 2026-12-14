"""Explicit reuse of completed evidence with identical numerical/physical code.

This is never an error fallback: missing, failed, changed or unbound evidence is
an error. Only supervisor changes and a version-label-only edit are allowed.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

CORE=(
 'scripts/benchmark_blind_locomotion_training.py',
 'src/experiment_control/blind_training.py','src/experiment_control/precision_contract.py',
 'src/nan_diagnostics.py','src/mujoco_warp_runtime.py','mujoco_warp.runtime.local.json',
 'src/terrain_bank.py','src/terrain_initial_states.py','src/terrain_asset_cache.py',
 'src/tasks/velocity/mdp/reward_profiles.py','src/tasks/velocity/config/go2/env_cfgs.py',
 'src/tasks/velocity/rl/himactor.py','src/tasks/velocity/rl/himencoder.py','src/tasks/velocity/rl/himppo.py',
)
CONTROL='scripts/run_blind_locomotion_campaign.py'
VERSIONED='src/experiment_control/blind_campaign.py'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_reusable_campaign(root,previous,checkpoint,*,current_version):
    root,previous=Path(root).resolve(),Path(previous).resolve()
    state=json.loads((previous/'state.json').read_text())
    if state['completed_updates']!=0 or state['status']!='failed' or state['stage']!='capacity_24576':
        raise ValueError('Expected a reviewed pretraining capacity boundary, not an arbitrary failed run')
    hashes=json.loads((previous/'source_hashes.json').read_text())
    if not set(CORE)<=hashes.keys():raise ValueError('Incomplete source provenance')
    changed=[]
    for name,digest in hashes.items():
        rel=Path(name)
        if rel.is_absolute() or '..' in rel.parts:raise ValueError('Invalid source provenance path')
        old=previous/'source_at_launch'/name
        if sha(old)!=digest:raise ValueError('Archived source changed: '+name)
        if sha(root/name)==digest:continue
        changed.append(name)
        if name==CONTROL:continue
        if name==VERSIONED:
            old_text=old.read_text();new_text=(root/name).read_text()
            if old_text.replace(f'VERSION="{state["version"]}"',f'VERSION="{current_version}"')==new_text:
                continue
        raise ValueError('Numerical/physical configuration or algorithm changed: '+name)
    artifacts={}
    for mode in ('precision_contract','policy_chain_probe','capacity_12288'):
        result=previous/mode/'result.json'
        r=json.loads(result.read_text())
        if r['status']!='passed' or r['num_envs']!=12288 or state['exit_codes'][mode]!=0:
            raise ValueError('Cannot reuse a failed or incomplete gate: '+mode)
        command=json.loads((previous/(mode+'.command.json')).read_text())['argv']
        if command[command.index('--num-envs')+1]!='12288':raise ValueError('Input scale differs')
        if mode=='policy_chain_probe':
            if (r['checkpoint_sha256']!=sha(checkpoint) or not r['policy_parameters_and_normalizers_unchanged']
                or r['previous_action_history_max_error']!=0 or r['counted_states']!=12288*240):
                raise ValueError('Policy-chain audit provenance differs')
        if mode=='capacity_12288' and not (r['all_sensors_and_diagnostics'] and r['rollout_steps']==24 and
                                         r['minibatches']==8 and r['optimizer_epochs']==5 and len(r['updates'])==5):
            raise ValueError('Complete-update capacity conditions differ')
        for f in (previous/mode).iterdir():
            if f.is_file():artifacts[str(f)]=sha(f)
        artifacts[str(previous/(mode+'.command.json'))]=sha(previous/(mode+'.command.json'))
    log=(previous/'capacity_24576.log').read_text()
    if 'Failed to allocate 301989888 bytes' not in log or 'convex_narrowphase' not in log:
        raise ValueError('The reviewed resource failure does not match the preserved allocation trace')
    artifacts[str(previous/'source_hashes.json')]=sha(previous/'source_hashes.json')
    artifacts[str(previous/'state.json')]=sha(previous/'state.json')
    artifacts[str(checkpoint)]=sha(checkpoint)
    return {'status':'passed','previous':str(previous),'all_old_source_digests_checked':len(hashes),
            'changed_control_only':changed,'immutable_artifacts_sha256':artifacts,
            'reused_capacity':json.loads((previous/'capacity_12288/result.json').read_text()),
            'scope':'Reuse identical passed numerical/physics/policy audits and 12288 full-update measurement; explicitly benchmark a new resource size, then redo selected-size initial-state admission before fresh training.'}
