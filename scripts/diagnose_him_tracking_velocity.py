"""Server-only: reproduce a frozen policy, then replace only its estimated xy for diagnosis."""
from __future__ import annotations

from src.experiment_control.server_runtime import candidate_capacity_available

import argparse
from collections import defaultdict
import fcntl
import json
from pathlib import Path
import signal
import sqlite3
import sys

from scripts.run_lp_acrl_cycle import now, sha, validate_runtime_provenance, validate_selected_runtime, write_json
from src.experiment_control.him_tracking_diagnosis import (
    CONDITIONS, IDENTITY, OUTCOMES, SEEDS, TESTS, interpretation, paired_outcomes,
    pre_action_summary, with_oracle_xy,
)
from src.experiment_control.server_runtime import GPU_LOCK, require_server_workspace, require_supervised_job


ROOT = Path(__file__).resolve().parents[1]
STAGE = 'paired_velocity_diagnosis'
FILES = ('scripts/diagnose_him_tracking_velocity.py', 'src/experiment_control/him_tracking_diagnosis.py')
MAX_SECONDS = 1200


def read(path):
    return json.loads(Path(path).read_text())


def validate_inputs(args):
    require_server_workspace(ROOT)
    from src.experiment_control.him_interface_recipe import VERSION
    plan = read(args.plan)
    if (sha(args.plan) != args.plan_sha256 or plan['version'] != VERSION
            or plan['schema'] != 'frozen-him-xy-estimate-diagnosis-v1'
            or plan['conditions'] != list(CONDITIONS) or plan['seeds'] != list(SEEDS)
            or plan['tests'] != TESTS or plan['max_seconds'] != MAX_SECONDS):
        raise ValueError('Require the exact reviewed diagnostic plan')
    args.contract = Path(plan['contract'])
    args.ledger = Path(plan['ledger'])
    if args.ledger != args.contract.parent/'gpu_ledger.json' or sha(args.contract) != plan['contract_sha256']:
        raise ValueError('Original goal and ledger identity required')
    for path, digest in plan['immutable_inputs'].items():
        if sha(path) != digest:
            raise ValueError('Immutable diagnostic input changed: ' + path)
    source_state = Path(plan['source_state'])
    s = read(source_state)
    a = s['completed_arms']['adaptive']
    arm_state = source_state.parent/'adaptive/state.json'
    source_hashes = arm_state.parent/'source_hashes.json'
    for path in (source_state, arm_state, source_hashes):
        if str(path) not in plan['immutable_inputs']:
            raise ValueError(f'Missing reviewed input: {path}')
    if (s['status'],s['stage'],s['version'],a['completed_updates'],a['sampling_algorithm']) != (
            'needs_diagnosis','sampling_ablation_review','3.1',18001,'adaptive') or read(arm_state)['stages'] != [a]:
        raise ValueError('Require the individually verified adaptive arm at 18001 updates')
    checkpoint = Path(a['checkpoint'])
    expected = a['assessment']['checkpoint']['sha256']
    if str(checkpoint) != plan['checkpoint'] or plan['immutable_inputs'].get(str(checkpoint)) != expected:
        raise ValueError('Require the exact verified policy checkpoint')
    source = read(source_hashes)
    version_path = 'src/experiment_control/him_interface_recipe.py'
    old = Path(s['source_root'])
    for file, digest in source.items():
        if file == version_path:
            reviewed = (old/file).read_text().replace("VERSION = '3.1'", f"VERSION = '{VERSION}'", 1)
            if sha(old/file) != digest or (ROOT/file).read_text() != reviewed:
                raise ValueError('Diagnostic release may not change the recipe')
        elif sha(ROOT/file) != digest:
            raise ValueError('Diagnostic release changed existing numerical source: '+file)
    if set(plan['diagnostic_source_sha256']) != set(FILES) or any(
            sha(ROOT/p) != h for p,h in plan['diagnostic_source_sha256'].items()):
        raise ValueError('Diagnostic implementation differs from the reviewed release')
    references = {seed:Path(x['directory']) for seed,x in zip(SEEDS, (a['assessment'],a['second_evaluation_seed']), strict=True)
                  if x['evaluation_seed'] == seed and x['checkpoint']['sha256'] == expected}
    if set(references) != set(SEEDS) or any(
            str(path/'artifact_manifest.json') not in plan['immutable_inputs'] for path in references.values()):
        raise ValueError('Both matched verified references required')
    verify = validate_selected_runtime(ROOT/'mujoco_warp.runtime.local.json')
    return plan, source, checkpoint, references, verify


def reference_rows(directory, condition):
    path = Path(directory)/'trials.sqlite'
    with sqlite3.connect(path.as_uri()+'?immutable=1&mode=ro', uri=True) as db:
        db.row_factory = sqlite3.Row
        cols = ','.join((*IDENTITY, *OUTCOMES))
        return [dict(row) for row in db.execute(f'SELECT {cols} FROM trials WHERE condition=? ORDER BY test', (condition,))]


def worker(args):
    plan, _, checkpoint, references, _ = validate_inputs(args)
    supervised = require_supervised_job(args.ledger, STAGE, root=ROOT, required_files=FILES)
    if args.output_dir.resolve() != Path(supervised['campaign'])/STAGE:
        raise ValueError('Unreserved diagnostic output')
    from src.mujoco_warp_runtime import verify_runtime
    runtime = verify_runtime()
    validate_runtime_provenance(runtime)

    import numpy as np
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.utils.torch import configure_torch_backends
    from src.benchmarks.blind_loco.policy import load_policy, state_sha
    from src.benchmarks.blind_loco.runner import compiled_physics_sha
    from src.benchmarks.him_tracking.protocol import conditions, terrain_bank, SETTLE_SECONDS, STEP_DT, DURATION_SECONDS
    from src.benchmarks.him_tracking.results import verify_run
    from src.benchmarks.him_tracking.runner import evaluate_batch
    from src.benchmarks.him_tracking.terrains import make_environment_cfg

    output = args.output_dir
    output.mkdir(exist_ok=False)
    write_json(output/'runtime.json',runtime)
    configure_torch_backends()
    actor, history, meta = load_policy(checkpoint, 'cuda:0')
    original = state_sha(actor)
    if meta['clip_actions'] != 100. or meta['sha256'] != plan['immutable_inputs'][str(checkpoint)]:
        raise ValueError('Policy architecture or action interface differs from the archived comparison')
    settle = round(SETTLE_SECONDS/STEP_DT)
    frames = settle+round(DURATION_SECONDS/STEP_DT)
    targets = defaultdict(list)
    for c in conditions():
        if c.name in CONDITIONS:
            targets[c.terrain_type].append(c)
    cells = []
    for seed, reference in references.items():
        verify_run(reference)
        reference_manifest = read(reference/'manifest.json')
        validate_runtime_provenance(read(reference/'runtime.json'))
        if reference_manifest['batch_size'] != TESTS:
            raise ValueError('Diagnostic batch must match the verified evaluation')
        for kind, selected in targets.items():
            bank = terrain_bank(kind)
            env = ManagerBasedRlEnv(make_environment_cfg(bank, TESTS, history, seed), device='cuda:0')
            try:
                if env.step_dt != STEP_DT or compiled_physics_sha(env.sim.mj_model) != reference_manifest['compiled_physics'][kind]:
                    raise ValueError('Compiled evaluation physics differs from verified native reference')
                term = env.command_manager.get_term('twist')
                robot = env.scene['robot']
                for c in selected:
                    batch = {}
                    metrics = {}
                    for arm in ('native', 'oracle'):
                        label = f'{seed}_{c.name}_{arm}'
                        trace_dir = output/label
                        trace_dir.mkdir(exist_ok=False)
                        raw = torch.empty((frames,TESTS,9),device=env.device)
                        valid = torch.empty((frames,TESTS),dtype=torch.bool,device=env.device)
                        step = 0

                        def capture(_mlp, arguments):
                            nonlocal step
                            (features,) = arguments
                            start = actor.one_step_obs_dim
                            truth = robot.data.root_link_lin_vel_b
                            raw[step,:,:3].copy_(features[:,start:start+3])
                            raw[step,:,3:6].copy_(truth)
                            raw[step,:,6:].copy_(term.command)
                            valid[step].copy_(term.active)
                            step += 1
                            if arm == 'oracle':
                                return (with_oracle_xy(features, truth, observation_dim=start,
                                                       velocity_dim=actor.source_encoder.velocity_dim),)
                            return None

                        with actor.mlp.register_forward_pre_hook(capture):
                            rows, elapsed = evaluate_batch(env,actor,c,TESTS,0,seed,bank,0,meta['clip_actions'],trace_dir)
                        batch[arm] = rows
                        write_json(trace_dir/'trials.json',rows)
                        trace, mask = raw[:step].cpu().numpy(), valid[:step].cpu().numpy()
                        arrays = dict(estimate=trace[:,:,:3], true=trace[:,:,3:6],
                                      command=trace[:,:,6:], active=mask, settle_steps=settle)
                        np.savez_compressed(trace_dir/'pre_action.npz', **arrays)
                        if (not any('numerical' in r['failure'] for r in rows)
                                and not np.array_equal(mask[settle:].sum(axis=0),[r['samples'] for r in rows])):
                            raise RuntimeError('Pre-action trace and frozen measurement counts differ')
                        metrics[arm] = pre_action_summary(arrays['estimate'],arrays['true'],arrays['command'],mask,
                                                           settle_steps=settle)
                        print(json.dumps({'result':label,'seconds':elapsed,'trials':len(rows),
                                          'failed':sum(not row['survival'] for row in rows)}),flush=True)
                    cell = paired_outcomes(batch['native'],batch['oracle'],reference_rows(reference,c.name))
                    cells.append({**cell, 'seed':seed,'condition':c.name,'measured_pre_action':metrics})
                    write_json(output/'partial_results.json',cells)
            finally:
                env.close()
    if state_sha(actor) != original or sha(checkpoint) != meta['sha256']:
        raise RuntimeError('Diagnostic changed the policy or checkpoint')
    result = {'schema':'him-xy-estimate-diagnosis-result-v1','completed':now(),
              'checkpoint':meta, 'diagnostic_only_privileged_xy_replacement':True,
              'optimizer_updates':0,'policy_unchanged':True,'official_goal_evaluation':False,
              'supervision':supervised,'cells':cells,'decision':interpretation(cells)}
    write_json(output/'result.json',result)
    write_json(output/'artifact_manifest.json',{str(p.relative_to(output)):sha(p) for p in sorted(output.rglob('*')) if p.is_file()})


def supervise(args):
    from scripts.run_blind_locomotion_campaign import BudgetExceeded, Campaign, UserHold
    with GPU_LOCK.open('a') as gpu, args.ledger.with_suffix('.lock').open('a') as budget:
        fcntl.flock(gpu,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fcntl.flock(budget,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan, source, checkpoint, _, _ = validate_inputs(args)
        args.seed, args.max_wall_hours = 42, MAX_SECONDS/3600
        campaign = Campaign(args)
        campaign.contract, campaign.contract_sha, campaign.ledger = read(args.contract), sha(args.contract), read(args.ledger)
        if (campaign.ledger['contract_sha256'] != campaign.contract_sha
                or campaign.ledger['limit_gpu_seconds'] != campaign.contract['limits']['server_gpu_hours']*3600
                or any(j['status']=='running' for j in campaign.ledger['jobs'])
                or campaign.ledger['limit_gpu_seconds']-campaign.ledger['consumed_gpu_seconds'] < MAX_SECONDS
                or not candidate_capacity_available(len(campaign.ledger['candidate_configurations']), campaign.contract['limits']['major_candidate_training_configurations'])):
            raise ValueError('Original ledger invalid, busy, or no remaining diagnostic budget')
        campaign.fingerprints = {p:sha(ROOT/p) for p in set(source)|set(FILES)}
        campaign.reused_artifacts = {**plan['immutable_inputs'],str(args.plan):args.plan_sha256}
        campaign.guard()
        campaign.output.mkdir(parents=True,exist_ok=False)
        campaign.owns_output = campaign.owns_ledger = True
        write_json(campaign.output/'source_hashes.json',campaign.fingerprints)
        write_json(campaign.output/'plan.json',plan)
        campaign.state.update(workflow=STAGE,training_started=False,completed_updates=18001,
                              checkpoint=str(checkpoint),preflight_complete=True)
        campaign.publish()
        try:
            campaign.run(STAGE,[sys.executable,'-u','-m','scripts.diagnose_him_tracking_velocity','--worker',
                '--plan',str(args.plan),'--plan-sha256',args.plan_sha256,'--output-dir',str(campaign.output/STAGE)],
                timeout_seconds=MAX_SECONDS)
            result = campaign.output/STAGE/'result.json'
            campaign.state.update(status='needs_diagnosis',stage='paired_velocity_review',finished=now(),
                                  result=str(result),result_sha256=sha(result),decision=read(result)['decision'])
        except BaseException as exc:
            campaign.state.update(status=('paused_user' if isinstance(exc,UserHold) else 'stopped_budget'
                  if isinstance(exc,BudgetExceeded) else 'failed'),error=repr(exc),finished=now())
            raise
        finally:
            campaign.stop_child()
            campaign.publish()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=lambda p:Path(p).resolve(),required=True)
    parser.add_argument('--plan-sha256',required=True)
    parser.add_argument('--output-dir',type=lambda p:Path(p).resolve(),required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--worker',action='store_true')
    mode.add_argument('--preflight-only',action='store_true')
    args = parser.parse_args(argv)
    if args.worker:
        return worker(args)
    plan, source, checkpoint, references, _ = validate_inputs(args)
    if args.output_dir.exists() or args.output_dir.parent != args.contract.parent:
        raise ValueError('Need a fresh reviewed output directory beside the goal contract')
    if any((base/marker).exists() for base in (args.contract.parent,Path(plan['source_state']).parent)
            for marker in ('PAUSE','STOP','MANUAL_GOAL_HOLD')):
        raise ValueError('Manual hold; no automatic restart')
    if args.preflight_only:
        print(json.dumps({'status':'passed','source_files':len(source)+len(FILES),'gpu_used':False,
                          'checkpoint':str(checkpoint),'seeds':list(references),'max_seconds':MAX_SECONDS}))
        return
    def interrupted(signum, _frame):
        raise RuntimeError(f'Signal {signum}; preserve original diagnostic evidence')
    for sig in (signal.SIGTERM,signal.SIGINT):
        signal.signal(sig,interrupted)
    supervise(args)


if __name__ == '__main__':
    main()
