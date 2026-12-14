"""Run the preregistered actor-mean-reflection mechanism screen, not formal training.

This experiment controller lives beside its plan; the 4.0 numerical release is
not modified after the capacity measurement. All GPU work uses Campaign.run.
"""
from __future__ import annotations

from src.experiment_control.server_runtime import candidate_capacity_available

import argparse
from collections import Counter
import fcntl
import json
from importlib.util import spec_from_file_location, module_from_spec
import os
from pathlib import Path
import signal
import sys

# A versioned release may run the reviewed, separately hashed experiment driver.
if __package__ in (None, ''):
    sys.path.insert(0, str(Path.cwd()))

from scripts.continue_blind_locomotion_campaign import checkpoint_validation_command
from scripts.probe_him_mirror_capacity import (ARMS, ENVS, PAIR_GPU_CAP, PAIR_UPDATES, RELEASE_VERSION,
                                                ROOT, START, commands_for, inspect_real_cli, read)
from scripts.run_blind_locomotion_campaign import Campaign
from scripts.run_lp_acrl_cycle import now, sha, validate_runtime_provenance, validate_selected_runtime, write_json
from src.benchmarks import him_traversal as terrain
from src.benchmarks.blind_loco.protocol import digest
from src.experiment_control.server_runtime import GPU_LOCK, require_server_workspace, require_supervised_job

TARGET = START + PAIR_UPDATES
ROUTES = ('rough_20deg_up', 'stairs_20cm_down')
CANDIDATE_ID = '4.0-actor-mean-mirror-0.1-env16384-mb8'


def load_static(plan, args):
    if Path(plan['root']) != ROOT or ROOT.name != RELEASE_VERSION or Path(plan['output']) != args.output_dir:
        raise ValueError('The paired campaign has a fixed release/output identity')
    base = args.output_dir.parent
    if any((parent/marker).exists() for parent in (base, args.output_dir, Path(plan['capacity_state']).parent)
           for marker in ('PAUSE', 'STOP')):
        raise ValueError('Explicit run hold')
    if any(sha(p) != h for p,h in plan['immutable'].items()):
        raise ValueError('A frozen experiment input changed')
    source = read(plan['training_source_manifest'])
    for f,h in read(plan['terrain_source_manifest']).items():
        source.setdefault(f,h)
    if any(sha(ROOT/f) != h for f,h in source.items()):
        raise RuntimeError('Frozen training or inference source does not reproduce')
    validate_selected_runtime(ROOT/'mujoco_warp.runtime.local.json')
    if plan['traversal_protocol_sha256'] != digest(terrain.protocol_contract()):
        raise ValueError('Frozen traversal protocol differs')
    return source


def load_admission(plan, args):
    source = load_static(plan,args)
    receipt = plan['capacity_terminal_evidence']
    if set(receipt) != {plan['capacity_state'],plan['capacity_result']} or any(sha(p) != h for p,h in receipt.items()):
        raise ValueError('The exact terminal capacity evidence is required')
    state = read(plan['capacity_state'])
    capacity = read(plan['capacity_result'])
    if (state['status'] != 'needs_diagnosis' or state['stage'] != 'mirror_capacity_review'
            or state['child_pid'] is not None or Path(f'/proc/{state["driver_pid"]}').exists()
            or state['result_sha256'] != sha(plan['capacity_result']) or state['result'] != plan['capacity_result']
            or capacity['supports_paired_launch'] is not True or capacity['initial_checkpoint'] != plan['checkpoint']
            or capacity['version'] != RELEASE_VERSION or capacity['environments'] != ENVS
            or capacity['source_hashes_sha256'] != sha(plan['training_source_manifest'])):
        raise ValueError('A successful current full-update capacity receipt is required')
    contract, ledger = read(args.contract), read(args.ledger)
    limits = contract['limits']
    remaining = ledger['limit_gpu_seconds'] - ledger['consumed_gpu_seconds']
    if (sha(args.contract) != plan['contract_sha256'] or ledger['contract_sha256'] != plan['contract_sha256']
            or ledger['limit_gpu_seconds'] != limits['server_gpu_hours'] * 3600
            or remaining < PAIR_GPU_CAP or any(j['status'] == 'running' for j in ledger['jobs'])
            or TARGET > limits['successful_updates_per_formal_run']
            or not candidate_capacity_available(len(ledger['candidate_configurations']), limits['major_candidate_training_configurations'])
            or CANDIDATE_ID in ledger['candidate_configurations']):
        raise ValueError('Cannot reserve the complete pair and evaluation batch within the original limits')
    return source, ledger


def traversal_worker(plan, args):
    stage = f'traversal_{args.arm}_{args.seed}'
    scope = require_supervised_job(args.ledger,stage,root=ROOT,required_files=(
        'src/benchmarks/him_traversal.py','src/benchmarks/him_traversal_runtime.py','src/nan_diagnostics.py',
        'mujoco_warp.runtime.local.json'))
    if Path(scope['campaign']) != args.output_dir or os.environ.get('CUDA_VISIBLE_DEVICES') != '0':
        raise ValueError('A dual-locked server GPU reservation is required')
    if sha(__file__) != plan['immutable'][str(Path(__file__).resolve())]:
        raise RuntimeError('Experiment driver identity differs')
    actor_identity = read(args.output_dir/args.arm/'checkpoint_identity.json')
    checkpoint = Path(actor_identity['checkpoint'])
    if sha(checkpoint) != actor_identity['sha256']:
        raise RuntimeError('Checkpoint changed before traversal')
    from src.mujoco_warp_runtime import configure_runtime, verify_runtime
    configure_runtime()
    runtime = verify_runtime()
    validate_runtime_provenance(runtime)
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.utils.torch import configure_torch_backends
    from src.nan_diagnostics import install_nan_diagnostics
    from src.benchmarks.blind_loco.policy import load_policy, state_sha
    from src.benchmarks.blind_loco.runner import compiled_physics_sha, software_snapshot
    from src.benchmarks.him_traversal_runtime import make_cfg, evaluate_route

    out = args.output_dir/stage
    out.mkdir()
    record = {**scope,'status':'running','arm':args.arm,'seed':args.seed,'checkpoint':actor_identity,
              'protocol_sha256':plan['traversal_protocol_sha256'],'results':{},'runtime':runtime}
    write_json(out/'manifest.json',record)
    parent = read(plan['traversal_manifests'][str(args.seed)])
    env = None
    try:
        configure_torch_backends()
        software,_ = software_snapshot('cuda:0')
        if software != parent['software']:
            raise RuntimeError('Inference/physics/hardware differs from the matched traversal reference')
        actor, history, info = load_policy(checkpoint,'cuda:0')
        original = state_sha(actor)
        if (history != 5 or info['clip_actions'] != 100.0 or info['sha256'] != actor_identity['sha256']
                or info['agent_config_sha256'] != actor_identity['agent_config_sha256']):
            raise RuntimeError('Actor history, clip or weights differ')
        routes = terrain.routes()
        cfg = make_cfg(routes,args.seed,history)
        cfg.sim.nan_guard.enabled = True
        cfg.sim.nan_guard.output_dir = str(out/'nan_guard')
        env = ManagerBasedRlEnv(cfg,device='cuda:0')
        physics = compiled_physics_sha(env.sim.mj_model)
        if (physics != parent['compiled_physics_sha256'] or env.step_dt != terrain.STEP_DT
                or install_nan_diagnostics(env,task_id='HIM paired 4.0 traversal',log_dir=out) is None):
            raise ValueError('Original compiled geometry/timestep and detailed diagnostics are required')
        record.update(software=software,compiled_physics_sha256=physics,agent=info)
        for i,route in enumerate(routes):
            if route.name not in ROUTES:
                continue
            dest = out/route.name
            dest.mkdir()
            rows = evaluate_route(env,actor,route,i,args.seed,info['clip_actions'],dest,physics)
            if len(rows) != len(terrain.SPEEDS)*terrain.TRIALS_PER_CASE:
                raise RuntimeError('Missing trials from a fixed terrain case')
            write_json(dest/'trials.json',rows)
            record['results'][route.name] = {f:sha(dest/f) for f in ('trace.npz','trials.json')}
            write_json(out/'manifest.json',record)
        if set(record['results']) != set(ROUTES) or state_sha(actor) != original or sha(checkpoint) != info['sha256']:
            raise ValueError('Terrain trace population or policy identity differs')
        record.update(status='complete',policy_unchanged=True)
    except BaseException as exc:
        record.update(status='failed',error=str(exc))
        raise
    finally:
        if env is not None:
            env.close()
        write_json(out/'manifest.json',record)


def audit_terrain(plan, output):
    spec = spec_from_file_location('him_traversal_audit',plan['audit_script'])
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    comparison = {}
    for seed in terrain.SEEDS:
        checked = {}
        base_manifest = Path(plan['traversal_manifests'][str(seed)])
        for arm,path in [('reference',base_manifest.parent), *((a,output/f'traversal_{a}_{seed}') for a in ARMS)]:
            manifest = read(path/'manifest.json')
            if (manifest['status'] != 'complete' or manifest['seed'] != seed or manifest['policy_unchanged'] is not True
                    or manifest['protocol_sha256'] != plan['traversal_protocol_sha256']):
                raise ValueError('Incomplete terrain result or wrong layout')
            validate_runtime_provenance(manifest['runtime'])
            table = {}
            for route in [r for r in terrain.routes() if r.name in ROUTES]:
                hashes = manifest['results_sha256' if arm == 'reference' else 'results'][route.name]
                table.update(module.audit_route(path/route.name,route,seed,manifest['compiled_physics_sha256'],hashes))
            checked[arm] = table
        cases = {}
        for case in checked['control']:
            rows = {arm:table[case]['rows'] for arm,table in checked.items()}
            keys = {arm:[x['trial_key'] for x in trials] for arm,trials in rows.items()}
            if keys['mirror'] != keys['control'] or keys['mirror'] != keys['reference'] or \
                    len(set(keys['mirror'])) != terrain.TRIALS_PER_CASE:
                raise ValueError('Not a one-to-one terrain trial match to the frozen reference')
            n = len(rows['control'])
            counts = Counter((bool(x['success']),bool(y['success']))
                             for x,y in zip(rows['control'],rows['mirror'],strict=True))
            gain = (counts[False,True] - counts[True,False])/n
            cases[case] = {'trials':n,'successes':{
                a:sum(x['success'] for x in trials) for a,trials in rows.items()},
                'mirror_gain_vs_control':gain,'passed_in_mirror_only':counts[False,True],
                'passed_in_control_only':counts[True,False],
                'both_passed':counts[True,True],'both_failed':counts[False,False],
                'diagnostics':{a:v[case]['diagnostics'] for a,v in checked.items()}}
        comparison[str(seed)] = cases
    return comparison


def assess_screen(arms, comparisons):
    # Mechanism gate only. It never supersedes the frozen formal thresholds.
    expected_cells = {terrain.case_id(route,speed) for route in terrain.routes() if route.name in ROUTES
                      for speed in terrain.SPEEDS}
    if set(comparisons)!=set(map(str,terrain.SEEDS)) or any(set(layout)!=expected_cells for layout in comparisons.values()):
        raise ValueError('Mechanism decision requires both layouts and all paired cases')
    tracking_checks = {}
    for seed in terrain.SEEDS:
        m, c = [arms[a]['tracking'][str(seed)] for a in ('mirror','control')]
        tracking_checks[str(seed)] = {
            'linear_no_regression':m['macro']['linear_error']['error'] <= c['macro']['linear_error']['error'],
            'angular_no_regression':m['macro']['angular_error']['error'] <= c['macro']['angular_error']['error'],
            'survival_no_regression':m['overall_survival'] >= c['overall_survival'],
        }
    checks = {'rough_20deg_up_gain_ge_10pp_every_case':all(
        v['mirror_gain_vs_control'] >= .10 for layout in comparisons.values() for k,v in layout.items() if k.startswith(ROUTES[0])),
        'stairs_20cm_down_not_below_control_or_start_more_than_3pp':all(
        v['successes']['mirror'] >= max(v['successes']['control'],v['successes']['reference']) - .03*v['trials']
        for layout in comparisons.values() for k,v in layout.items() if k.startswith(ROUTES[1])),
        'all_28_nominal_posture_cases_pass':arms['mirror']['posture']['accepted'] is True and
            arms['mirror']['posture']['accepted_runs'] == 28,
        'tracking_and_survival_checks_pass':all(x for v in tracking_checks.values() for x in v.values()),
    }
    return {'mechanism_screen_passed':all(checks.values()),'checks':checks,'tracking_checks':tracking_checks}


def run_pair(plan,args):
    if args.output_dir.exists():
        raise FileExistsError('Do not start or retry an existing paired campaign')
    args.seed,args.max_wall_hours = 42,5.0  # Separate conservative GPU cap below; CPU verification also takes time.
    campaign = Campaign(args)

    def interrupt(signum,frame):
        raise RuntimeError(f'Signal {signum}; preserve the initial failed evidence, no retry')
    signal.signal(signal.SIGTERM,interrupt)
    signal.signal(signal.SIGINT,interrupt)
    with GPU_LOCK.open('a') as gpu, args.ledger.with_suffix('.lock').open('a') as budget:
        fcntl.flock(gpu,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fcntl.flock(budget,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if sha(args.plan) != args.plan_sha256:
            raise ValueError('Pair plan changed before locking')
        source,ledger = load_admission(plan,args)
        campaign.output.mkdir()
        campaign.owns_output = campaign.owns_ledger = True
        campaign.ledger,campaign.fingerprints,campaign.contract_sha = ledger,source,plan['contract_sha256']
        campaign.contract = read(args.contract)
        campaign.reused_artifacts = {**plan['immutable'],**plan['capacity_terminal_evidence'],str(args.plan):args.plan_sha256}
        ledger['candidate_configurations'].append(CANDIDATE_ID)
        write_json(campaign.output/'source_hashes.json',source)
        write_json(campaign.output/'plan_at_launch.json',plan)
        campaign.state.update(version=RELEASE_VERSION,algorithm_version='4.0',workflow='single_factor_actor_mirror_pair',
            completed_updates=START,checkpoint=plan['checkpoint'],preflight_complete=True,
            training_started=False, formal_goal_complete=False,arms={},selected_num_envs=ENVS)
        campaign.publish()
        spent_before = ledger['consumed_gpu_seconds']
        def gpu(stage,command,timeout_seconds):
            # Leave margin inside this campaign's measured reservation; Campaign
            # independently enforces the global allocation in every running stage.
            left = PAIR_GPU_CAP - (ledger['consumed_gpu_seconds'] - spent_before) - 60
            if left < 60:
                raise RuntimeError('Remaining pair reservation cannot fund a new stage')
            campaign.run(stage,command,timeout_seconds=min(timeout_seconds,left))
        try:
            capacity = read(plan['capacity_result'])
            commands = commands_for(ROOT,campaign.output,plan['checkpoint'],TARGET,tag='paired')
            for arm,command in commands.items():
                work = campaign.output/arm
                work.mkdir()
                campaign.state.update(active_arm=arm,training_started=True)
                row = capacity['arms'][arm]
                gpu(f'train_{arm}_{TARGET}',command,
                    (TARGET-START)*row['steady_iteration_seconds_p90'] + row['overhead_seconds'] + 180)
                run = Path(read(work/'run_directory.json')['run_dir'])
                checkpoint = run/f'model_{TARGET-1}.pt'
                completion, resume = read(run/'checkpoint_complete.json'),read(run/'params/resume.json')
                runtime = read(run/'params/runtime_rank0.json')
                validate_runtime_provenance(runtime)
                if (runtime['distribution_versions'] != read(plan['parent_runtime'])['distribution_versions']
                        or completion['checkpoint'] != str(checkpoint) or completion['sha256'] != sha(checkpoint)
                        or completion['completed_updates'] != TARGET or completion['nan_guard_enabled'] is not True
                        or completion['guard_class'] != 'TrainingNanGuard' or resume['checkpoint'] != plan['checkpoint']
                        or resume['checkpoint_sha256'] != plan['immutable'][plan['checkpoint']]
                        or resume['completed_iterations'] != START or resume['additional_iterations'] != PAIR_UPDATES
                        or resume['physical_state_restored'] is not False):
                    raise ValueError('Training completion, source or numerical evidence differs')
                campaign.run(f'verify_{arm}_{TARGET}',checkpoint_validation_command(sys.executable,checkpoint,TARGET,
                    plan['initial_state_proof'],use_epte_score=True),gpu=False,timeout_seconds=60)
                identity = {'checkpoint':str(checkpoint),'sha256':completion['sha256'],'completed_updates':TARGET,
                            'agent_config_sha256':sha(run/'params/agent.yaml')}
                write_json(work/'checkpoint_identity.json',identity)
                for path in (checkpoint,run/'params/agent.yaml',work/'checkpoint_identity.json'):
                    campaign.reused_artifacts[str(path)] = sha(path)
                campaign.state['arms'][arm] = {'identity':identity, 'tracking':{}}
                campaign.state['startup_verified'] = True
                campaign.publish()
            for arm,record in campaign.state['arms'].items():
                checkpoint = Path(record['identity']['checkpoint'])
                campaign.state['active_arm'] = arm
                # Use the original benchmark, separate per-arm directories and
                # common fixed test layouts, with exact SQLite/trace validation.
                for seed in terrain.SEEDS:
                    for tag in ('eval', 'traversal'):
                        if tag == 'traversal':
                            worker = [sys.executable,'-u',str(Path(__file__).resolve()),'--plan',str(args.plan),
                                      '--plan-sha256',args.plan_sha256,'--worker','--arm',arm,'--seed',str(seed)]
                            gpu(f'traversal_{arm}_{seed}',worker,120)
                            continue
                        stage = f'eval_{arm}_{seed}'; out = campaign.output/stage
                        gpu(stage,[sys.executable,'-u','-m','scripts.benchmark_him_tracking','run',
                            '--checkpoint',str(checkpoint),'--label',f'Go2 {RELEASE_VERSION} {arm} {TARGET}',
                            '--tests','512','--repeats','1','--batch-size','512','--seed',str(seed),
                            '--device','cuda:0','--output-dir',str(out)],285)
                        campaign.run(stage+'_verify',[sys.executable,'-m','scripts.benchmark_him_tracking','verify',str(out)],gpu=False)
                        validate_runtime_provenance(read(out/'runtime.json'))
                        from src.experiment_control.paper_tracking_goal import assess_benchmark
                        record['tracking'][str(seed)] = assess_benchmark(campaign.contract,out)
                        write_json(campaign.output/(stage+'_assessment.json'),record['tracking'][str(seed)])
                posture = f'posture_{arm}'; dest = campaign.output/posture
                gpu(posture,[sys.executable,'-u','-m','scripts.diagnose_flat_posture','--checkpoint',str(checkpoint),
                    '--cpu-reference',plan['posture_reference'],'--physical-reference-only','--output-dir',str(dest),
                    '--ledger',str(args.ledger),'--stage',posture,'--num-envs',str(ENVS)],135)
                post = read(dest/'posture_quality.json')
                if (post['schema'] != 'original-backend-nominal-posture-v2-onset' or post['status'] != 'collected'
                        or post['checkpoint_sha256'] != record['identity']['sha256'] or post['groups'] != 28
                        or len(post['runs']) != 28 or post['policy_unchanged'] is not True or post['num_envs'] != ENVS
                        or post['nan_guard_class'] != 'TrainingNanGuard' or post['cpu_reference_role'] != 'physical_model_and_reset_only'
                        or post['initial_state_check']['status'] != 'passed' or post['robot_drive_solver_check']['status'] != 'passed'):
                    raise RuntimeError('Incomplete posture/reset/diagnostics evidence')
                record['posture'] = {k:post[k] for k in ('accepted','accepted_runs','groups')}
                record['posture'].update(directory=str(dest),sha256=sha(dest/'posture_quality.json'))
                campaign.publish()
            for seed in terrain.SEEDS:
                pair = campaign.output/f'tracking_matched_{seed}'
                campaign.run(f'verify_paired_tracking_{seed}',[sys.executable,'-m','scripts.benchmark_him_tracking','compare',
                    str(campaign.output/f'eval_control_{seed}'),str(campaign.output/f'eval_mirror_{seed}'),
                    '--output-dir',str(pair)],gpu=False)
            comparisons = audit_terrain(plan,campaign.output)
            result = {'version':RELEASE_VERSION,'algorithm_version':'4.0','initial_checkpoint':plan['checkpoint'],'updates_per_arm':PAIR_UPDATES,
                'arm_coefficients':ARMS, 'arms':campaign.state['arms'],'matched_terrain':comparisons,
                **assess_screen(campaign.state['arms'],comparisons),'formal_goal_complete':False}
            write_json(campaign.output/'result.json',result)
            campaign.state.update(status='needs_diagnosis',stage='paired_actor_mirror_review',
                completed_updates=TARGET, finished=now(),result=str(campaign.output/'result.json'),
                result_sha256=sha(campaign.output/'result.json'))
            campaign.publish()
        except BaseException as exc:
            campaign.stop_child()
            campaign.state.update(status='failed',stage='paired_actor_mirror_failed',finished=now(),error=str(exc))
            campaign.publish()
            raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--plan-sha256', required=True)
    p.add_argument('--preflight-only', action='store_true')
    p.add_argument('--static-only', action='store_true')
    p.add_argument('--worker', action='store_true')
    p.add_argument('--arm', choices=tuple(ARMS))
    p.add_argument('--seed', type=int, choices=terrain.SEEDS)
    args=p.parse_args()
    require_server_workspace(ROOT)
    if sha(args.plan) != args.plan_sha256:
        raise ValueError('Unreviewed paired plan')
    plan=read(args.plan)
    args.output_dir=Path(plan['output'])
    args.contract,args.ledger=[args.output_dir.parent/f for f in ('goal_contract.json','gpu_ledger.json')]
    if args.worker:
        traversal_worker(plan,args)
    elif args.preflight_only or args.static_only:
        if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
            raise ValueError('The preflight must run with no visible CUDA device')
        sources=load_static(plan,args) if args.static_only else load_admission(plan,args)[0]
        cmd=commands_for(ROOT,args.output_dir,plan['checkpoint'],TARGET,tag='paired')
        validations={a:inspect_real_cli(argv,ARMS[a]) for a,argv in cmd.items()}
        print(json.dumps({'status':'passed','admission':'static_only_pending_capacity' if args.static_only else 'full',
            'used_gpu':False,'source_files':len(sources),'updates_each_arm':PAIR_UPDATES,'cli':validations}))
    else:
        run_pair(plan,args)


if __name__ == '__main__':
    main()
