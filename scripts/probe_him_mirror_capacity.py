"""Measure complete-update capacity for the Go2 pure actor-reflection ablation.

Uses the real, frozen training entry point and the existing campaign locks and
ledger. Capacity weights are never promoted to the paired training experiment.
"""
from __future__ import annotations

from src.experiment_control.server_runtime import candidate_capacity_available

import argparse
import fcntl
from importlib import metadata
import json
import math
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import sys

from scripts.continue_blind_locomotion_campaign import checkpoint_validation_command
from scripts.run_blind_locomotion_campaign import Campaign, campaign_source_paths
from scripts.run_lp_acrl_cycle import now, sha, validate_runtime_provenance, validate_selected_runtime, write_json
from src.experiment_control.blind_campaign import training_command
from src.experiment_control.blind_training import validate_blind_actor_config
from src.experiment_control.server_runtime import GPU_LOCK, require_server_workspace

ROOT = Path(__file__).resolve().parents[1]
ARMS = {"mirror": 0.1, "control": 0.0}
CHUNK = 4096
START, PROBE_UPDATES, PAIR_UPDATES = 18001, 24, 1000
ENVS, STEPS, EPOCHS, MINIBATCHES = 16384, 24, 5, 8
PAIR_GPU_CAP = 4.5 * 3600
# Same-scale measured startup to resume was 435–592 s. Leave time for all
# 24 complete updates and checkpoint exit without changing the numerical recipe.
PROBE_WALL_HOURS = 0.63
PER_ARM_TIMEOUT = 1050
RELEASE_VERSION = '4.1'
# Reserve the evaluation workload for both arms even if an early estimate looks better.
# Historical nominal tracking: 173.25/163.19 s; posture: 71.79 s; each focused
# traversal layout: ~41 s. Use 2 x (2 x 190 + 85 + 2 x 80) plus shared margin.
EVAL_RESERVE_SECONDS = 1350
PATH_FLAGS = {"--agent.run-name", "--total-iterations", "--checkpoint-file", "--log-root",
              "--run-directory-file", "--env.sim.nan-guard.output-dir"}
MIRROR_FLAGS = {"--agent.algorithm.actor-mirror-loss-coef", "--agent.algorithm.actor-mirror-chunk-size"}


def read(path):
    return json.loads(Path(path).read_text())


def commands_for(root, output, checkpoint, target, *, tag):
    return {
        arm: training_command(sys.executable, root, output / arm, target,
                              f"Go2-HIM-{RELEASE_VERSION}-{tag}-{arm}-env16384-seed42",
                              num_envs=ENVS, seed=42, checkpoint=Path(checkpoint))
        + ["--agent.algorithm.actor-mirror-loss-coef", str(coef),
           "--agent.algorithm.actor-mirror-chunk-size", str(CHUNK)]
        for arm, coef in ARMS.items()
    }


def recipe_args(command, *, exclude):
    parts = command[5:]
    flags = dict(zip(parts[::2], parts[1::2], strict=True))
    if len(flags) * 2 != len(parts) or not all(flag.startswith("--") for flag in flags):
        raise ValueError("Duplicate or malformed training flag")
    return command[1:5], {key: value for key, value in flags.items() if key not in exclude}


def inspect_real_cli(cmd, expected_coefficient):
    # In a CPU-only subprocess, stop only at the entry point's launch boundary;
    # use the actual registry and Tyro parser rather than a separate mock CLI.
    from scripts import train
    from src.tasks.velocity.rl.go2_reflection import ACTOR_TERMS
    captured = []

    def validate(task_id, args):
        env, agent = args.env, args.agent
        env.validate_task_geometry()
        terms = validate_blind_actor_config(env)
        actor = env.observations['actor']
        assert tuple(terms) == ACTOR_TERMS and actor.history_length == 5 and not actor.flatten_history_dim
        assert all(term.scale is None and term.clip is None for term in actor.terms.values())
        action = env.actions['joint_pos']
        assert action.scale == .25 and action.use_default_offset and action.clip is None
        assert args.enable_nan_guard is True and env.sim.nan_guard.buffer_size == 200
        assert env.sim.nan_guard.max_envs_to_dump == 5 and agent.clip_actions == 100.0
        assert env.scene.num_envs == ENVS and agent.num_steps_per_env == STEPS
        assert agent.algorithm.num_learning_epochs == EPOCHS and agent.algorithm.num_mini_batches == MINIBATCHES
        assert agent.algorithm.actor_mirror_loss_coef == expected_coefficient
        assert agent.algorithm.actor_mirror_chunk_size == CHUNK
        assert env.lp_acrl.sampling == 'adaptive' and agent.resume and args.checkpoint_file
        assert agent.logger == 'tensorboard' and getattr(agent.algorithm, 'symmetry_cfg') is None
        captured.append({"task": task_id, "actor_fields": list(terms), "history_length": actor.history_length,
                         "total_iterations": args.total_iterations, "actor_loss_coef": expected_coefficient,
                         "action_scale": action.scale, "actor_names_have_no_terrain_or_velocity_truth": True})

    old_argv, old_launch = sys.argv, train.launch_training
    try:
        train.launch_training = validate
        sys.argv = ["scripts/train.py", *cmd[4:]]
        train.main()
    finally:
        sys.argv, train.launch_training = old_argv, old_launch
    if len(captured) != 1:
        raise RuntimeError("Training parser did not yield exactly one reviewed configuration")
    return captured[0]


def closure(root):
    return {str(p.relative_to(root)) for p in campaign_source_paths(capture_posture=True)} | {
        'scripts/probe_him_mirror_capacity.py', 'scripts/continue_blind_locomotion_campaign.py',
    }


def validate_plan(plan, *, output):
    if (sha(output.parent / 'goal_contract.json') != plan['contract_sha256'] or
            Path(plan['contract']) != output.parent/'goal_contract.json' or
            Path(plan['ledger']) != output.parent/'gpu_ledger.json' or
            Path(plan['output']) != output or Path(plan['source_root']) != ROOT):
        raise ValueError('Plan/goal/output identity differs')
    if plan['version'] != RELEASE_VERSION or ROOT.name != RELEASE_VERSION:
        raise ValueError('Capacity release version differs from the reviewed extension')
    previous = read(plan['previous_state'])
    failed = read(plan['previous_capacity_state'])
    startup = read(plan['restore_startup_basis'])
    basis = [row['resumed_gated_startup_seconds'] for row in startup['historical_identical_scale']]
    if (failed['status'] != 'failed' or failed['version'] != '4.0' or not basis
            or min(basis) <= 425 or max(basis) + PROBE_UPDATES * 8 + 90 >= PER_ARM_TIMEOUT):
        raise ValueError('New capacity limits require the retained initial failure and startup evidence')
    if (previous['version'] != '3.7' or previous['status'] != 'needs_diagnosis'
            or previous['stage'] != 'slope_direction_review' or previous['checkpoint'] != plan['checkpoint']):
        raise ValueError('No matching terminal 3.7 diagnosis')
    for pid in (previous['driver_pid'], previous['child_pid'], failed['driver_pid'], failed['child_pid']):
        if pid is not None and Path(f'/proc/{pid}').exists():
            raise ValueError('Previous pipeline still has a live process')
    if any((parent/marker).exists() for parent in (Path(plan['previous_state']).parent, output.parent, output)
           for marker in ('PAUSE', 'STOP')):
        raise ValueError('Explicit run hold')
    manifest = Path(plan['source_manifest'])
    if sha(manifest) != plan['source_manifest_sha256']:
        raise ValueError('Release manifest bytes differ')
    source = read(manifest)
    if set(source) != closure(ROOT) or any(sha(ROOT/f) != h for f,h in source.items()):
        raise ValueError('Frozen source file set or bytes differ')
    immutable = plan['immutable_inputs']
    cp = Path(plan['checkpoint'])
    required = {str(cp), str(cp.parent/'checkpoint_complete.json'), str(cp.parent/'params/agent.yaml'),
                str(cp.parent/'params/env.yaml'), str(cp.parent/'params/runtime_rank0.json'),
                str(plan['previous_state']), str(plan['original_command']), str(plan['initial_state_proof']),
                str(plan['previous_capacity_state']), str(plan['restore_startup_basis'])}
    if not required <= immutable.keys() or any(sha(p) != h for p,h in immutable.items()):
        raise ValueError('Reviewed source checkpoint or proof differs')
    completion = read(cp.parent/'checkpoint_complete.json')
    if (completion['checkpoint'] != str(cp) or completion['sha256'] != immutable[str(cp)]
            or completion['completed_updates'] != START or completion['nan_guard_enabled'] is not True
            or completion['guard_class'] != 'TrainingNanGuard'):
        raise ValueError('Mismatch in initial checkpoint durable evidence')
    validate_selected_runtime(ROOT/'mujoco_warp.runtime.local.json')
    runtime = read(cp.parent/'params/runtime_rank0.json')
    validate_runtime_provenance(runtime)
    if {p:metadata.version(p) for p in runtime['distribution_versions']} != runtime['distribution_versions']:
        raise ValueError('Training package versions differ from the initial checkpoint')
    contract, ledger = read(plan['contract']), read(plan['ledger'])
    limits = contract['limits']
    remaining = ledger['limit_gpu_seconds'] - ledger['consumed_gpu_seconds']
    if (ledger['contract_sha256'] != plan['contract_sha256']
            or ledger['limit_gpu_seconds'] != limits['server_gpu_hours'] * 3600
            or START + PAIR_UPDATES > limits['successful_updates_per_formal_run']
            or any(j['status'] == 'running' for j in ledger['jobs'])
            or remaining < (PAIR_GPU_CAP + PROBE_WALL_HOURS * 3600)
            or not candidate_capacity_available(len(ledger['candidate_configurations']), limits['major_candidate_training_configurations'])):
        raise ValueError('Existing GPU/candidate budget cannot cover this proposed experiment')
    cmds = commands_for(ROOT, output, cp, START + PROBE_UPDATES, tag='capacity')
    original = recipe_args(read(plan['original_command'])['argv'], exclude=PATH_FLAGS)
    if any(recipe_args(command, exclude=PATH_FLAGS|MIRROR_FLAGS) != original for command in cmds.values()):
        raise ValueError('New training arguments differ from the original numerical recipe')
    if recipe_args(cmds['mirror'], exclude=PATH_FLAGS|{'--agent.algorithm.actor-mirror-loss-coef'}) != recipe_args(
            cmds['control'], exclude=PATH_FLAGS|{'--agent.algorithm.actor-mirror-loss-coef'}):
        raise ValueError('Paired arms differ in more than the predeclared mechanism')
    return source, immutable, ledger, cmds, runtime


def parse_capacity(log, telemetry, elapsed, *, arm):
    text = log.read_text()
    iterations = [float(x) for x in re.findall(r'Iteration time:\s*([\d.]+)s', text)]
    if len(iterations) != PROBE_UPDATES or not all(math.isfinite(v) and v > 0 for v in iterations):
        raise ValueError(f'Expected {PROBE_UPDATES} measured full updates, got {len(iterations)}')
    learning = [float(v) for v in re.findall(r'Learning time:\s*([\d.]+)s', text)]
    collection = [float(v) for v in re.findall(r'Collection time:\s*([\d.]+)s', text)]
    mem = [(int(row[1]), int(row[2]), int(row[3])) for line in telemetry.read_text().splitlines()
           if len(row := line.split(',')) == 5 and all(field.strip().isdigit() for field in row[1:4])]
    if len(mem) < PROBE_UPDATES or len({total for _,_,total in mem}) != 1 or not any(used for _,used,_ in mem):
        raise ValueError('No matched GPU capacity series')
    observed_mirror = [float(v) for v in re.findall(r'actor_mirror[^:\n]*:\s*([\d.e+-]+)', text)]
    if (arm == 'mirror' and (len(observed_mirror) != PROBE_UPDATES or not all(
            math.isfinite(v) and v > 0 for v in observed_mirror))) or (arm == 'control' and observed_mirror):
        raise ValueError('Mirror path logging differs from parsed loss contract')
    # Ignore the first four iterations for an estimate of steady state, retain
    # their full GPU time in non-iteration startup/save/guard/exit overhead.
    stable = iterations[4:]
    return {'arm': arm, 'samples': len(mem), 'peak_mib': max(used for _,used,_ in mem),
            'capacity_mib': mem[0][2], 'utilization_percent_median_active': statistics.median(
                [util for util,used,_ in mem if used]), 'iteration_times': iterations,
            'steady_iteration_seconds_median': statistics.median(stable),
            'steady_iteration_seconds_p90': statistics.quantiles(stable,n=10,method='inclusive')[8],
            'collection_seconds_median': statistics.median(collection[4:]) if len(collection)==PROBE_UPDATES else None,
            'learning_seconds_median': statistics.median(learning[4:]) if len(learning)==PROBE_UPDATES else None,
            'median_environment_steps_per_second': ENVS * STEPS / statistics.median(stable),
            'actor_mirror_loss': observed_mirror, 'gpu_seconds': elapsed,
            'overhead_seconds': max(0.,elapsed-sum(stable))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--plan-sha256', required=True)
    p.add_argument('--preflight-only', action='store_true')
    args = p.parse_args()
    require_server_workspace(ROOT)
    if sha(args.plan) != args.plan_sha256:
        raise ValueError('Unreviewed 4.0 admission plan')
    plan = read(args.plan)
    args.output_dir = Path(plan['output'])
    args.ledger, args.contract = Path(plan['ledger']), Path(plan['contract'])
    args.seed, args.max_wall_hours = 42, PROBE_WALL_HOURS
    if args.output_dir.exists():
        raise FileExistsError('Review the earlier capacity output; never overwrite it')
    _, _, _, cmds, _ = validate_plan(plan,output=args.output_dir)
    if args.preflight_only:
        if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
            raise ValueError('Preflight parser must use CPU-only environment')
        records = {arm:inspect_real_cli(cmd, ARMS[arm]) for arm,cmd in cmds.items()}
        print(json.dumps({'status':'passed','mode':'CPU real CLI + source + dependency + checkpoint identity',
                          'arms':records,'argv':cmds, 'plan_sha256':args.plan_sha256},indent=2))
        return

    def interrupted(signum, frame):
        raise RuntimeError(f'Signal {signum}; preserve capacity failure, no retry')
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    job = Campaign(args)
    with GPU_LOCK.open('a') as gpu, args.ledger.with_suffix('.lock').open('a') as budget:
        fcntl.flock(gpu, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(budget, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if sha(args.plan) != args.plan_sha256:
            raise ValueError('Plan changed before GPU reservation')
        source, immutable, ledger, commands, parent_runtime = validate_plan(plan,output=job.output)
        job.output.mkdir()
        job.owns_output = job.owns_ledger = True
        job.ledger, job.fingerprints, job.contract_sha = ledger,source,plan['contract_sha256']
        job.reused_artifacts = {**immutable, str(args.plan):args.plan_sha256,
                                plan['source_manifest']:plan['source_manifest_sha256']}
        write_json(job.output/'source_hashes.json',source)
        write_json(job.output/'plan_at_launch.json',plan)
        job.state.update(version=RELEASE_VERSION,algorithm_version='4.0',workflow='full_training_update_capacity',completed_updates=START,
                         capacity_only=True,checkpoint=plan['checkpoint'],preflight_complete=True,arms={})
        job.publish()
        try:
            job.run('verify_parent',checkpoint_validation_command(sys.executable,plan['checkpoint'],START,
                    plan['initial_state_proof'],use_epte_score=True),gpu=False,timeout_seconds=60)
            for arm, command in commands.items():
                stage = 'capacity_'+arm
                (job.output/arm).mkdir()
                job.run(stage,command,timeout_seconds=PER_ARM_TIMEOUT)
                directory = Path(read(job.output/arm/'run_directory.json')['run_dir'])
                params = directory/'params'
                resumed = read(params/'resume.json')
                expected_digest = immutable[plan['checkpoint']]
                if (resumed['checkpoint_sha256'] != expected_digest or resumed['completed_iterations'] != START
                        or resumed['total_iterations'] != START+PROBE_UPDATES
                        or resumed['additional_iterations'] != PROBE_UPDATES or resumed['physical_state_restored'] is not False):
                    raise RuntimeError('Capacity did not resume the reviewed learned state')
                runtime = read(params/'runtime_rank0.json')
                validate_runtime_provenance(runtime)
                if runtime['distribution_versions'] != parent_runtime['distribution_versions'] or runtime['device'] != 'cuda:0':
                    raise RuntimeError('Capacity process dependency or device identity differs')
                completion = read(directory/'checkpoint_complete.json')
                final = directory/f'model_{START+PROBE_UPDATES-1}.pt'
                if (completion['checkpoint'] != str(final) or completion['sha256'] != sha(final)
                        or completion['completed_updates'] != START+PROBE_UPDATES or completion['nan_guard_enabled'] is not True
                        or completion['guard_class'] != 'TrainingNanGuard'):
                    raise RuntimeError('Incomplete numerical guard / successful-update proof')
                job.run('verify_'+arm,checkpoint_validation_command(sys.executable,final,START+PROBE_UPDATES,
                        plan['initial_state_proof'],use_epte_score=True),gpu=False,timeout_seconds=60)
                job.state['arms'][arm] = parse_capacity(job.output/(stage+'.log'),job.output/(stage+'.gpu.csv'),
                                                       job.ledger['jobs'][-1]['gpu_seconds'],arm=arm)
                job.state['arms'][arm].update(log_directory=str(directory),not_a_training_parent=True)
                job.state['startup_verified'] = True
                job.publish()
            rows = job.state['arms']
            predicted = sum(PAIR_UPDATES*r['steady_iteration_seconds_p90'] + r['overhead_seconds']
                            for r in rows.values()) + EVAL_RESERVE_SECONDS
            remaining = job.ledger['limit_gpu_seconds']-job.ledger['consumed_gpu_seconds']
            headroom = min(r['capacity_mib']-r['peak_mib'] for r in rows.values())
            result = {'schema':'go2-mirror-capacity-v1','version':RELEASE_VERSION,'algorithm_version':'4.0','initial_checkpoint':plan['checkpoint'],
                'initial_updates':START,'updates_per_probe':PROBE_UPDATES,'arms':rows,'environments':ENVS,
                'rollout':STEPS,'epochs':EPOCHS,'minibatches':MINIBATCHES,'observed_headroom_mib':headroom,
                'projected_gpu_seconds_complete_pair':predicted,'eval_reserve_seconds':EVAL_RESERVE_SECONDS,
                'pair_reservation_cap_seconds':PAIR_GPU_CAP,'remaining_gpu_seconds':remaining,
                'supports_paired_launch':bool(predicted <= min(PAIR_GPU_CAP,remaining) and headroom>=512),
                'estimate_rule':'sum(1000 x steady p90 iteration seconds + measured startup/exit overhead) + 1350 s evaluation reserve',
                'source_hashes_sha256':sha(job.output/'source_hashes.json'),'capacity_checkpoints_never_promoted':True,
                'conservative_headroom_floor_mib':512,'formal_goal_complete':False}
            write_json(job.output/'result.json',result)
            job.state.update(status='needs_diagnosis',stage='mirror_capacity_review',finished=now(),
                             result=str(job.output/'result.json'),result_sha256=sha(job.output/'result.json'))
            job.publish()
        except BaseException as exc:
            job.stop_child()
            job.state.update(status='failed',stage='mirror_capacity_failed',finished=now(),error=str(exc))
            job.publish()
            raise


if __name__ == '__main__':
    main()
