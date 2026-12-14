"""Read-only acceptance audit for the three independently trained blind controllers.

This consumes the actual supervisor records, checkpoint lineage and frozen raw
trials; it neither launches work nor changes the native goal status.
"""
from __future__ import annotations

from src.experiment_control.server_runtime import candidate_capacity_available

import argparse
from collections import defaultdict
from contextlib import closing
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
from statistics import fmean, stdev

from scripts.run_lp_acrl_cycle import validate_runtime_provenance
from src.experiment_control.paper_tracking_goal import assess_benchmark
from src.experiment_control.server_runtime import validate_gpu_ledger_binding

FIRST_UPDATE = 501
BUDGET_LEDGER_TERMINAL = frozenset({'complete', 'failed', 'needs_diagnosis'})
COMMAND_VOLATILE = frozenset({'--agent.seed', '--env.scene.terrain.terrain-generator.seed',
                              '--total-iterations', '--agent.resume', '--checkpoint-file',
                              '--agent.run-name', '--log-root', '--run-directory-file',
                              '--env.sim.nan-guard.output-dir'})
MDP = 'mjlab.envs.mdp.observations.'
ACTOR_FUNCTIONS = frozenset({MDP+'builtin_sensor', MDP+'projected_gravity', MDP+'generated_commands',
                            MDP+'joint_pos_rel', MDP+'joint_vel_rel', MDP+'last_action',
                            'src.tasks.velocity.mdp.observations.phase_for_commanded_motion'})


def read(path):
    return json.loads(path.read_text())


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def declared_options(argv):
    require(len(argv) >= 5 and argv[1:4] == ['-u', '-m', 'scripts.train'] and argv[4] == 'Unitree-Go2-HIM-LP-ACRL',
            'Expected the registered server training entry')
    result = {}
    for arg in argv[5:]:
        if arg.startswith('--'):
            require(arg not in result and '=' not in arg, 'Duplicated or noncanonical training option')
            result[arg] = []
            option = arg
        else:
            require(bool(result), 'Unbound training option value')
            result[option].append(arg)
    return result


def one(options, name):
    values = options.get(name)
    require(isinstance(values, list) and len(values) == 1, f'Expected one value for {name}')
    return values[0]


def _training_inputs(params):
    # Compose YAML nodes instead of deserializing simulator enums and Python
    # function tags. Their names are evidence; no tags are executed.
    import yaml
    fields = lambda node: {key.value: value for key, value in node.value}
    env = fields(yaml.compose((params/'env.yaml').read_text(), Loader=yaml.SafeLoader))
    actor = fields(fields(env['observations'])['actor'])
    terms = fields(actor['terms'])
    functions = {}
    for name, term in terms.items():
        attrs = fields(term)
        tag = attrs['func'].tag
        prefix = 'tag:yaml.org,2002:python/name:'
        require(tag.startswith(prefix) and tag[len(prefix):] in ACTOR_FUNCTIONS, f'Non-blind actor term: {name}')
        functions[name] = tag[len(prefix):]
        if functions[name] == MDP+'builtin_sensor':
            require({k: v.value for k, v in fields(attrs['params']).items()} == {'sensor_name': 'robot/imu_ang_vel'},
                    'Actor builtin sensor must be the angular-velocity IMU')
    require(set(functions.values()) == ACTOR_FUNCTIONS and len(functions) == len(ACTOR_FUNCTIONS),
            'Actor inputs differ from the recorded blind HIM interface')
    agent = fields(yaml.compose((params/'agent.yaml').read_text(), Loader=yaml.SafeLoader))
    optim = fields(agent['algorithm'])
    terrain = fields(fields(env['scene'])['terrain'])
    sensor_guard = fields(fields(env['sim'])['nan_guard'])
    return {'seed': int(agent['seed'].value), 'resume': agent['resume'].value.lower() == 'true',
            'env_seed': int(env['seed'].value), 'terrain_seed': int(fields(terrain['terrain_generator'])['seed'].value),
            'environments': int(fields(env['scene'])['num_envs'].value), 'rollout_steps': int(agent['num_steps_per_env'].value),
            'epochs': int(optim['num_learning_epochs'].value), 'minibatches': int(optim['num_mini_batches'].value),
            'nan_guard': sensor_guard['enabled'].value.lower() == 'true', 'actor_terms': functions,
            'history_length': int(actor['history_length'].value)}


def audit_training_lineage(campaign, state, plan, cap):
    """Verify the fresh start and every recorded continuation up to a scored node."""
    campaign = Path(campaign).resolve(strict=True)
    root = Path(state['source_root']).resolve(strict=True)
    targets = [stage['completed_updates'] for stage in state['stages']]
    require(bool(targets) and targets[0] == FIRST_UPDATE and targets == sorted(set(targets))
            and targets == plan['milestones'][:len(targets)] and targets[-1] == state['completed_updates'] <= cap,
            'No complete prefix of the registered training milestones')
    seed, n = state['seed'], state['selected_num_envs']
    require(type(seed) is int and type(n) is int and n >= 12288 and plan['seed'] == seed
            and state['no_local_gpu'] is True and state['preflight_complete'] is True
            and state['startup_verified'] is True, 'Unverified seed, physical admission or training scale')
    completed, previous, recipe, blind = 0, None, None, None
    records = []
    for target, stage in zip(targets, state['stages'], strict=True):
        name = f'train_{target}'
        command = read(campaign/(name+'.command.json'))
        options = declared_options(command['argv'])
        require(Path(command['cwd']).resolve(strict=True) == root and command['CUDA_VISIBLE_DEVICES'] == '0'
                and state['exit_codes'].get(name) == state['exit_codes'].get(f'checkpoint_{target}') == 0,
                'Train or checkpoint validation did not succeed under the recorded supervisor')
        for option, expected in {'--agent.seed': seed, '--env.scene.terrain.terrain-generator.seed': seed,
                                 '--env.scene.num-envs': n, '--total-iterations': target,
                                 '--agent.num-steps-per-env': plan['rollout_steps'],
                                 '--agent.algorithm.num-learning-epochs': plan['optimizer_epochs'],
                                 '--agent.algorithm.num-mini-batches': plan['optimizer_minibatches'],
                                 '--enable-nan-guard': 'True'}.items():
            require(one(options, option) == str(expected), f'Training option disagrees: {option}')
        current_recipe = {k: v for k, v in options.items() if k not in COMMAND_VOLATILE}
        require(recipe is None or recipe == current_recipe, 'Training recipe changed across checkpoint segments')
        recipe = current_recipe
        registration = (campaign/name/'run_directory.json').resolve(strict=True)
        require(Path(one(options, '--run-directory-file')).resolve(strict=True) == registration,
                'Run-directory record differs from the supervisor command')
        run = Path(read(registration)['run_dir']).resolve(strict=True)
        log_root = Path(one(options, '--log-root')).resolve(strict=True)
        require(log_root == (root/'logs/rsl_rl').resolve(strict=True) and run.is_relative_to(log_root),
                'Run outside the declared training release log root')
        params = run/'params'
        require(read(params/'iteration_budget.json') == {'completed': completed, 'additional': target-completed,
                'start_iteration': completed, 'final_iteration': target-1, 'total': target},
                'Successful-update budget does not form a continuous lineage')
        resumed = previous is not None
        require(one(options, '--agent.resume') == str(resumed), 'Training must begin from an independent cold start')
        if not resumed:
            require('--checkpoint-file' not in options and not (params/'resume.json').exists(),
                    'Cold start has a predecessor checkpoint')
        else:
            resume = read(params/'resume.json')
            require(Path(one(options, '--checkpoint-file')).resolve(strict=True) == Path(previous['path'])
                    and resume['checkpoint'] == previous['path'] and resume['checkpoint_sha256'] == previous['sha256']
                    and resume['completed_iterations'] == resume['start_iteration'] == completed
                    and resume['total_iterations'] == target and resume['final_iteration'] == target-1
                    and resume['additional_iterations'] == target-completed,
                    'Resume record is not a continuation of this training seed')
        validate_runtime_provenance(read(params/'runtime_rank0.json'))
        data = _training_inputs(params)
        require(data['seed'] == data['env_seed'] == data['terrain_seed'] == seed and data['resume'] is resumed
                and (data['environments'], data['rollout_steps'], data['epochs'], data['minibatches']) ==
                (n, plan['rollout_steps'], plan['optimizer_epochs'], plan['optimizer_minibatches']) and data['nan_guard'],
                'Saved seed, diagnostics or training scale disagrees with the launch record')
        actor = {'terms': data['actor_terms'], 'history_length': data['history_length']}
        require(blind is None or blind == actor, 'Blind input contract changed across segments')
        blind = actor
        path = (run/f'model_{target-1}.pt').resolve(strict=True)
        marker = read(run/'checkpoint_complete.json')
        require(path == Path(stage['checkpoint']).resolve(strict=True) == Path(marker['checkpoint']).resolve(strict=True)
                and marker['completed_updates'] == target and marker['nan_guard_enabled'] is True
                and marker['guard_class'] == 'TrainingNanGuard' and digest(path) == marker['sha256'],
                'Durable checkpoint or numerical diagnostic identity differs')
        previous = {'path': str(path), 'sha256': marker['sha256'], 'completed_updates': target,
                    'agent_config_sha256': digest(params/'agent.yaml')}
        records.append(previous)
        completed = target
    require(Path(state['checkpoint']).resolve(strict=True) == Path(records[-1]['path']),
            'Campaign final weight differs from its lineage')
    require(len({r['sha256'] for r in records}) == len(records), 'Reused checkpoint within one lineage')
    return {'seed': seed, 'recipe': recipe, 'actor_input': blind, 'checkpoints': records}


def verified_sources(campaign):
    hashes = read(campaign/'source_hashes.json')
    require({'scripts/train.py', 'scripts/benchmark_him_tracking.py', 'src/benchmarks/him_tracking/runner.py',
             'src/benchmarks/him_tracking/protocol.py', 'src/tasks/velocity/rl/himactor.py',
             'src/nan_diagnostics.py', 'mujoco_warp.runtime.local.json'} <= hashes.keys(),
            'Training/evaluator source manifest is incomplete')
    root = (campaign/'source_at_launch').resolve(strict=True)
    for name, expected in hashes.items():
        rel = Path(name)
        require(not rel.is_absolute() and '..' not in rel.parts, 'Invalid archive path')
        path = (root/rel).resolve(strict=True)
        require(path.is_relative_to(root) and digest(path) == expected, f'Source archive differs: {name}')
    return hashes


def verify_ledger(ledger, contract, contract_sha):
    try:
        limit = validate_gpu_ledger_binding(ledger, contract, contract_sha)
    except RuntimeError as error:
        raise ValueError('GPU ledger is not bound to the frozen goal') from error
    configurations = ledger['candidate_configurations']
    require(len(configurations) == len(set(configurations)) and candidate_capacity_available(len(configurations), contract['limits']['major_candidate_training_configurations'], additional=0),
            'Training configuration budget exceeded or duplicated')
    times = []
    for job in ledger['jobs']:
        seconds = job['gpu_seconds']
        require(job['status'] in BUDGET_LEDGER_TERMINAL and type(seconds) in (int, float)
                and math.isfinite(seconds) and seconds >= 0, 'Unsettled or invalid GPU reservation')
        times.append(seconds)
    total = ledger['consumed_gpu_seconds']
    require(type(total) in (int, float) and math.isclose(total, math.fsum(times), rel_tol=0., abs_tol=1e-5)
            and 0. <= total and (limit is None or total <= limit),
            'Server GPU budget exceeded or ledger arithmetic differs')


def trial_identity_and_repeat_survival(directory):
    h = hashlib.sha256()
    with closing(sqlite3.connect((directory/'trials.sqlite').as_uri()+'?mode=ro&immutable=1', uri=True)) as db:
        previous = None
        for row in db.execute('SELECT condition,repeat,test,level,terrain,initial_sha,command_sha,failure '
                              'FROM trials ORDER BY condition,repeat,test'):
            require(previous != row[:3], 'Repeated trial identity')
            previous = row[:3]
            require('numerical' not in row[7].split(','), 'Unresolved numerical fault in evaluation')
            h.update((json.dumps(row[:7], separators=(',', ':'))+'\n').encode())
        repeat_survival = defaultdict(list)
        for condition, repeat, rate in db.execute('SELECT condition,repeat,AVG(survival) FROM trials '
                                                   'GROUP BY condition,repeat ORDER BY condition,repeat'):
            require(repeat == len(repeat_survival[condition]), 'Noncanonical evaluation repeat sequence')
            repeat_survival[condition].append(rate)
        overall = [x[0] for x in db.execute('SELECT AVG(survival) FROM trials GROUP BY repeat ORDER BY repeat')]
    return h.hexdigest(), dict(repeat_survival), overall


def audit_evaluation_evidence(directory, contract, proof, hashes, *, protocol, published):
    """Verify raw evidence at the explicit scale; only the caller can qualify a goal."""
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU audit requires CUDA_VISIBLE_DEVICES to be empty')
    directory = Path(directory).resolve(strict=True)
    m = read(directory/'manifest.json')
    require(m['protocol'] == protocol and m['software']['device'] == 'cuda:0' and m['batch_size'] == 512,
            'Wrong frozen evaluation protocol, scale or device')
    final = proof['checkpoints'][-1]
    checkpoint = m['checkpoint']
    require(checkpoint['path'] == final['path'] and checkpoint['sha256'] == final['sha256']
            and checkpoint['iteration'] == final['completed_updates']-1
            and checkpoint['history_length'] == proof['actor_input']['history_length']
            and checkpoint['agent_config_sha256'] == final['agent_config_sha256'],
            'Evaluated controller differs from the training lineage')
    for rel, expected_digest in (m['software']['source_sha256'] | m['software']['robot_asset_sha256']).items():
        # The snapshot also inventories the unused blind_loco CLI entry;
        # its source is verified by verify_run, not loaded by this evaluator.
        if rel != 'scripts/benchmark_blind_loco.py':
            require(hashes.get(rel) == expected_digest, f'Evaluator source differs from the launch archive: {rel}')
    runtime = validate_runtime_provenance(read(directory/'runtime.json'))
    from src.benchmarks.him_tracking.results import verify_run
    checked = verify_run(directory)
    assessed = assess_benchmark(contract, directory)
    population = len(protocol['conditions'])*protocol['tests_per_condition']*protocol['trials_per_test']
    require(checked['trials'] == assessed['total_trials'] == population and assessed == published,
            'Published assessment differs from the raw frozen result')
    inputs, repeat_survival, overall_repeats = trial_identity_and_repeat_survival(directory)
    return {'assessment': assessed, 'tracking_repeat_uncertainty': read(directory/'tracking_table.json'),
            'survival_repeats': repeat_survival, 'overall_survival_repeats': overall_repeats}, (
                m['protocol_sha256'], m['execution_sha256'], m['compiled_physics'], runtime, inputs)


def verify_formal_confirmation(contract_path, ledger_path, campaign_dirs):
    """Recompute the qualification and uncertainty; never write any artifact."""
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU audit requires CUDA_VISIBLE_DEVICES to be empty')
    contract_path, ledger_path = Path(contract_path), Path(ledger_path)
    contract = read(contract_path)
    expected = contract['evaluation']['formal']
    seeds = expected['independent_training_seeds']
    require((len(contract['tracking_targets']), contract['evaluation']['conditions'], expected['tests_per_condition'],
             expected['repeats'], tuple(seeds)) == (24, 18, 4096, 5, (42, 43, 44)), 'Unexpected formal goal contract')
    dirs = tuple(Path(d).resolve(strict=True) for d in campaign_dirs)
    require(len(dirs) == len(set(dirs)) == len(seeds), 'Need three distinct independent training campaigns')
    states = [read(d/'state.json') for d in dirs]
    require(sorted(s['seed'] for s in states) == seeds, 'Formal training seeds must be exactly 42, 43, and 44')
    for state in states:
        require(state['stage'] == 'single_training_seed_confirmation_complete' and state['status'] == 'needs_diagnosis'
                and state['child_pid'] is None and state.get('formal_single_seed', {}).get('formal_scale') is True,
                f"Training seed {state['seed']} has no finalized formal evaluation")
    # Avoid importing the numerical stack until there are three real candidates.
    from src.benchmarks.him_tracking.protocol import contract as tracking_protocol
    from scripts.run_lp_acrl_cycle import validate_checkpoint
    contract_sha = digest(contract_path)
    ledger = read(ledger_path)
    verify_ledger(ledger, contract, contract_sha)
    eval_seed = contract['evaluation']['screening']['evaluation_seeds'][0]
    protocol = json.loads(json.dumps(tracking_protocol(4096, 5, eval_seed)))
    formal_population = 18*4096*5
    require(len(protocol['conditions']) == 18, 'Formal evaluation condition catalogue changed')
    recipe, source_fingerprints, frozen_execution = None, None, None
    all_checkpoints, by_seed, lineage = set(), {}, {}
    for campaign, state in zip(dirs, states, strict=True):
        plan = read(campaign/'plan.json')
        require(plan['contract_sha256'] == contract_sha and plan['version'] == state['version']
                and state['all_failures_retained'] is True, 'Different goal, training version or failure retention')
        hashes = verified_sources(campaign)
        require(source_fingerprints is None or source_fingerprints == hashes, 'Training sources differ across seeds')
        source_fingerprints = hashes
        cap = contract['limits']['successful_updates_per_formal_run']
        proof = audit_training_lineage(campaign, state, plan, cap)
        current_recipe = (state['version'], proof['recipe'], proof['actor_input'])
        require(recipe is None or recipe == current_recipe, 'Training recipe differs across independent seeds')
        recipe = current_recipe
        checkpoints = {r['sha256'] for r in proof['checkpoints']}
        require(not all_checkpoints.intersection(checkpoints), 'Training campaigns share a checkpoint')
        all_checkpoints.update(checkpoints)
        final = proof['checkpoints'][-1]
        updates = final['completed_updates']
        health = validate_checkpoint(final['path'], updates, mini_batches=plan['optimizer_minibatches'],
                                     epochs=plan['optimizer_epochs'], rollout_steps=plan['rollout_steps'],
                                     initial_state_proof=campaign/'admission/result.json')
        require(health['checkpoint_sha256'] == final['sha256'], 'Checkpoint changed during the CPU numerical audit')
        tag = f'eval_{updates}_seed{eval_seed}_formal'
        expected_jobs = {f'train_{cp["completed_updates"]}' for cp in proof['checkpoints']} | {tag}
        completed_jobs = [j['name'] for j in ledger['jobs'] if Path(j['campaign']).resolve() == campaign and j['status']=='complete']
        require(all(completed_jobs.count(name) == 1 for name in expected_jobs), 'Missing or duplicated GPU accounting for training/formal jobs')
        require(state['exit_codes'].get(tag) == state['exit_codes'].get(tag+'_verify') == 0,
                'Formal evaluation or frozen verifier did not exit successfully')
        scored, same_eval = audit_evaluation_evidence(campaign/tag, contract, proof, hashes, protocol=protocol,
                                                     published=state['formal_single_seed'])
        require(scored['assessment']['formal_scale'] is True
                and scored['assessment']['total_trials'] == formal_population, 'Incomplete formal trial population')
        require(frozen_execution is None or frozen_execution == same_eval, 'Formal execution or trial identities differ across seeds')
        frozen_execution = same_eval
        seed = state['seed']
        by_seed[seed] = scored
        lineage[seed] = {'campaign': str(campaign), 'checkpoints': proof['checkpoints'], 'finite_checkpoint_audit': health}
    per_seed = [by_seed[s]['assessment'] for s in seeds]
    columns = ('linear_error', 'angular_error')
    scores = {m: [r['macro'][m]['error'] for r in per_seed] for m in columns}
    scores['overall_survival'] = [r['overall_survival'] for r in per_seed]
    across = {metric: {'mean': fmean(values), 'sample_std': stdev(values), 'values_by_training_seed': values}
              for metric, values in scores.items()}
    cell_by_seed = [{(r['condition'], r['metric']): r['error'] for r in s['cell_checks']} for s in per_seed]
    per_cell = []
    for condition, metric in cell_by_seed[0]:
        values = [cells[condition, metric] for cells in cell_by_seed]
        per_cell.append({'condition': condition, 'metric': metric, 'mean': fmean(values), 'sample_std': stdev(values),
                         'values_by_training_seed': values})
    return {'formal_goal_complete': all(r['numerical_thresholds_passed'] for r in per_seed),
            'goal_contract_sha256': contract_sha, 'training_seeds': seeds, 'trials_per_training_seed': formal_population,
            'training_version': recipe[0], 'training_lineages': lineage, 'blind_input': recipe[2], 'by_seed': by_seed,
            'uncertainty_across_training_seeds': across, 'per_cell_across_training_seeds': per_cell,
            'gpu_hours': ledger['consumed_gpu_seconds']/3600, 'tracked_trial_identity_sha256': frozen_execution[-1],
            'qualification': 'Within-seed evaluation repeats and between-seed sample standard deviations are distinct, not a cross-platform superiority claim. Go2/MuJoCo is not the paper’s Aliengo/IsaacGym setup.'}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--contract', type=Path, required=True)
    p.add_argument('--ledger', type=Path, required=True)
    p.add_argument('campaign_dirs', type=Path, nargs=3)
    args = p.parse_args(argv)
    print(json.dumps(verify_formal_confirmation(args.contract, args.ledger, args.campaign_dirs),
                     ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
