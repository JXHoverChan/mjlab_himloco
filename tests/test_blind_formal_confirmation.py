"""CPU evidence tests; fixture metadata never qualifies as a real formal run."""
import hashlib
import json
from pathlib import Path
import sqlite3

import pytest

from scripts.run_lp_acrl_cycle import EXPECTED_RUNTIME
from scripts.verify_blind_formal_confirmation import (
    ACTOR_FUNCTIONS, MDP, audit_training_lineage, trial_identity_and_repeat_survival,
    verify_formal_confirmation, verify_ledger,
)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def training_fixture(tmp_path):
    source, campaign = tmp_path/'release', tmp_path/'campaign'
    seed, envs, prev = 42, 16384, 0
    stages, codes, markers, params = [], {}, [], []
    for update in (501, 2001):
        work = campaign/f'train_{update}'
        logs = source/'logs/rsl_rl'
        run = logs/f'run_{update}'
        p = run/'params'
        p.mkdir(parents=True)
        argv = ['/opt/venv/bin/python', '-u', '-m', 'scripts.train', 'Unitree-Go2-HIM-LP-ACRL']
        for k, v in {'--agent.seed': seed, '--env.scene.terrain.terrain-generator.seed': seed,
                     '--env.scene.num-envs': envs, '--total-iterations': update, '--agent.resume': prev != 0,
                     '--agent.num-steps-per-env': 24, '--agent.algorithm.num-learning-epochs': 5,
                     '--agent.algorithm.num-mini-batches': 8, '--enable-nan-guard': True,
                     '--run-directory-file': work/'run_directory.json', '--log-root': logs,
                     '--reward-profile': 'planar_v3_balanced_yaw'}.items():
            argv.extend([k, str(v)])
        if prev:
            record = markers[-1]
            argv.extend(['--checkpoint-file', record['checkpoint']])
            write(p/'resume.json', dict(checkpoint=record['checkpoint'], checkpoint_sha256=record['sha256'],
                   completed_iterations=prev, start_iteration=prev, total_iterations=update,
                   final_iteration=update-1, additional_iterations=update-prev))
        write(campaign/f'train_{update}.command.json', dict(argv=argv, cwd=str(source), CUDA_VISIBLE_DEVICES='0'))
        write(work/'run_directory.json', {'run_dir': str(run)})
        write(p/'iteration_budget.json', dict(completed=prev, additional=update-prev,
                                             start_iteration=prev, final_iteration=update-1, total=update))
        write(p/'runtime_rank0.json', EXPECTED_RUNTIME)
        (p/'agent.yaml').write_text(f'seed: {seed}\nresume: {str(prev != 0).lower()}\nnum_steps_per_env: 24\n'
                                   'algorithm: {num_learning_epochs: 5, num_mini_batches: 8}\n')
        obs = '\n'.join(f'      term_{i}:\n        func: !!python/name:{f} \'\'\n        params: '
                       + ('{sensor_name: robot/imu_ang_vel}' if f == MDP+'builtin_sensor' else '{}')
                       for i, f in enumerate(sorted(ACTOR_FUNCTIONS)))
        (p/'env.yaml').write_text(f'seed: {seed}\nscene:\n  num_envs: {envs}\n  terrain:\n'
                                 f'    terrain_generator: {{seed: {seed}}}\n'
                                 f'sim: {{nan_guard: {{enabled: true}}}}\nobservations:\n  actor:\n'
                                 f'    history_length: 5\n    terms:\n{obs}\n')
        weight = run/f'model_{update-1}.pt'
        weight.write_bytes(f'unit-test-marker-{update}'.encode())
        mark = {'checkpoint': str(weight), 'sha256': hashlib.sha256(weight.read_bytes()).hexdigest(),
                'completed_updates': update, 'nan_guard_enabled': True, 'guard_class': 'TrainingNanGuard'}
        write(run/'checkpoint_complete.json', mark)
        markers.append(mark)
        params.append(p)
        stages.append({'completed_updates': update, 'checkpoint': str(weight)})
        codes.update({f'train_{update}': 0, f'checkpoint_{update}': 0})
        prev = update
    return campaign, dict(source_root=str(source), seed=seed, selected_num_envs=envs,
                          stages=stages, exit_codes=codes, completed_updates=prev, checkpoint=stages[-1]['checkpoint'],
                          no_local_gpu=True, preflight_complete=True, startup_verified=True), dict(
                          milestones=[501, 2001, 5401], seed=seed, rollout_steps=24, optimizer_epochs=5,
                          optimizer_minibatches=8), params


def test_training_lineage_binds_cold_start_then_exact_resume(tmp_path):
    campaign, state, plan, _ = training_fixture(tmp_path)
    actual = audit_training_lineage(campaign, state, plan, 30001)
    assert actual['seed'] == 42
    assert [x['completed_updates'] for x in actual['checkpoints']] == [501, 2001]
    assert actual['actor_input']['history_length'] == 5
    assert set(actual['actor_input']['terms'].values()) == ACTOR_FUNCTIONS


@pytest.mark.parametrize('defect,reason', [
    ('warm_start', 'cold start'), ('cross_seed_resume', 'not a continuation'),
    ('terrain_observation', 'Non-blind actor term'), ('wrong_seed', 'Saved seed'),
    ('tampered_checkpoint', 'Durable checkpoint'), ('changed_recipe', 'recipe changed'),
])
def test_training_lineage_rejects_invalid_ancestry_or_configuration(tmp_path, defect, reason):
    campaign, state, plan, params = training_fixture(tmp_path)
    if defect == 'warm_start':
        cmd = campaign/'train_501.command.json'
        r = json.loads(cmd.read_text()); r['argv'][r['argv'].index('--agent.resume')+1] = 'True'; write(cmd, r)
    elif defect == 'cross_seed_resume':
        r = json.loads((params[-1]/'resume.json').read_text()); r['checkpoint_sha256'] = 'c'*64
        write(params[-1]/'resume.json', r)
    elif defect in ('terrain_observation', 'wrong_seed'):
        path = params[-1]/'env.yaml'
        before, after = (MDP+'joint_pos_rel', MDP+'height_scan') if defect == 'terrain_observation' else ('seed: 42', 'seed: 43')
        path.write_text(path.read_text().replace(before, after, 1))
    elif defect == 'tampered_checkpoint':
        Path(state['checkpoint']).write_bytes(b'wrong checkpoint')
    else:
        cmd = campaign/'train_2001.command.json'
        r = json.loads(cmd.read_text()); r['argv'][r['argv'].index('--reward-profile')+1] = 'planar_v3'; write(cmd, r)
    with pytest.raises(ValueError, match=reason):
        audit_training_lineage(campaign, state, plan, 30001)


def formal_contract():
    return {'tracking_targets': [None]*24, 'evaluation': {'conditions': 18, 'formal': {'tests_per_condition': 4096,
            'repeats': 5, 'independent_training_seeds': [42, 43, 44]}}, 'limits': {
            'server_gpu_hours': 120, 'major_candidate_training_configurations': 8}}


def test_repeated_campaign_or_screening_cannot_qualify(tmp_path, monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    contract = tmp_path/'contract.json'
    write(contract, formal_contract())
    dirs = [tmp_path/f'run_{i}' for i in (42, 43, 44)]
    for seed, d in zip((42, 43, 44), dirs, strict=True):
        write(d/'state.json', {'seed': seed, 'status': 'running', 'stage': 'train_2001', 'child_pid': 123})
    with pytest.raises(ValueError, match='distinct independent'):
        verify_formal_confirmation(contract, tmp_path/'no_ledger', [dirs[0]]*3)
    with pytest.raises(ValueError, match='no finalized formal'):
        verify_formal_confirmation(contract, tmp_path/'no_ledger', dirs)
    write(dirs[-1]/'state.json', {'seed': 43})
    with pytest.raises(ValueError, match='must be exactly'):
        verify_formal_confirmation(contract, tmp_path/'no_ledger', dirs)


def test_gpu_accounting_has_no_unsettled_job_or_unregistered_excess():
    contract = formal_contract()
    ledger = dict(contract_sha256='x', limit_gpu_seconds=432000, consumed_gpu_seconds=11,
                  candidate_configurations=['recipe'], jobs=[dict(gpu_seconds=11, status='complete')])
    verify_ledger(ledger, contract, 'x')
    with pytest.raises(ValueError, match='ledger arithmetic'):
        verify_ledger(dict(ledger, consumed_gpu_seconds=10), contract, 'x')
    with pytest.raises(ValueError, match='Unsettled'):
        verify_ledger(dict(ledger, jobs=[dict(gpu_seconds=None, status='running')]), contract, 'x')


def test_trial_identity_excludes_outcome_but_rejects_unresolved_faults(tmp_path):
    def db(name, failure, initial):
        path = tmp_path/name; path.mkdir()
        with sqlite3.connect(path/'trials.sqlite') as conn:
            conn.execute('CREATE TABLE trials (condition TEXT, repeat INTEGER, test INTEGER, level INTEGER, '
                         'terrain TEXT, initial_sha TEXT, command_sha TEXT, failure TEXT, survival INTEGER)')
            conn.execute('INSERT INTO trials VALUES (?,?,?,?,?,?,?,?,?)', ('a', 0, 0, 1, 't', initial, 'b', failure, not failure))
        return path
    ok = trial_identity_and_repeat_survival(db('clean', '', 'x'))
    failed = trial_identity_and_repeat_survival(db('fall', 'tilt', 'x'))
    changed = trial_identity_and_repeat_survival(db('other_initial', '', 'q'))
    assert ok == (failed[0], {'a': [1.]}, [1.])
    assert failed[1:] == ({'a': [0.]}, [0.])
    assert changed[0] != ok[0]
    with pytest.raises(ValueError, match='Unresolved numerical fault'):
        trial_identity_and_repeat_survival(db('nan', 'tilt,numerical', 'x'))
