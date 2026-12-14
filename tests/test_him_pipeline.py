"""Short orchestration tests: no training, renderer, or GPU required."""
import json
from pathlib import Path
import sys

import pytest

from scripts import run_him_pipeline as pipeline
from src.benchmarks.him_tracking.protocol import contract, conditions, terrain_bank, test_plan as build_test_plan, command_sha
from src.benchmarks.him_tracking.results import SCHEMA, open_results, store, table_rows


@pytest.mark.parametrize('status,text,attempt,expected', [
    (1, 'torch.OutOfMemoryError: CUDA out of memory.', 1, True),
    (1, 'cudaErrorMemoryAllocation', 3, True),
    (1, 'CUDA out of memory', 4, False),
    (1, 'Learning iteration 0/20001\nCUDA out of memory', 1, False),
    (1, 'NaN loss', 1, False),
    (130, 'CUDA out of memory', 1, False),
    (0, 'CUDA out of memory', 1, False),
])
def test_only_startup_allocation_errors_retry(status, text, attempt, expected):
    assert pipeline.retryable_startup_oom(status, text, attempt) is expected


def test_training_never_loads_a_checkpoint_and_keeps_user_scale(tmp_path):
    command = pipeline.training_command(tmp_path, 2, 'test')
    assert command[command.index('--env.scene.num-envs') + 1] == '3576'
    assert command[command.index('--agent.max-iterations') + 1] == '20001'
    assert command[command.index('--agent.resume') + 1] == 'False'
    assert command[command.index('--agent.logger') + 1] == 'wandb'
    assert 'Unitree-Go2-HIM' in command
    assert '--checkpoint-file' not in command and '--wandb-run-path' not in command
    paths = pipeline.default_artifact_paths(tmp_path)
    post = dict(pipeline.post_commands(tmp_path, tmp_path/'exact.pt', 'test', paths))
    assert list(post) == ['mjlab_benchmark', 'verify_mjlab', 'export_sim2sim', 'export_terrains', 'isaaclab_benchmark']
    assert str(tmp_path/'exact.pt') in post['mjlab_benchmark']
    assert str(tmp_path/'exact.pt') in post['export_sim2sim']
    assert post['isaaclab_benchmark'][-3:] == [paths['bundle'], str(tmp_path/'benchmark_execution.toml'), paths['terrains']]
    assert command[command.index('--log-root') + 1] == str(pipeline.ROOT/'logs/rsl_rl')
    assert command[command.index('--run-directory-file') + 1] == str(tmp_path/'training_attempt_2.json')


def test_stage_records_real_exit_and_refuses_changed_sources(tmp_path, monkeypatch):
    (tmp_path/'logs').mkdir()
    runner = pipeline.Pipeline(tmp_path, {})
    code, log = runner.run('ok', [sys.executable, '-c', 'print("stage ok")'])
    assert code == 0 and log.read_text() == 'stage ok\n'
    assert json.loads((tmp_path/'state.json').read_text())['stages']['ok']['status'] == 'complete'
    code, _ = runner.run('bad', [sys.executable, '-c', 'raise SystemExit(7)'])
    assert code == 7 and runner.state['stages']['bad']['status'] == 'failed'
    monkeypatch.setattr(pipeline, 'ROOT', tmp_path)
    (tmp_path/'source.py').write_text('before')
    runner.sources = {'source.py': pipeline.sha(tmp_path/'source.py')}
    (tmp_path/'source.py').write_text('after')
    with pytest.raises(RuntimeError, match='source changed'):
        runner.check_sources()


def fixture_pair(tmp_path):
    checkpoint = tmp_path/'model_20000.pt'
    checkpoint.write_bytes(b'fixture checkpoint')
    (tmp_path/'bundle').mkdir()
    (tmp_path/'bundle/policy.pt').write_bytes(b'fixture export')
    spec = contract(tests=8, repeats=1)
    bundle = {'source': {'checkpoint_sha256': pipeline.sha(checkpoint)}}
    (tmp_path/'bundle/manifest.json').write_text(json.dumps(bundle))
    for directory in (tmp_path/'mjlab', tmp_path/'isaaclab/combined'):
        directory.mkdir(parents=True)
        with open_results(directory/'trials.sqlite') as db:
            db.executescript(SCHEMA)
            for entry in conditions():
                commands, _, _, types = build_test_plan(entry, 8, 0, spec['seed'])
                bank = terrain_bank(entry.terrain_type)
                store(db, [dict(condition=entry.name, repeat=0, test=i, level=i%4+1,
                    terrain=bank[types[i]]['name'], initial_sha='engine-specific',
                    command_sha=command_sha(command), cmd_vx=float(command[0]),
                    cmd_vy=float(command[1]), cmd_yaw=float(command[2]),
                    linear_error=.2, angular_error=.1, samples=500,
                    survival=1, failure='', end_time_s=10.) for i, command in enumerate(commands)])
            rows = table_rows(db, spec)
        (directory/'tracking_table.json').write_text(json.dumps(rows))
        manifest = {'status': 'complete', 'policy_unchanged': True, 'protocol': spec,
                    'checkpoint': {'sha256': pipeline.sha(checkpoint)},
                    'policy_sha256': pipeline.sha(tmp_path/'bundle/policy.pt')}
        (directory/'manifest.json').write_text(json.dumps(manifest))
    return checkpoint


def test_cross_engine_report_pairs_trials_and_rejects_different_commands(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, 'TESTS', 8)
    monkeypatch.setattr(pipeline, 'REPEATS', 1)
    checkpoint = fixture_pair(tmp_path)
    result = pipeline.compare_engines(tmp_path, checkpoint, dict(mjlab=str(tmp_path/'mjlab'), isaaclab=str(tmp_path/'isaaclab'), bundle=str(tmp_path/'bundle')))
    assert result['paired_trials_per_engine'] == 144 and result['metric_rows'] == 24
    rows = json.loads((tmp_path/'comparison.json').read_text())
    assert all(row['delta_error'] == 0. for row in rows)
    with open_results(tmp_path/'isaaclab/combined/trials.sqlite') as db:
        db.execute('UPDATE trials SET cmd_vx=99. WHERE test=0')
    with pytest.raises(ValueError, match='pairing failed'):
        pipeline.compare_engines(tmp_path, checkpoint, dict(mjlab=str(tmp_path/'mjlab'), isaaclab=str(tmp_path/'isaaclab'), bundle=str(tmp_path/'bundle')))


def test_artifacts_follow_existing_project_layout(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, 'ROOT', tmp_path)
    directory = tmp_path/'artifacts/experiment/him_pipeline/example'
    paths = pipeline.default_artifact_paths(directory)
    assert paths == {
        'training_root': str(tmp_path/'logs/rsl_rl'),
        'mjlab': str(tmp_path/'artifacts/experiment/him_tracking_benchmark/example'),
        'bundle': str(tmp_path/'sim2sim/bundles/example_model_20000'),
        'terrains': str(tmp_path/'sim2sim/terrains/example'),
        'isaaclab': str(tmp_path/'sim2sim/outputs/him_tracking_isaaclab/example'),
    }


def test_training_launcher_reports_exact_directory_without_relocating_it(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from scripts import train
    args = SimpleNamespace(log_root=str(tmp_path/'logs/rsl_rl'), gpu_ids=None,
        env=SimpleNamespace(),
        run_directory_file=str(tmp_path/'pipeline/attempt_1.json'),
        agent=SimpleNamespace(experiment_name='go2_him', run_name='example'))
    observed = []
    monkeypatch.setattr(train, 'select_gpus', lambda _: (None, 0))
    monkeypatch.setattr(train, 'run_train', lambda task, cfg, path: observed.append(path))
    train.launch_training('Unitree-Go2-HIM', args)
    pointer = json.loads(Path(args.run_directory_file).read_text())
    assert pointer['task'] == 'Unitree-Go2-HIM'
    assert Path(pointer['run_dir']) == observed[0]
    assert observed[0].parent == tmp_path/'logs/rsl_rl/go2_him'
    assert observed[0].name.endswith('_example')


def test_lp_task_is_explicit_and_preserves_log_roots(tmp_path):
    command = pipeline.training_command(tmp_path, 1, 'lp', task='Unitree-Go2-HIM-LP-ACRL', use_epte_sp=False)
    assert command[4] == 'Unitree-Go2-HIM-LP-ACRL'
    assert command[command.index('--env.lp-acrl.use-epte-sp') + 1] == 'False'
    assert command[command.index('--agent.experiment-name') + 1] == 'go2_him'
    legacy = pipeline.training_command(tmp_path, 1, 'pure')
    assert '--env.lp-acrl.use-epte-sp' not in legacy
    assert pipeline.ROOT / 'src/tasks/velocity/mdp/epte.py' in pipeline.source_files()
    assert pipeline.ROOT / 'src/tasks/velocity/mdp/lp_acrl.py' in pipeline.source_files()
    assert pipeline.ROOT / 'src/tasks/__init__.py' in pipeline.source_files()
