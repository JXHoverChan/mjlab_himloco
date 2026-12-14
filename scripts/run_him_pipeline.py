"""Go2 HIM: train once, then evaluate the exact checkpoint in both engines.

No training/physics parameters are changed on failure. Only CUDA allocation
failures before the first completed learning iteration may retry (four starts).
Use --dry-run to inspect commands without training or starting Isaac Sim.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
MJLAB_PYTHON = Path('/home/hcp/miniconda/envs/mjlab/bin/python')
ENVS, ITERATIONS, TRAIN_SEED = 3576, 20001, 42
TESTS, REPEATS, EVAL_SEED = 4096, 5, 20261010
MAX_STARTUP_ATTEMPTS = 4
OOM = re.compile(r'CUDA out of memory|CUDA.*out[ _]of[ _]memory|cudaErrorMemoryAllocation|CUDA_ERROR_OUT_OF_MEMORY', re.I)
ITERATION = re.compile(r'learning iteration\s+\d+', re.I)


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def retryable_startup_oom(returncode, text, attempt):
    return (returncode not in (0, 130, 143, -2, -15)
            and attempt < MAX_STARTUP_ATTEMPTS
            and OOM.search(text) is not None and ITERATION.search(text) is None)


def source_files():
    # Algorithm files are only archived/read. The pipeline never edits them.
    files = {ROOT / 'src/tasks/__init__.py', ROOT / 'src/mujoco_warp_runtime.py',
             ROOT / 'setup.py', ROOT / 'scripts/train.py', Path(__file__),
             ROOT / 'scripts/benchmark_him_tracking.py', ROOT / 'scripts/train_go2_him.sh',
             ROOT / 'scripts/train_go2_him_lp_acrl.sh'}
    for folder in ('src/tasks/velocity', 'src/benchmarks', 'src/assets/robots/unitree_go2'):
        files.update(p for p in (ROOT / folder).rglob('*')
                     if p.is_file() and p.suffix in ('.py', '.xml'))
    files.update(p for p in (ROOT / 'sim2sim').iterdir()
                 if p.is_file() and p.suffix in ('.py', '.sh'))
    files.add(ROOT / 'sim2sim/benchmark.toml')
    return sorted(files)


def default_artifact_paths(directory):
    """Keep orchestration metadata separate; retain the project's existing roots."""
    return dict(training_root=str(ROOT / 'logs/rsl_rl'),
                mjlab=str(ROOT / 'artifacts/experiment/him_tracking_benchmark' / directory.name),
                bundle=str(ROOT / 'sim2sim/bundles' / f'{directory.name}_model_20000'),
                terrains=str(ROOT / 'sim2sim/terrains' / directory.name),
                isaaclab=str(ROOT / 'sim2sim/outputs/him_tracking_isaaclab' / directory.name))


def training_command(directory, attempt, run_name, task="Unitree-Go2-HIM", use_epte_sp=True, lp_sampling="adaptive"):
    command = [str(MJLAB_PYTHON), '-u', '-m', 'scripts.train', task,
            '--reward-profile', 'baseline_v2', '--env.scene.num-envs', str(ENVS),
            '--agent.seed', str(TRAIN_SEED), '--agent.max-iterations', str(ITERATIONS),
            '--agent.run-name', run_name, '--agent.experiment-name', 'go2_him',
            '--agent.logger', 'wandb', '--agent.wandb-project', 'mjlab',
            '--agent.resume', 'False', '--enable-nan-guard', 'True',
            '--env.sim.nan-guard.buffer-size', '200',
            '--env.sim.nan-guard.output-dir', str(directory / 'nan_debug'),
            '--log-root', str(ROOT / 'logs/rsl_rl'),
            '--run-directory-file', str(directory / f'training_attempt_{attempt}.json')]
    if task == 'Unitree-Go2-HIM-LP-ACRL':
        command += ['--env.lp-acrl.use-epte-sp', str(use_epte_sp),
                    '--env.lp-acrl.sampling', lp_sampling]
    return command


def post_commands(directory, checkpoint, run_name, paths):
    mjlab, bundle = Path(paths['mjlab']), Path(paths['bundle'])
    terrains, isaac = Path(paths['terrains']), Path(paths['isaaclab'])
    return [
        ('mjlab_benchmark', [str(MJLAB_PYTHON), '-u', '-m', 'scripts.benchmark_him_tracking', 'run',
            '--checkpoint', str(checkpoint), '--label', run_name, '--tests', str(TESTS),
            '--repeats', str(REPEATS), '--batch-size', '512', '--seed', str(EVAL_SEED),
            '--device', 'cuda:0', '--output-dir', str(mjlab)]),
        ('verify_mjlab', [str(MJLAB_PYTHON), '-u', '-m', 'scripts.benchmark_him_tracking',
                          'verify', str(mjlab)]),
        ('export_sim2sim', ['bash', str(ROOT / 'sim2sim/prepare.sh'), '--checkpoint', str(checkpoint),
                            '--output', str(bundle)]),
        ('export_terrains', ['bash', str(ROOT / 'sim2sim/prepare_terrains.sh'), '--all',
                             '--terrain-dir', str(terrains)]),
        ('isaaclab_benchmark', ['bash', str(ROOT / 'sim2sim/run_formal_benchmark.sh'),
                               str(isaac), str(bundle), str(directory / 'benchmark_execution.toml'), str(terrains)]),
    ]


def compare_engines(directory, checkpoint, paths):
    """Pair commands/terrains, not floating-point trajectories across engines."""
    mjlab, isaac = Path(paths['mjlab']), Path(paths['isaaclab']) / 'combined'
    manifests = [json.loads((p / 'manifest.json').read_text()) for p in (mjlab, isaac)]
    bundle = json.loads((Path(paths['bundle']) / 'manifest.json').read_text())
    expected_sha = sha(checkpoint)
    if (manifests[0]['checkpoint']['sha256'] != expected_sha
            or bundle['source']['checkpoint_sha256'] != expected_sha
            or manifests[1]['policy_sha256'] != sha(Path(paths['bundle']) / 'policy.pt')
            or not all(m['status'] == 'complete' and m['policy_unchanged'] is True for m in manifests)):
        raise ValueError('Cross-engine policy provenance/completion check failed')
    # The backend/deviation text is deliberately different; experimental
    # conditions, sampling, geometry, failure rules and metrics must be equal.
    protocols = [m['protocol'] for m in manifests]
    for key in protocols[0].keys() | protocols[1].keys():
        if key != 'local_choices_or_deviations' and protocols[0].get(key) != protocols[1].get(key):
            raise ValueError(f'Cross-engine benchmark contract mismatch: {key}')
    with sqlite3.connect(f'file:{mjlab / "trials.sqlite"}?mode=ro', uri=True) as db:
        db.execute('ATTACH DATABASE ? AS isaac', (f'file:{isaac / "trials.sqlite"}?mode=ro',))
        count, mismatches = db.execute('''SELECT COUNT(*), SUM(
            a.command_sha != b.command_sha OR a.terrain != b.terrain OR a.level != b.level
            OR a.cmd_vx != b.cmd_vx OR a.cmd_vy != b.cmd_vy OR a.cmd_yaw != b.cmd_yaw)
            FROM trials a JOIN isaac.trials b USING(condition,repeat,test)''').fetchone()
    expected = TESTS * REPEATS * len(protocols[0]['conditions'])
    if count != expected or mismatches != 0:
        raise ValueError(f'Cross-engine test pairing failed: {count=}, {mismatches=}')
    tables = [json.loads((p / 'tracking_table.json').read_text()) for p in (mjlab, isaac)]
    maps = [{(row['condition'], row['metric']): row for row in table} for table in tables]
    if maps[0].keys() != maps[1].keys() or len(maps[0]) != 24:
        raise ValueError('Cross-engine metric catalog differs')
    rows = []
    for key, a in maps[0].items():
        b = maps[1][key]
        rows.append(dict(condition=key[0], metric=key[1], unit=a['unit'],
            mjlab_error=a['error'], isaaclab_error=b['error'],
            delta_error=None if a['error'] is None or b['error'] is None else b['error'] - a['error'],
            mjlab_repeat_std=a['repeat_std'], isaaclab_repeat_std=b['repeat_std'],
            mjlab_survival=a['survival'], isaaclab_survival=b['survival'],
            mjlab_coverage=a['coverage'], isaaclab_coverage=b['coverage']))
    write_json(directory / 'comparison.json', rows)
    with (directory / 'comparison.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fmt = lambda number: 'N/A' if number is None else f'{number:.4f}'
    lines = ['# Go2 HIM：mjlab → Isaac Lab 同口径评测', '',
        f'检查点：`{checkpoint}`；SHA256：`{expected_sha}`。',
        f'协议：{protocols[0]["version"]}；1 秒零指令站立 + 10 秒固定目标指令（包括加速）。',
        f'每引擎 {count:,} 回合，24 项指标；两侧指令、等级和地形逐回合配对核验通过。', '',
        '| 工况 | 指标 | 单位 | mjlab | Isaac Lab | 差值（后者−前者） | 存活率 mjlab / Isaac | 覆盖率 mjlab / Isaac |',
        '|---|---|---|---:|---:|---:|---:|---:|']
    for row in rows:
        lines.append(f'| {row["condition"]} | {row["metric"]} | {row["unit"]} | '
            f'{fmt(row["mjlab_error"])} | {fmt(row["isaaclab_error"])} | {fmt(row["delta_error"])} | '
            f'{row["mjlab_survival"]:.2%} / {row["isaaclab_survival"]:.2%} | '
            f'{row["mjlab_coverage"]:.2%} / {row["isaaclab_coverage"]:.2%} |')
    lines += ['', '误差是每回合时间平均后对回合等权平均，不是 RMSE。加速阶段没有剔除。',
        '失败样本保留；存活率/覆盖率低时，不得凭较小误差宣称更好。',
        '这是同一策略在两个物理引擎中的迁移评估，不是原论文 Aliengo 的数值复现。',
        'v1.1（10 秒/64m）与历史 v1.0（8 秒/48m）不是同一协议，不作直接数值排名。',
        f'各引擎完整表格：`{mjlab / "report.md"}`、`{isaac / "report.md"}`。', '']
    epte_tables = [p / 'epte_table.json' for p in (mjlab, isaac)]
    if all(p.is_file() for p in epte_tables):
        data = [{(r['condition'], r['level']): r for r in json.loads(p.read_text())} for p in epte_tables]
        if data[0].keys() != data[1].keys() or manifests[0].get('epte_contract') != manifests[1].get('epte_contract'):
            raise ValueError('Cross-engine EPTE contract/catalog mismatch')
        epte_comparison = [dict(condition=key[0], level=key[1],
            **{f'mjlab_{axis}': a[f'epte_{axis}'] for axis in ('xy', 'yaw', 'joint')},
            **{f'isaaclab_{axis}': data[1][key][f'epte_{axis}'] for axis in ('xy', 'yaw', 'joint')},
            delta_joint=data[1][key]['epte_joint'] - a['epte_joint']) for key, a in data[0].items()]
        write_json(directory / 'epte_comparison.json', epte_comparison)
        with (directory / 'epte_comparison.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(epte_comparison[0]))
            writer.writeheader()
            writer.writerows(epte_comparison)
        lines += ['', '## EPTE-SP', '', '同定义逐工况/等级比较见 `epte_comparison.csv`；值越小越好。']
    else:
        lines += ['', '## EPTE-SP', '', '至少一侧未采集；不从历史误差表反推。']
    (directory / 'comparison.md').write_text('\n'.join(lines))
    return {'paired_trials_per_engine': count, 'metric_rows': len(rows),
            'report': str(directory / 'comparison.md')}


def validate_completed_outputs(paths, checkpoint, state):
    """Verify existing successful stages before skipping them on explicit recovery."""
    completed = {name for name, stage in state['stages'].items() if stage['status'] == 'complete'}
    if 'mjlab_benchmark' in completed:
        from src.benchmarks.him_tracking.results import verify_run
        verify_run(Path(paths['mjlab']))
        measured = json.loads((Path(paths['mjlab']) / 'manifest.json').read_text())
        if measured['checkpoint']['sha256'] != sha(checkpoint):
            raise ValueError('Existing mjlab results do not belong to this checkpoint')
    if 'export_sim2sim' in completed:
        from sim2sim.check import check_policy
        check_policy(Path(paths['bundle']))
        manifest = json.loads((Path(paths['bundle']) / 'manifest.json').read_text())
        if manifest['source']['checkpoint_sha256'] != sha(checkpoint):
            raise ValueError('Existing bundle does not belong to this checkpoint')
    if 'export_terrains' in completed:
        from sim2sim.terrain import load_terrain_asset
        from src.benchmarks.him_tracking.protocol import VERSION, PATCH_SIZE, SPAWN_XY, TERRAIN_TYPES, terrain_bank
        for kind in TERRAIN_TYPES:
            for spec in terrain_bank(kind):
                metadata = load_terrain_asset(Path(paths['terrains']) / spec['name']).manifest
                if (metadata['parameters'] != spec or metadata['benchmark_version'] != VERSION
                        or metadata['patch_size_m'] != [PATCH_SIZE, PATCH_SIZE]
                        or metadata['benchmark_spawn_xy_m'] != list(SPAWN_XY)):
                    raise ValueError(f'Existing terrain does not match the protocol: {spec["name"]}')


class Pipeline:
    def __init__(self, directory, sources, state=None, log_suffix=''):
        self.directory, self.sources, self.log_suffix = directory, sources, log_suffix
        self.state = state if state is not None else dict(status='running', pid=os.getpid(), started=now(), stages={})
        self.save()

    def save(self):
        write_json(self.directory / 'state.json', self.state)

    def check_sources(self):
        changed = [name for name, expected in self.sources.items() if sha(ROOT / name) != expected]
        if changed:
            raise RuntimeError('Pipeline source changed since launch; do not silently mix protocols: ' + ', '.join(changed))

    def run(self, name, command):
        self.check_sources()
        log = self.directory / 'logs' / f'{name}{self.log_suffix}.log'
        self.state['current_stage'] = name
        stage = dict(status='running', started=now(), argv=command, log=str(log))
        if name in self.state['stages']:
            self.state.setdefault('stage_history', {}).setdefault(name, []).append(self.state['stages'][name])
        self.state['stages'][name] = stage
        self.save()
        print(f'\n[{now()}] {name}: {shlex.join(command)}', flush=True)
        process = None
        try:
            with log.open('w') as stream:
                process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                                           stderr=subprocess.STDOUT, text=True, bufsize=1)
                stage['pid'] = process.pid
                self.save()
                for line in process.stdout:
                    print(line, end='', flush=True)
                    stream.write(line)
                    stream.flush()
                code = process.wait()
        except BaseException:
            if process is not None and process.poll() is None:
                process.terminate()
                process.wait()
            stage.update(status='interrupted', finished=now())
            self.save()
            raise
        stage.update(status='complete' if code == 0 else 'failed', returncode=code, finished=now())
        self.save()
        return code, log


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=('Unitree-Go2-HIM', 'Unitree-Go2-HIM-LP-ACRL'), default='Unitree-Go2-HIM')
    parser.add_argument('--no-epte-sp', action='store_true', help='LP task: use complete episodic return for progress')
    parser.add_argument('--lp-sampling', choices=('adaptive', 'uniform'), default='adaptive')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--checkpoint', type=Path, help='Only postprocess this exact checkpoint; never resume training')
    parser.add_argument('--resume-pipeline', type=Path, help='Continue only post-training stages of this existing pipeline; never retrain')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    from src.tasks.velocity.config.go2.rl_cfg import unitree_go2_him_runner_cfg
    from src.benchmarks.him_tracking.protocol import contract
    if args.task == 'Unitree-Go2-HIM' and (args.no_epte_sp or args.lp_sampling != 'adaptive'):
        parser.error('LP-only flags require --task Unitree-Go2-HIM-LP-ACRL')
    run_name = ('Go2-HIM-LP-ACRL' if args.task == 'Unitree-Go2-HIM-LP-ACRL' else unitree_go2_him_runner_cfg().run_name)
    stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y-%m-%d_%H-%M-%S_%f')
    if args.resume_pipeline and (args.output_dir or args.checkpoint):
        parser.error('--resume-pipeline cannot be combined with --output-dir/--checkpoint')
    resuming = args.resume_pipeline is not None
    directory = (args.resume_pipeline or args.output_dir or ROOT / 'artifacts/experiment/him_pipeline' / f'{stamp}_{run_name}').resolve()
    paths = json.loads((directory / 'paths.json').read_text()) if resuming else default_artifact_paths(directory)
    previous = json.loads((directory / 'state.json').read_text()) if resuming else None
    if resuming:
        original_plan = json.loads((directory / 'plan.json').read_text())
        original_training = original_plan['training']
        args.task = original_training.get('task', 'Unitree-Go2-HIM')
        args.no_epte_sp = not original_training.get('use_epte_sp', True)
        args.lp_sampling = original_training.get('lp_sampling', 'adaptive')
        original_argv = original_plan.get('train_argv')
        if original_argv:
            run_name = original_argv[original_argv.index('--agent.run-name') + 1]
    checkpoint = (Path(previous['checkpoint']['path']) if resuming else args.checkpoint.resolve()
                  if args.checkpoint else ROOT / 'logs/rsl_rl/go2_him/<actual_run>/model_20000.pt')
    plan = dict(output_dir=str(directory), from_scratch=args.checkpoint is None and not resuming, paths=paths,
        training=dict(task=args.task, use_epte_sp=not args.no_epte_sp, lp_sampling=args.lp_sampling, envs=ENVS, iterations=ITERATIONS, seed=TRAIN_SEED, wandb_mode='online',
                      max_startup_attempts=MAX_STARTUP_ATTEMPTS), protocol=contract(),
        train_argv=training_command(directory, 1, run_name, args.task, not args.no_epte_sp, args.lp_sampling) if args.checkpoint is None and not resuming else None,
        post_stages=[dict(stage=name, argv=argv) for name, argv in post_commands(directory, checkpoint, run_name, paths)])
    if args.dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return
    if sys.executable != str(MJLAB_PYTHON):
        raise RuntimeError(f'Use the mjlab interpreter: {MJLAB_PYTHON}')
    # A local file lock prevents accidentally launching a second full GPU job.
    # It is released by the OS on normal exit, Ctrl+C, or process failure.
    lock_path = ROOT / 'artifacts/experiment/him_pipeline/.active.lock'
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock = lock_path.open('w')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise RuntimeError('Another HIM pipeline is already running') from exc
    if (args.checkpoint is not None or resuming) and not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if resuming:
        if previous['status'] not in ('failed', 'interrupted'):
            raise RuntimeError('Only a failed/interrupted pipeline can continue')
        if not any(name.startswith('train_attempt_') and stage['status'] == 'complete'
                   for name, stage in previous['stages'].items()):
            raise RuntimeError('Training is not complete; --resume-pipeline never retrains')
        if sha(checkpoint) != previous['checkpoint']['sha256']:
            raise ValueError('Completed training checkpoint changed')
        validate_completed_outputs(paths, checkpoint, previous)
        write_json(directory / f'state_before_recovery_{stamp}.json', previous)
        previous.update(status='running', pid=os.getpid(), recovery_started=now())
        previous.pop('error', None)
        previous.pop('finished', None)
        snapshot_name = f'source_snapshot_recovery_{stamp}'
    else:
        directory.mkdir(parents=True, exist_ok=False)
        (directory / 'logs').mkdir()
        snapshot_name = 'source_snapshot'
        write_json(directory / 'paths.json', paths)
    sources = {str(p.relative_to(ROOT)): sha(p) for p in source_files()}
    for name in sources:
        destination = directory / snapshot_name / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, destination)
    # Historical snapshots/configuration remain intact on recovery.
    if resuming:
        shutil.copyfile(directory / 'benchmark_execution.toml', directory / f'benchmark_execution_before_recovery_{stamp}.toml')
    shutil.copyfile(ROOT / 'sim2sim/benchmark.toml', directory / 'benchmark_execution.toml')
    write_json(directory / (f'source_sha256_recovery_{stamp}.json' if resuming else 'source_sha256.json'), sources)
    write_json(directory / (f'plan_recovery_{stamp}.json' if resuming else 'plan.json'), plan)
    write_json(ROOT / 'artifacts/experiment/him_pipeline/current.json', {'output_dir': str(directory), 'pid': os.getpid(), 'started': now()})
    pipeline = Pipeline(directory, sources, previous, f'_recovery_{stamp}' if resuming else '')
    os.environ.update(PYTHONUNBUFFERED='1', WANDB_MODE='online')
    os.environ['PYTHONPATH'] = str(ROOT) + (':' + os.environ['PYTHONPATH'] if os.environ.get('PYTHONPATH') else '')
    try:
        if args.checkpoint is None and not resuming:
            for attempt in range(1, MAX_STARTUP_ATTEMPTS + 1):
                code, log = pipeline.run(f'train_attempt_{attempt}', training_command(directory, attempt, run_name, args.task, not args.no_epte_sp, args.lp_sampling))
                if code == 0:
                    run = Path(json.loads((directory / f'training_attempt_{attempt}.json').read_text())['run_dir'])
                    if run.parent != ROOT / 'logs/rsl_rl/go2_him':
                        raise RuntimeError(f'Unexpected training directory: {run}')
                    pipeline.state['training_run_dir'] = str(run)
                    checkpoint = run / f'model_{ITERATIONS - 1}.pt'
                    import torch
                    if not checkpoint.is_file() or torch.load(checkpoint, map_location='cpu', weights_only=True)['iter'] != ITERATIONS - 1:
                        raise RuntimeError('Training returned success without the final model_20000.pt')
                    break
                if retryable_startup_oom(code, log.read_text(), attempt):
                    print(f'启动 CUDA OOM：保持 {ENVS} envs / {ITERATIONS} iterations，重试 {attempt+1}/{MAX_STARTUP_ATTEMPTS}。', flush=True)
                    continue
                raise subprocess.CalledProcessError(code, training_command(directory, attempt, run_name, args.task, not args.no_epte_sp, args.lp_sampling))
        pipeline.state['checkpoint'] = dict(path=str(checkpoint), sha256=sha(checkpoint))
        pipeline.save()
        for name, command in post_commands(directory, checkpoint, run_name, paths):
            if resuming and pipeline.state['stages'].get(name, {}).get('status') == 'complete':
                print(f'已核验，保留完成阶段：{name}', flush=True)
                continue
            code, _ = pipeline.run(name, command)
            if code:
                raise subprocess.CalledProcessError(code, command)
        pipeline.check_sources()
        pipeline.state['comparison'] = compare_engines(directory, checkpoint, paths)
        pipeline.state.update(status='complete', current_stage='complete', finished=now())
        pipeline.save()
        print(f'\n流水线完成：{directory / "comparison.md"}', flush=True)
    except BaseException as exc:
        pipeline.state.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                              finished=now(), error=f'{type(exc).__name__}: {exc}')
        pipeline.save()
        raise


if __name__ == '__main__':
    main()
