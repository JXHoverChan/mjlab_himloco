"""Supervised server worker: capture native actuation on frozen tracking cases.

Only the first 64 preassigned tests of the fast pure-linear and combined
slope/rough-slope cases are instrumented. This is not a training command or
an acceptance benchmark; pair checkpoints within a case, not command modes.
"""
import argparse
from contextlib import closing
from dataclasses import asdict
import json
from pathlib import Path
import sqlite3

ROOT = Path(__file__).resolve().parents[1]
WORLDS = 64  # two complete level/sign/geometry blocks even on rough slopes
KINDS = ('slopes', 'rough_slopes')
IDENTITY = ('condition', 'repeat', 'test', 'level', 'terrain', 'initial_sha', 'command_sha',
            'cmd_vx', 'cmd_vy', 'cmd_yaw')


def require_paired_trials(database, rows):
    """Compare sampled identity to the immutable reference, including failures."""
    if not rows:
        raise ValueError('Empty actuation evidence')
    query = f"SELECT {','.join(IDENTITY)} FROM trials WHERE condition=? AND repeat=? AND test<? ORDER BY test"
    with closing(sqlite3.connect(Path(database).resolve().as_uri() + '?mode=ro&immutable=1', uri=True)) as db:
        expected = db.execute(query, (rows[0]['condition'], 0, len(rows))).fetchall()
    if expected != [tuple(row[k] for k in IDENTITY) for row in rows]:
        raise ValueError('Actuation rollout did not reproduce frozen initial states, commands and terrain identities')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'reference', 'output-dir', 'ledger'):
        p.add_argument('--' + name, required=True, type=Path)
    p.add_argument('--stage', required=True)
    args = p.parse_args(argv)
    from src.experiment_control.server_runtime import require_server_workspace, require_supervised_job
    require_server_workspace(ROOT)
    scope = require_supervised_job(args.ledger, args.stage, root=ROOT, required_files=(
        'scripts/capture_him_actuation.py', 'src/experiment_control/him_actuation_audit.py',
        'src/experiment_control/server_runtime.py', 'src/nan_diagnostics.py', 'src/mujoco_warp_runtime.py',
        'mujoco_warp.runtime.local.json'))
    parent = Path(scope['campaign']).resolve()
    output = args.output_dir.resolve()
    if Path(args.stage).name != args.stage or output != parent / args.stage:
        raise ValueError('Output must be the supervising campaign stage directory')
    frozen = json.loads((parent/'source_hashes.json').read_text())

    from src.experiment_control.paper_tracking_goal import assess_benchmark
    contract = json.loads((args.ledger.parent/'goal_contract.json').read_text())
    reference = args.reference.resolve()
    assessment = assess_benchmark(contract, reference)
    ref = json.loads((reference/'manifest.json').read_text())
    if assessment['tests_per_condition'] < WORLDS or ref['software']['device'] != 'cuda:0':
        raise ValueError('Require the frozen server tracking evaluation as reference')
    from scripts.run_lp_acrl_cycle import sha, validate_runtime_provenance
    validate_runtime_provenance(json.loads((reference/'runtime.json').read_text()))
    for name, digest in (ref['software']['source_sha256'] | ref['software']['robot_asset_sha256']).items():
        if name not in frozen or frozen[name] != digest:
            raise RuntimeError('Reference source or asset identity differs: ' + name)
    checkpoint = args.checkpoint.resolve()
    agent_cfg = checkpoint.parent/'params/agent.yaml'
    if (sha(checkpoint) != assessment['checkpoint']['sha256'] or
            sha(agent_cfg) != assessment['checkpoint']['agent_config_sha256']):
        raise ValueError('Reference checkpoint or agent metadata does not match')
    from src.mujoco_warp_runtime import configure_runtime, verify_runtime
    configure_runtime()
    runtime = verify_runtime()
    validate_runtime_provenance(runtime)

    import numpy as np
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.metrics_manager import MetricsTermCfg
    from mjlab.utils.torch import configure_torch_backends
    from src.benchmarks.blind_loco.policy import load_policy, state_sha
    from src.benchmarks.blind_loco.report import write_json
    from src.benchmarks.blind_loco.runner import compiled_physics_sha, software_snapshot
    from src.benchmarks.him_tracking.protocol import Condition, DURATION_SECONDS, SETTLE_SECONDS, STEP_DT, terrain_bank
    from src.benchmarks.him_tracking.runner import evaluate_batch
    from src.benchmarks.him_tracking.terrains import make_environment_cfg
    from src.experiment_control.him_actuation_audit import ActuationSubstepTrace, record_actuation_substep, summarize_trace
    from src.nan_diagnostics import install_nan_diagnostics

    output.mkdir(parents=True, exist_ok=False)
    manifest = {**scope, 'status': 'running', 'reference': str(reference),
                'reference_artifact_manifest_sha256': sha(reference/'artifact_manifest.json'),
                'checkpoint': assessment['checkpoint'], 'worlds': WORLDS, 'no_learning': True,
                'device': 'cuda:0', 'scope': 'paired actuation diagnosis, not a performance benchmark',
                'cases': {}, 'runtime': runtime}
    try:
        configure_torch_backends()
        software, _ = software_snapshot('cuda:0')
        for name in ('packages', 'python', 'torch_cuda', 'gpu'):
            if software[name] != ref['software'][name]:
                raise RuntimeError('Diagnostic software/hardware differs: ' + name)
        actor, history, info = load_policy(checkpoint, 'cuda:0')
        policy_hash = state_sha(actor)
        manifest['actor_state_sha256'] = policy_hash
        write_json(output/'manifest.json', manifest)
        settle = round(SETTLE_SECONDS/STEP_DT)
        for kind in KINDS:
            bank = terrain_bank(kind)
            cfg = make_environment_cfg(bank, WORLDS, history, assessment['evaluation_seed'])
            cfg.metrics['native_actuator_force_at_bound'] = MetricsTermCfg(func=record_actuation_substep, per_substep=True)
            cfg.sim.nan_guard.enabled = True
            cfg.sim.nan_guard.output_dir = str(output/f'nan_{kind}')
            env = ManagerBasedRlEnv(cfg, device='cuda:0')
            try:
                if compiled_physics_sha(env.sim.mj_model) != ref['compiled_physics'][kind] or env.step_dt != STEP_DT:
                    raise RuntimeError('Diagnostic physics differs from reference')
                if install_nan_diagnostics(env, task_id='HIM tracking actuation audit', log_dir=output) is None:
                    raise RuntimeError('Detailed NaN diagnostics must be active')
                for mode in ('linear', 'combined'):
                    case = Condition(kind, mode, 2)
                    dest = output/case.name
                    dest.mkdir()
                    trace = ActuationSubstepTrace(env, max_substeps=(settle+round(DURATION_SECONDS/STEP_DT))*cfg.decimation)
                    env.him_actuation_trace = trace
                    try:
                        rows, seconds = evaluate_batch(env, actor, case, assessment['tests_per_condition'], 0,
                            assessment['evaluation_seed'], bank, 0, info['clip_actions'], dest)
                    finally:
                        sample, active = trace.arrays()
                        np.savez_compressed(dest/'native_substeps.npz', samples=sample, active=active)
                    write_json(dest/'trials.json', rows)
                    if len(rows) != WORLDS:
                        raise RuntimeError('Missing preassigned diagnostic trials')
                    require_paired_trials(reference/'trials.sqlite', rows)
                    summary = summarize_trace(trace.drive, sample, active, decimation=cfg.decimation, settle_steps=settle)
                    if summary['measured_substeps'] != [r['samples']*cfg.decimation for r in rows]:
                        raise RuntimeError('Trace denominator differs from frozen logical trial accounting')
                    drive = {name: value.tolist() if isinstance(value, np.ndarray) else value
                             for name, value in asdict(trace.drive).items()}
                    write_json(dest/'actuation.json', {**summary, 'model': drive, 'decimation': cfg.decimation,
                        'settle_steps': settle, 'fields': list(trace.FIELDS), 'seconds': seconds})
                    manifest['cases'][case.name] = {'paired_trials': len(rows), 'failures': sum(not r['survival'] for r in rows)}
            finally:
                env.close()
        if state_sha(actor) != policy_hash or sha(checkpoint) != assessment['checkpoint']['sha256']:
            raise RuntimeError('Policy changed during passive diagnosis')
        manifest['status'] = 'complete'
    except BaseException as error:
        manifest.update(status='failed', error=repr(error))
        raise
    finally:
        write_json(output/'manifest.json', manifest)
        write_json(output/'artifact_manifest.json', {str(path.relative_to(output)): sha(path)
            for path in output.rglob('*') if path.is_file() and path.name != 'artifact_manifest.json'})


if __name__ == '__main__':
    main()
