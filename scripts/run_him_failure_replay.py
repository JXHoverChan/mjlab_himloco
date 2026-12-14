"""Server-only passive replay of two complete frozen screening batches.

Declare telemetry worlds to diagnose ordinary tracking as well as failures;
all original worlds and outcomes remain part of the replay verification.
"""
from __future__ import annotations

from src.experiment_control.server_runtime import candidate_capacity_available

import argparse
from contextlib import closing, nullcontext
from dataclasses import asdict
import fcntl
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys

from scripts.run_blind_locomotion_campaign import BudgetExceeded, Campaign, UserHold
from scripts.run_lp_acrl_cycle import (now, sha, source_paths, validate_runtime_provenance,
                                      validate_selected_runtime, write_json)
from src.experiment_control.him_failure_replay import (
    CONDITIONS, ReplayTrace, plan_failure_pair, plan_matched_pair, verify_replay_batch,
)
from src.experiment_control.paper_tracking_goal import assess_benchmark
from src.experiment_control.server_runtime import GPU_LOCK, require_server_workspace, require_supervised_job

ROOT = Path(__file__).resolve().parents[1]
STAGE = 'paired_first_failure_replay'
NONFOOT_SENSOR = 'replay_nonfoot_support'
FILES = ('scripts/run_him_failure_replay.py', 'scripts/run_blind_locomotion_campaign.py',
         'scripts/audit_blind_locomotion_milestones.py',
         'src/experiment_control/him_failure_replay.py', 'src/experiment_control/him_actuation_audit.py',
         'src/experiment_control/him_tracking_bias.py', 'src/experiment_control/him_replay_actor_trace.py',
         'src/experiment_control/server_runtime.py', 'src/experiment_control/paper_tracking_goal.py',
         'src/experiment_control/blind_campaign.py',
         'src/nan_diagnostics.py', 'src/mujoco_warp_runtime.py', 'mujoco_warp.runtime.local.json')


def read_json(path):
    return json.loads(path.read_text())


def verified_plan(contract, references, condition, trace_ids=None):
    """Plan complete chronological batches with explicit or failure-selected telemetry.

    Explicit IDs are independent of the legacy patch-exit diagnosis. They do
    not change the original worlds, sample clock, frozen score or failures.
    """
    from src.benchmarks.him_tracking.protocol import contract_sha, execution_sha

    inputs = []
    for directory in references:
        directory = directory.resolve(strict=True)
        assessment = assess_benchmark(contract, directory)
        manifest = read_json(directory/'manifest.json')
        protocol = read_json(directory/'protocol.json')
        screening = contract['evaluation']['screening']
        if (manifest['protocol'] != protocol or contract_sha(protocol) != manifest['protocol_sha256']
                or execution_sha(manifest['software'], manifest['batch_size']) != manifest['execution_sha256']
                or manifest['software']['device'] != 'cuda:0'
                or manifest['policy_unchanged'] is not True
                or (assessment['tests_per_condition'], assessment['repeats']) !=
                (screening['tests_per_condition'], screening['repeats'])
                or assessment['evaluation_seed'] not in screening['evaluation_seeds']):
            raise ValueError('Require complete, frozen server screening evaluations')
        path = (directory/'trials.sqlite').as_uri() + '?mode=ro&immutable=1'
        with closing(sqlite3.connect(path, uri=True)) as db:
            db.row_factory = sqlite3.Row
            rows = [dict(row) for row in db.execute('SELECT * FROM trials WHERE condition=? ORDER BY repeat,test',
                                                   (condition,))]
        inputs.append((directory, manifest, rows))
    (left, right) = inputs
    old, new = (r[1]['checkpoint'] for r in inputs)
    if old['sha256'] == new['sha256'] or old['iteration'] >= new['iteration']:
        raise ValueError('Require a chronologically ordered pair of different frozen weights')
    plan = (plan_failure_pair(left[1], right[1], left[2], right[2], condition)
            if trace_ids is None else
            plan_matched_pair(left[1], right[1], left[2], right[2], condition, trace_ids))
    return plan, inputs


def verify_equal_update_plan(contract, contract_sha, state_paths, references, condition, trace_ids):
    """Read-only match of two published milestones, even while a later stage runs."""
    from scripts.audit_blind_locomotion_milestones import compare_stages, load_stage

    paths = tuple(Path(p).resolve(strict=True) for p in state_paths)
    if len(paths) != 2 or len({p.parent for p in paths}) != 2 or any(p.name != 'state.json' for p in paths):
        raise ValueError('Need distinct original campaign states for equal-update replay')
    stages, refs, evidence = [], [], []
    for p, ref in zip(paths, references, strict=True):
        ref = Path(ref).resolve(strict=True)
        state, cfg = read_json(p), read_json(p.parent/'plan.json')
        if (cfg['contract_sha256'] != contract_sha or cfg['version'] != state['version'] or cfg['seed'] != state['seed']
                or state['no_local_gpu'] is not True or state['all_failures_retained'] is not True):
            raise ValueError('Campaign goal, seed or execution identity differs')
        found = [(stage, field) for stage in state['stages'] for field in ('assessment', 'second_evaluation_seed')
                 if field in stage and Path(stage[field]['directory']).resolve() == ref]
        if len(found) != 1:
            raise ValueError('Require one published milestone in its own campaign')
        stage, field = found[0]
        n = stage['completed_updates']
        tag = f"eval_{n}_seed{stage[field]['evaluation_seed']}"
        jobs = (f'train_{n}', f'checkpoint_{n}', tag, tag+'_verify')
        if (type(n) is not int or not 0 < n <= state['completed_updates'] or n not in cfg['milestones']
                or any(type(state['exit_codes'].get(job)) is not int or state['exit_codes'][job] != 0 for job in jobs)):
            raise ValueError('Milestone did not finish training and verified evaluation')
        exposure = {'successful_updates': n, 'training_seed': state['seed'], 'parallel_envs': state['selected_num_envs'],
                    **{k: cfg[k] for k in ('rollout_steps', 'optimizer_epochs', 'optimizer_minibatches')}}
        if (any(type(v) is not int or v <= 0 for v in exposure.values())
                or exposure['training_seed'] not in contract['evaluation']['formal']['independent_training_seeds']):
            raise ValueError('Invalid or unregistered training exposure')
        if evidence and exposure != evidence[0]['training_exposure']:
            raise ValueError('Paired campaigns differ in training seed, scale or successful updates')
        loaded = load_stage(contract, stage, field, p.parent)
        if condition not in loaded[2]:
            raise ValueError('Requested condition is missing from the frozen assessment')
        stages.append(loaded)
        refs.append((ref, loaded[1], loaded[2][condition]))
        evidence.append({'state': str(p), 'version': state['version'], 'training_exposure': exposure,
                         'evaluation': str(ref), 'checkpoint_sha256': loaded[0]['checkpoint_sha256']})
    paired = compare_stages(*stages, equal_updates=True)
    plan = plan_matched_pair(refs[0][1], refs[1][1], refs[0][2], refs[1][2], condition, trace_ids)
    return plan, refs, {'mode': 'equal_successful_updates', 'campaigns': evidence,
                        'paired_original_trials': paired['paired_trials'], 'evaluation_seed': plan.seed}


def resolve_plan(args, contract):
    if args.comparison_campaign_state is None:
        plan, refs = verified_plan(contract, args.references, args.condition, getattr(args, "trace_ids", None))
        return plan, refs, None
    return verify_equal_update_plan(contract, sha(args.contract), (args.campaign_state, args.comparison_campaign_state),
                                    args.references, args.condition, args.trace_ids)


def require_diagnostic_gap(state, references, cap, *, review=None):
    """No diagnostic may preempt training, a user hold or a reached update cap."""
    reviewed_error = (state['status'] == 'failed' and review is not None
                      and review['decision']['status'] == 'needs_diagnosis')
    if (state['status'] != 'needs_diagnosis' and not reviewed_error) or state.get('child_pid') is not None:
        raise RuntimeError('Replay requires an actual diagnostic hold after the training driver exits')
    if state['completed_updates'] >= cap:
        raise BudgetExceeded('Successful update cap already reached; do not add compute')
    pid = state['driver_pid']
    if type(pid) is not int or pid <= 1:
        raise ValueError('Invalid training driver PID')
    if Path(f'/proc/{pid}').exists():
        raise RuntimeError('Original training driver still exists; no concurrent replay')
    completed = set()
    for stage in state['stages']:
        for k in ('assessment', 'second_evaluation_seed'):
            if k in stage:
                completed.add((Path(stage[k]['directory']).resolve(), stage[k]['checkpoint']['sha256']))
    if any((directory, manifest['checkpoint']['sha256']) not in completed for directory, manifest, _ in references):
        raise RuntimeError('Replay inputs are not completed evaluations of this campaign')


class ReplaySupervisor(Campaign):
    def guard(self):
        for state_path in (self.args.campaign_state, self.args.comparison_campaign_state):
            if state_path is not None:
                for name in ('PAUSE', 'STOP'):
                    marker = state_path.parent/name
                    if marker.exists():
                        raise UserHold(f'Explicit {marker}; no diagnostic launch or continuation')
        super().guard()


def bind_sources_and_inputs(fingerprints, references):
    frozen = {}
    for directory, manifest, _ in references:
        for name, digest in (manifest['software']['source_sha256'] | manifest['software']['robot_asset_sha256']).items():
            if fingerprints.get(name) != digest:
                raise RuntimeError('Reference evaluator, policy implementation or robot differs: ' + name)
        cp = manifest['checkpoint']
        checkpoint, agent = Path(cp['path']).resolve(strict=True), Path(cp['agent_config']).resolve(strict=True)
        if (agent != checkpoint.parent/'params/agent.yaml' or sha(checkpoint) != cp['sha256']
                or sha(agent) != cp['agent_config_sha256']):
            raise RuntimeError('Replay checkpoint or agent parameters differ from archived reference')
        validate_runtime_provenance(read_json(directory/'runtime.json'))
        for path in (directory/'artifact_manifest.json', directory/'manifest.json', directory/'trials.sqlite',
                     directory/'runtime.json', checkpoint, checkpoint.parent/'checkpoint_complete.json', agent):
            frozen[str(path)] = sha(path)
    return frozen


def admit_one_campaign(state_path, contract, references, fingerprints):
    """Bind the real terminal state and any independent decision audit to both processes."""
    original_sha = sha(state_path)
    state = read_json(state_path)
    review, extra_refs, extra_frozen = None, [], {}
    if state['status'] == 'failed':
        from scripts.audit_blind_locomotion_milestones import rederive_finalized_plateau
        review, extra_refs, extra_frozen = rederive_finalized_plateau(contract, state, state_path.parent)
        review.update(original_state=str(state_path), original_state_sha256=original_sha)
    require_diagnostic_gap(state, references, contract['limits']['successful_updates_per_formal_run'], review=review)
    unique = {ref[0]: ref for ref in (*references, *extra_refs)}
    frozen = bind_sources_and_inputs(fingerprints, unique.values()) | extra_frozen
    if sha(state_path) != original_sha:
        raise RuntimeError('Original campaign state changed during replay admission')
    frozen[str(state_path)] = original_sha
    if (cfg := state_path.parent/'plan.json').is_file():
        frozen[str(cfg)] = sha(cfg)
    return state, review, frozen


def admitted_replay_inputs(args, contract, references, fingerprints):
    if args.comparison_campaign_state is None:
        return admit_one_campaign(args.campaign_state, contract, references, fingerprints)
    # Both original drivers must have reached a verified diagnostic gap. An
    # immutable checkpoint alone never licenses concurrent server GPU work.
    before, left_review, left = admit_one_campaign(args.campaign_state, contract, references[:1], fingerprints)
    _, right_review, right = admit_one_campaign(args.comparison_campaign_state, contract, references[1:], fingerprints)
    if any(left[path] != right[path] for path in left.keys() & right.keys()):
        raise RuntimeError('Shared replay artifact changed during admission')
    return before, {'before': left_review, 'after': right_review}, left | right


def observe(env, actor, info, plan, reference, destination, *, capture_policy_inputs=False):
    """Execute the existing evaluate_batch unmodified and save both clocks."""
    import numpy as np
    from src.benchmarks.blind_loco.runner import array_sha
    from src.benchmarks.him_tracking.protocol import Condition, DURATION_SECONDS, PATCH_SIZE, SETTLE_SECONDS, STEP_DT, terrain_bank
    from src.benchmarks.him_tracking.runner import evaluate_batch
    from src.experiment_control.him_actuation_audit import ActuationSubstepTrace, audit_actuation, summarize_trace
    from src.experiment_control.him_replay_actor_trace import ReplayActorTrace
    from src.experiment_control.him_tracking_bias import analyze_tracking_trace

    settle, planned = round(SETTLE_SECONDS/STEP_DT), round(DURATION_SECONDS/STEP_DT)
    decimation = env.cfg.decimation
    trace = ReplayTrace(env, plan.traced_ids, steps=settle+planned, nonfoot_sensor=NONFOOT_SENSOR)
    nonfoot_names = list(trace.nonfoot_sensor.primary_names)
    if not nonfoot_names or len(nonfoot_names) != len(set(nonfoot_names)):
        raise RuntimeError('Missing or ambiguous replay nonfoot support geometry')
    native = ActuationSubstepTrace(env, max_substeps=(settle+planned)*decimation, world_ids=plan.traced_ids)
    policy_trace = (ReplayActorTrace(env, actor, plan.traced_ids, steps=settle+planned)
                    if capture_policy_inputs else None)
    env.him_failure_trace, env.him_actuation_trace = trace, native
    case = Condition(plan.terrain_kind, plan.velocity_type, plan.range_scale)
    try:
        with policy_trace.capture() if policy_trace is not None else nullcontext():
            rows, seconds = evaluate_batch(env, actor, case, plan.tests, 0, plan.seed,
                                          terrain_bank(plan.terrain_kind), 0, info['clip_actions'], destination)
        write_json(destination/'all_replay_trials.json', rows)
    finally:
        samples, active = native.arrays()
        np.savez_compressed(destination/'native_substeps.npz', samples=samples, active=active)
        control_steps = trace.arrays()
        np.savez_compressed(destination/'control_steps.npz', **control_steps)
        if trace.initial is not None:
            np.savez_compressed(destination/'initial.npz', **trace.initial)
        if policy_trace is not None:
            policy_inputs = policy_trace.arrays()
            np.savez_compressed(destination/'actor_inputs.npz', **policy_inputs)

    result = verify_replay_batch(plan, reference, rows)
    for j, i in enumerate(plan.traced_ids):
        if array_sha(trace.initial['qpos'][j], trace.initial['qvel'][j]) != rows[i]['initial_sha']:
            raise ValueError('Saved reset state differs from the frozen evaluator initial state')
    if not np.array_equal(active, np.repeat(control_steps['active'], decimation, axis=0)):
        raise ValueError('Native force and kinematic masks do not describe the same control steps')
    policy_evidence = (policy_trace.verify(policy_inputs, control_steps, clip_actions=info['clip_actions'])
                       if policy_trace is not None else None)
    kinematics = trace.verify({r['test']: r for r in rows}, settle_steps=settle, dt=STEP_DT, patch_size=PATCH_SIZE)
    tracking_bias = analyze_tracking_trace(control_steps, rows, plan.traced_ids, settle_steps=settle,
                                           planned_steps=planned, step_dt=STEP_DT)
    stats = summarize_trace(native.drive, samples, active, decimation=decimation, settle_steps=settle)
    clip = audit_actuation(native.drive, *(samples[..., i] for i in range(len(native.FIELDS)))).confirmed_force_clip
    for j, r in enumerate(kinematics):
        substeps = np.flatnonzero(active[:, j] & clip[:, j].any(-1))
        r['first_confirmed_force_clip_substep'] = int(substeps[0]) if len(substeps) else None
        r['first_confirmed_force_clip_control_step'] = int(substeps[0]//decimation) if len(substeps) else None
    write_json(destination/'diagnosis.json', {**result, 'seconds': seconds, 'control_dt_s': STEP_DT,
               'decimation': decimation, 'settle_steps': settle, 'native_fields': list(native.FIELDS),
               'nonfoot_geom_names': nonfoot_names,
               'kinematics': kinematics, 'actuation': stats, 'tracking_bias': tracking_bias,
               'actor_inputs': policy_evidence,
               'actuator_model': {k: v.tolist() if isinstance(v, np.ndarray) else v for k,v in asdict(native.drive).items()}})
    return {'worlds': len(rows), 'same_outcomes': result['same_outcomes'], 'traced': result['traced'],
            'actor_inputs': policy_evidence}


def diagnostic_hooks():
    """MjLab's recorder is after its regular forward/sense and before evaluator reset."""
    from mjlab.managers.recorder_manager import RecorderTerm, RecorderTermCfg
    from mjlab.managers.metrics_manager import MetricsTermCfg

    class KinematicsRecorder(RecorderTerm):
        def record_post_reset(self, env_ids):
            del env_ids
            self._env.him_failure_trace.record_reset()

        def record_post_step(self):
            self._env.him_failure_trace.record_post_step()

    def sample_solved_substep(env):
        native = env.him_actuation_trace
        if native.size % env.cfg.decimation == 0:
            env.him_failure_trace.record_input()
        return native.record()

    return RecorderTermCfg(func=KinematicsRecorder), MetricsTermCfg(func=sample_solved_substep, per_substep=True)


def diagnostic_support_sensor():
    """Passive, diagnostic-only force on each non-foot collision geometry."""
    from mjlab.sensor import ContactMatch, ContactSensorCfg

    feet = tuple(f'{leg}_foot_collision' for leg in ('FR', 'FL', 'RR', 'RL'))
    return ContactSensorCfg(name=NONFOOT_SENSOR,
                            primary=ContactMatch(mode='geom', pattern=r'.*_collision\d*$',
                                                 entity='robot', exclude=feet),
                            secondary=ContactMatch(mode='body', pattern='terrain'),
                            fields=('found', 'force'), reduce='netforce', num_slots=1)


def worker(args):
    scope = require_supervised_job(args.ledger, STAGE, root=ROOT, required_files=FILES)
    # Frozen protocol/evaluation imports can transitively import mjlab. Select
    # and verify the dependency before those imports, not just before stepping.
    runtime = configure_replay_runtime()
    output = args.output_dir.resolve()
    if output != Path(scope['campaign'])/STAGE:
        raise ValueError('Worker output must be its unique supervised stage directory')
    contract = read_json(args.contract)
    plan, refs, comparison = resolve_plan(args, contract)
    parent = Path(scope['campaign'])
    _, review, frozen = admitted_replay_inputs(args, contract, refs, read_json(parent/'source_hashes.json'))
    if (frozen != read_json(parent/'frozen_inputs.json')
            or review != read_json(parent/'reference_decision.json')
            or json.loads(json.dumps(asdict(plan))) != read_json(parent/'replay_plan.json')
            or comparison != read_json(parent/'equal_update_comparison.json')
            or args.capture_policy_inputs is not read_json(parent/'state.json')['capture_policy_inputs']):
        raise RuntimeError('Reproduction identity changed after supervision began')
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.utils.torch import configure_torch_backends
    from src.benchmarks.blind_loco.policy import load_policy, state_sha
    from src.benchmarks.blind_loco.runner import compiled_physics_sha, software_snapshot
    from src.benchmarks.him_tracking.protocol import STEP_DT, terrain_bank
    from src.benchmarks.him_tracking.terrains import make_environment_cfg
    from src.nan_diagnostics import install_nan_diagnostics

    output.mkdir(exist_ok=False)
    result = {**scope, 'status': 'running', 'runtime': runtime, 'plan': asdict(plan),
              'equal_update_comparison': comparison, 'no_learning': True, 'not_acceptance_evaluation': True, 'weights': {}}
    try:
        configure_torch_backends()
        software, _ = software_snapshot('cuda:0')
        for label, (reference, manifest, rows) in zip(('before', 'after'), refs, strict=True):
            for key in ('packages', 'python', 'torch_cuda', 'device', 'gpu'):
                if software[key] != manifest['software'][key]:
                    raise RuntimeError('Replay software or GPU identity differs: ' + key)
            checkpoint = Path(manifest['checkpoint']['path'])
            actor, history, info = load_policy(checkpoint, 'cuda:0')
            if json.loads(json.dumps(info, allow_nan=False)) != manifest['checkpoint']:
                raise RuntimeError('Loaded actor contract differs from evaluated actor')
            actor_sha = state_sha(actor)
            cfg = make_environment_cfg(terrain_bank(plan.terrain_kind), plan.worlds, history, plan.seed)
            cfg.recorders['failure_kinematics'], cfg.metrics['native_actuation'] = diagnostic_hooks()
            cfg.scene.sensors = (*cfg.scene.sensors, diagnostic_support_sensor())
            dest = output/label
            dest.mkdir()
            cfg.sim.nan_guard.enabled = True
            cfg.sim.nan_guard.output_dir = str(dest/'nan')
            env = ManagerBasedRlEnv(cfg, device='cuda:0')
            try:
                if compiled_physics_sha(env.sim.mj_model) != manifest['compiled_physics'][plan.terrain_kind] or env.step_dt != STEP_DT:
                    raise RuntimeError('Replay physics or control step differs from archived reference')
                if install_nan_diagnostics(env, task_id='paired HIM first failure replay', log_dir=dest) is None:
                    raise RuntimeError('Require detailed numerical diagnostics')
                result['weights'][label] = {'reference': str(reference), 'checkpoint': info,
                                            **observe(env, actor, info, plan, rows, dest,
                                                      capture_policy_inputs=args.capture_policy_inputs)}
            finally:
                env.close()
            if state_sha(actor) != actor_sha or sha(checkpoint) != info['sha256']:
                raise RuntimeError('Policy changed during inference-only replay')
            write_json(output/'manifest.json', result)
        result['status'] = 'complete'
    except BaseException as error:
        result.update(status='failed', error=repr(error))
        raise
    finally:
        write_json(output/'manifest.json', result)
        write_json(output/'artifact_manifest.json', {str(p.relative_to(output)): sha(p)
                   for p in output.rglob('*') if p.is_file() and p.name != 'artifact_manifest.json'})


def configure_replay_runtime():
    from src.mujoco_warp_runtime import verify_runtime

    runtime = verify_runtime()
    validate_runtime_provenance(runtime)
    return runtime


def supervise(args):
    # Identical locks and accounting path to the training/evaluation driver.
    with GPU_LOCK.open('a') as gpu, args.ledger.with_suffix('.lock').open('a') as budget:
        fcntl.flock(gpu, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(budget, fcntl.LOCK_EX | fcntl.LOCK_NB)
        contract, contract_sha = read_json(args.contract), sha(args.contract)
        ledger = read_json(args.ledger)
        limits = contract['limits']
        if (ledger['contract_sha256'] != contract_sha
                or ledger['limit_gpu_seconds'] != limits['server_gpu_hours'] * 3600
                or any(j['status'] == 'running' for j in ledger['jobs'])):
            raise RuntimeError('Ledger identity or ownership has not cleared')
        if not candidate_capacity_available(len(ledger['candidate_configurations']), limits['major_candidate_training_configurations']):
            raise BudgetExceeded('Candidate cap reached')
        plan, references, comparison = resolve_plan(args, contract)
        paths = set(source_paths()) | {ROOT/p for p in (*FILES, 'scripts/benchmark_blind_loco.py')}
        fingerprints = {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths)}
        reference_state, review, frozen = admitted_replay_inputs(args, contract, references, fingerprints)
        seed = reference_state['seed']
        if type(seed) is not int or seed not in contract['evaluation']['formal']['independent_training_seeds']:
            raise ValueError('Require a registered training seed from the reference campaign')
        campaign = ReplaySupervisor(argparse.Namespace(**{**vars(args), 'seed': seed}))
        campaign.contract, campaign.contract_sha, campaign.ledger = contract, contract_sha, ledger
        occupied = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip()
        if occupied:
            raise RuntimeError('No idle server GPU for replay: ' + occupied)
        validate_selected_runtime(ROOT/'mujoco_warp.runtime.local.json')
        campaign.fingerprints = fingerprints
        campaign.reused_artifacts = frozen
        campaign.guard()
        campaign.output.mkdir(parents=True, exist_ok=False)
        campaign.owns_ledger = campaign.owns_output = True
        write_json(campaign.output/'source_hashes.json', campaign.fingerprints)
        write_json(campaign.output/'frozen_inputs.json', campaign.reused_artifacts)
        write_json(campaign.output/'reference_decision.json', review)
        write_json(campaign.output/'replay_plan.json', asdict(plan))
        write_json(campaign.output/'equal_update_comparison.json', comparison)
        campaign.state.update(stage='ready', workflow='paired_first_failure_replay', training_started=False,
                              evaluation_seed=plan.seed,
                              capture_policy_inputs=args.capture_policy_inputs,
                              reference_campaign_state=str(args.campaign_state))
        campaign.publish()
        try:
            command = [sys.executable, '-u', '-m', 'scripts.run_him_failure_replay', '--worker',
                       '--ledger', str(args.ledger), '--campaign-state', str(args.campaign_state),
                       '--output-dir', str(campaign.output/STAGE), '--condition', args.condition,
                       '--references', *(str(d) for d in args.references)]
            if args.capture_policy_inputs:
                command.append('--capture-policy-inputs')
            if args.comparison_campaign_state is not None:
                command.extend(['--comparison-campaign-state', str(args.comparison_campaign_state)])
            if args.trace_ids is not None:
                command.extend(['--trace-ids', *(str(i) for i in args.trace_ids)])
            campaign.run(STAGE, command, gpu=True, timeout_seconds=900)
            campaign.guard()
            stage_output = campaign.output/STAGE
            report = read_json(stage_output/'manifest.json')
            proof = read_json(stage_output/'artifact_manifest.json')
            expected = {'manifest.json'} | {f'{label}/{name}' for label in ('before', 'after')
                for name in ('all_replay_trials.json', 'control_steps.npz', 'native_substeps.npz', 'initial.npz', 'diagnosis.json')}
            if args.capture_policy_inputs:
                expected.update(f'{label}/actor_inputs.npz' for label in ('before', 'after'))
            if not expected <= proof.keys() or any(sha(stage_output/name) != proof[name] for name in expected):
                raise RuntimeError('Replay artifact integrity or coverage differs')
            if report['status'] != 'complete' or set(report['weights']) != {'before', 'after'}:
                raise RuntimeError('Incomplete paired replay evidence')
            campaign.state.update(status='complete', stage='replay_verified', replay=str(campaign.output/STAGE), finished=now())
        except BaseException as error:
            status = ('paused_user' if isinstance(error, UserHold) and 'PAUSE' in str(error) else
                      'stopped_user' if isinstance(error, UserHold) else
                      'stopped_budget' if isinstance(error, BudgetExceeded) else 'failed')
            campaign.state.update(status=status, error=repr(error), finished=now())
            raise
        finally:
            campaign.stop_child()
            campaign.publish()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ledger', type=Path, required=True)
    p.add_argument('--campaign-state', type=Path, required=True)
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--references', type=Path, nargs=2, required=True, metavar=('BEFORE', 'AFTER'))
    p.add_argument('--condition', default=CONDITIONS[0])
    p.add_argument('--comparison-campaign-state', type=Path,
                   help='Second original campaign state, for an equal-update, equal-scale comparison')
    p.add_argument('--trace-ids', type=int, nargs='+', help='Declared telemetry IDs for chronological or equal-update replay; all original worlds still run')
    p.add_argument('--plan-only', action='store_true', help='Validate and print the replay plan without locks, output directories or GPU work')
    p.add_argument('--capture-policy-inputs', action='store_true',
                   help='Passively archive the evaluated actor input, predicted and true velocity, and raw action for traced worlds')
    p.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.comparison_campaign_state is not None:
        if args.trace_ids is None or not args.capture_policy_inputs:
            p.error('Equal-update comparison requires explicit --trace-ids and --capture-policy-inputs')
        args.comparison_campaign_state = args.comparison_campaign_state.resolve(strict=True)
    elif args.trace_ids is not None and not args.capture_policy_inputs:
        p.error('Declared-world replay requires --capture-policy-inputs')
    if args.plan_only and (args.worker or args.output_dir is not None):
        p.error('--plan-only never executes a worker or writes an output directory')
    if not args.plan_only and args.output_dir is None:
        p.error('--output-dir is required to run a replay')
    require_server_workspace(ROOT)
    args.ledger = args.ledger.resolve(strict=True)
    args.contract = args.ledger.parent/'goal_contract.json'
    args.campaign_state = args.campaign_state.resolve(strict=True)
    args.references = [p.resolve(strict=True) for p in args.references]
    if args.plan_only:
        if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
            p.error('CPU planning requires CUDA_VISIBLE_DEVICES to be empty')
        configure_replay_runtime()
        plan, _, comparison = resolve_plan(args, read_json(args.contract))
        print(json.dumps({'plan': asdict(plan), 'comparison': comparison, 'gpu_work_started': False}, indent=2))
        return
    args.max_wall_hours = .5

    def interrupted(signum, _frame):
        raise RuntimeError(f'Signal {signum}; retain replay evidence; do not retry automatically')

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    (worker if args.worker else supervise)(args)


if __name__ == '__main__':
    main()
