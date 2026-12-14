"""Run the reviewed server-only Go2 HIM 5.15 complete-terrain consolidation."""
from __future__ import annotations

from src.experiment_control.server_runtime import candidate_capacity_available

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import statistics
import sys
import time

from scripts.run_blind_locomotion_campaign import Campaign, UserHold, campaign_source_paths
from scripts.run_lp_acrl_cycle import now, sha, validate_runtime_provenance, write_json
from src.experiment_control.paper_tracking_goal import assess_benchmark
from src.experiment_control.server_runtime import GPU_LOCK, require_server_workspace, validate_gpu_ledger_binding

ROOT = Path(__file__).resolve().parents[1]
VERSION = '5.15'
CANDIDATE = '5.15-complete-terrain-consolidation-env16384-mb8'
START, TARGET, ENVS, STEPS = 26001, 30001, 16384, 24
SEEDS = (20261010, 20261110)
TRAIN_TIMEOUT = 32400


def read(path):
    return json.loads(Path(path).read_bytes())


def closure(root):
    return {str(p.relative_to(root)) for p in campaign_source_paths(capture_posture=True)} | {
        'scripts/probe_him_mirror_capacity.py', 'scripts/continue_blind_locomotion_campaign.py',
        'scripts/run_him_terrain_candidate.py', 'scripts/prepare_him_terrain_transfer.py',
        'scripts/probe_terrain_bvh_layout.py', 'src/terrain_ray_probe.py',
        'scripts/probe_him_ccd_workspace.py', 'scripts/prepare_mujoco_warp_ccd_workspace.py',
        'patches/mujoco_warp_3_11_ccd_workspace/manifest.json',
        'patches/mujoco_warp_3_11_ccd_workspace/persistent_workspace.patch',
    }


def training_receipt(run, plan):
    runtime = read(run/'params/runtime_rank0.json')
    validate_runtime_provenance(runtime)
    resume = read(run/'params/resume.json')
    if (runtime['distribution_versions'] != read(plan['parent_runtime'])['distribution_versions']
            or resume['checkpoint'] != plan['checkpoint']
            or resume['checkpoint_sha256'] != plan['immutable'][plan['checkpoint']]
            or resume['completed_iterations'] != START or resume['total_iterations'] != TARGET
            or resume['additional_iterations'] != TARGET - START
            or resume['physical_state_restored'] is not False):
        raise RuntimeError('Live training dependency, restore, or iteration contract differs')
    return resume


class EngineeringCampaign(Campaign):
    def guard(self):
        super().guard()
        if self.state['stage'] != f'train_{TARGET}' or self.child is None or self.state['startup_verified']:
            return
        text = (self.output/f'train_{TARGET}.log').read_text(errors='replace')
        updates = [float(v) for v in re.findall(r'Iteration time:\s*([\d.]+)s', text)]
        if len(updates) < 24:
            return
        run = Path(read(self.output/'train'/'run_directory.json')['run_dir'])
        resume = training_receipt(run, self.plan)
        steady = updates[4:24]
        if 'actor_mirror_loss:' in text or not all(math.isfinite(v) and v > 0 for v in updates[:24]):
            raise RuntimeError('Invalid full-update timing or unexpected mirror optimization')
        pairs = [(int(row[2]), int(row[3])) for line in (self.output/f'train_{TARGET}.gpu.csv').read_text().splitlines()
                 if len(row := line.split(',')) == 5 and all(s.strip().isdigit() for s in row[2:4])]
        peak = max((used for used, _ in pairs), default=0)
        headroom = {total - peak for _, total in pairs}
        if len(pairs) < 24 or not peak or len(headroom) != 1 or min(headroom) < 512:
            raise RuntimeError('Insufficient measured GPU memory headroom for full-scale continuation')
        median = statistics.median(steady)
        p90 = statistics.quantiles(steady, n=10, method='inclusive')[8]
        remaining = time.monotonic() - self.job_started + (TARGET - START - 24) * p90
        if remaining >= TRAIN_TIMEOUT:
            raise RuntimeError('Measured full-update rate does not fit the job deadline')
        evidence = dict(resume=resume, measured_updates=24, num_envs=ENVS, rollout_steps=STEPS,
                        peak_mib=peak, headroom_mib=min(headroom), median_update_seconds=median,
                        update_seconds_p90=p90, environment_steps_per_second=ENVS * STEPS / median,
                        projected_total_gpu_seconds=remaining, run_dir=str(run))
        write_json(self.output/'capacity.json', evidence)
        self.state.update(startup_verified=True, capacity=evidence, run_dir=str(run))


def review_screen(current, references, posture):
    """Engineering promotion, not a substitute for the frozen formal thresholds."""
    result = {}
    for seed in SEEDS:
        a, b = current[str(seed)], references[str(seed)]
        xy, before = (r['macro']['linear_error']['error'] for r in (a, b))
        slope, old_slope = (next(x['error'] for x in r['cell_checks'] if
            (x['condition'], x['metric']) == ('slopes_combined_r2', 'linear_error')) for r in (a, b))
        result[str(seed)] = dict(linear_relative_gain=1 - xy/before, slope_relative_gain=1 - slope/old_slope,
            survival_delta=a['overall_survival']-b['overall_survival'], angle_ok=a['macro']['angular_error']['passed'])
    rows = list(result.values())
    macro_gain = all(r['linear_relative_gain'] >= .02 for r in rows)
    slope_gain = all(r['slope_relative_gain'] >= .10 and r['linear_relative_gain'] >= 0 for r in rows)
    passed = (posture['accepted'] is True and (macro_gain or slope_gain)
              and all(r['survival_delta'] >= 0 and r['angle_ok'] for r in rows))
    return dict(passed=passed, layouts=result, posture_accepted=posture['accepted'], formal_goal_complete=False)


def validate(plan, path, output):
    if (ROOT.name != VERSION or Path(plan['source_root']) != ROOT or Path(plan['output']) != output
            or json.loads(path.read_bytes()) != plan or output.exists() or plan['candidate'] != CANDIDATE):
        raise ValueError('Wrong campaign release or plan, or output already exists')
    contract, ledger = (output.parent / n for n in ('goal_contract.json', 'gpu_ledger.json'))
    c, l = read(contract), read(ledger)
    if sha(contract) != plan['contract_sha256'] or validate_gpu_ledger_binding(l, c, sha(contract)) is not None:
        raise ValueError('Wrong active unbounded-duration goal contract')
    if (not candidate_capacity_available(len(l['candidate_configurations']), c['limits']['major_candidate_training_configurations'])
            or CANDIDATE in l['candidate_configurations'] or TARGET > c['limits']['successful_updates_per_formal_run']
            or c['limits']['local_gpu_allowed'] or any(j['status'] == 'running' for j in l['jobs'])):
        raise RuntimeError('No reviewed training slot is available')
    source = read(plan['source_manifest'])
    if set(source) != closure(ROOT) or any(sha(ROOT/f) != h for f,h in source.items()):
        raise RuntimeError('Incomplete or changed frozen release')
    immutable = plan['immutable']
    required = {plan[k] for k in ('parent_runtime','checkpoint','previous_state','initial_state_proof',
                                  'source_manifest','cpu_receipt','control_result','parent_checkpoint','terrain_admission_state',
                                  'ccd_admission_result','ccd_admission_state','ccd_admission_plan','resource_failure_state',
                                  'previous_plan','previous_result','parent_completion')}
    if not required <= immutable.keys() or any(sha(f) != h for f,h in immutable.items()):
        raise RuntimeError('Frozen preparation or comparison identity differs')
    from src.experiment_control.ccd_workspace_admission import validate_gpu_admission
    patch = read(ROOT/'patches/mujoco_warp_3_11_ccd_workspace/manifest.json')
    ccd_state, ccd_result = read(plan['ccd_admission_state']), read(plan['ccd_admission_result'])
    validate_gpu_admission(ccd_result, ccd_state, original_sha256=patch['parent_sha256'],
                           prepared_sha256=patch['patched_sha256'])
    if (ccd_state['result'] != plan['ccd_admission_result']
            or ccd_state['result_sha256'] != sha(plan['ccd_admission_result'])
            or Path(f'/proc/{ccd_state["driver_pid"]}').exists()):
        raise RuntimeError('CCD differential supervisor is incomplete or evidence changed')
    failure = read(plan['resource_failure_state'])
    if (failure['status'] != 'failed' or failure['completed_updates'] != 22001
            or failure['training_started'] is not True or failure['child_pid'] is not None
            or Path(f'/proc/{failure["driver_pid"]}').exists()):
        raise RuntimeError('Previous failure is not the exact preserved resource case')
    previous = read(plan['previous_state'])
    if (previous['status'], previous['stage'], previous['child_pid']) != ('needs_diagnosis','engineering_review',None):
        raise RuntimeError('Previous campaign is not the expected terminal assessment')
    if Path(f'/proc/{previous["driver_pid"]}').exists():
        raise RuntimeError('Previous driver may still be alive')
    for parent in (output.parent, Path(plan['previous_state']).parent):
        if any((parent/n).exists() for n in ('PAUSE','STOP','MANUAL_GOAL_HOLD')):
            raise UserHold(f'Explicit hold under {parent}')
    previous_plan = read(plan['previous_plan'])
    if (previous_plan['version'] != '5.14'
            or previous_plan['output'] != str(Path(plan['previous_state']).parent)
            or previous_plan['checkpoint'] != plan['terrain_prepared_checkpoint']
            or previous_plan['initial_state_proof'] != plan['initial_state_proof']
            or previous_plan['ccd_admission_result'] != plan['ccd_admission_result']
            or previous['result'] != plan['previous_result']
            or previous['result_sha256'] != sha(plan['previous_result'])):
        raise RuntimeError('Reviewed complete-terrain predecessor or inherited admission differs')
    receipt = read(plan['cpu_receipt'])
    if (receipt['converted']['checkpoint_sha256'] != immutable[plan['checkpoint']]
            or receipt['command_template'] != plan['train_argv'] or receipt['num_tasks'] != 1701
            or receipt['preparation_seconds'] != [0.5,1.5] or receipt['source_manifest_sha256'] != sha(plan['source_manifest'])
            or receipt['reward_profile'] != 'paper_stable_rest'
            or receipt['terrain_profile'] != 'complete_v1'
            or receipt['learned_state_preserved'] is not True
            or receipt['curriculum_reset'] is not False
            or receipt['curriculum_clock'] <= 0
            or receipt['checkpoint_reused_byte_for_byte'] is not True):
        raise RuntimeError('Missing exact command and checkpoint CPU admission')
    parent = read(plan['previous_state'])
    admission = read(plan['terrain_admission_state'])
    completion = read(plan['parent_completion'])
    if (sha(plan['parent_checkpoint']) != parent['checkpoint_sha256']
            or parent['checkpoint'] != plan['parent_checkpoint'] or parent['completed_updates'] != START
            or parent['posture_assessments'][str(START)]['accepted'] is not True
            or admission['status'] != 'needs_diagnosis' or admission['stage'] != 'terrain_transfer_admitted'
            or admission['prepared_checkpoint_sha256'] != immutable[plan['terrain_prepared_checkpoint']]
            or plan['checkpoint'] != plan['parent_checkpoint']
            or completion['checkpoint'] != plan['checkpoint']
            or completion['sha256'] != immutable[plan['checkpoint']]
            or completion['completed_updates'] != START
            or completion['nan_guard_enabled'] is not True
            or completion['guard_class'] != 'TrainingNanGuard'
            or sha(plan['parent_checkpoint']) != receipt['parent_checkpoint_sha256']):
        raise RuntimeError('Starting policy or actual complete-terrain transfer admission differs')
    return contract, ledger, c, l, source


def execute(campaign):
    plan, output = campaign.plan, campaign.output
    from scripts.continue_blind_locomotion_campaign import checkpoint_validation_command

    (output/'train').mkdir()
    campaign.state['training_started'] = True
    campaign.run(f'train_{TARGET}', plan['train_argv'], timeout_seconds=TRAIN_TIMEOUT)
    run = Path(read(output/'train'/'run_directory.json')['run_dir'])
    training_receipt(run, plan)
    checkpoint = run/f'model_{TARGET-1}.pt'
    completion = read(run/'checkpoint_complete.json')
    if (not campaign.state['startup_verified'] or completion['checkpoint'] != str(checkpoint)
            or completion['sha256'] != sha(checkpoint) or completion['completed_updates'] != TARGET
            or completion['nan_guard_enabled'] is not True or completion['guard_class'] != 'TrainingNanGuard'):
        raise RuntimeError('Missing full-update capacity or guarded checkpoint evidence')
    campaign.run('verify_checkpoint', checkpoint_validation_command(sys.executable, checkpoint, TARGET,
        plan['initial_state_proof'], use_epte_score=True), gpu=False, timeout_seconds=90)
    campaign.reused_artifacts[str(checkpoint)] = completion['sha256']
    campaign.state.update(completed_updates=TARGET, checkpoint=str(checkpoint), checkpoint_sha256=completion['sha256'])
    campaign.publish()
    control = read(plan['control_result'])['arms']['control']
    current, references, predecessors = {}, {}, {}
    previous_batch = read(plan['previous_result'])['batch']
    previous_by_seed = {str(a['evaluation_seed']): a for a in
                       (previous_batch['assessment'], previous_batch['second_evaluation_seed'])}
    for seed in SEEDS:
        key = str(seed)
        stage = f'eval_{TARGET}_seed{seed}'
        directory = output/stage
        ref = control['tracking'][key]['directory']
        campaign.run(stage, [sys.executable,'-u','-m','scripts.benchmark_him_tracking','run',
            '--checkpoint',str(checkpoint),'--label',f'Go2 HIM {VERSION} {TARGET}',
            '--tests','512','--repeats','1','--batch-size','512','--seed',key,'--device','cuda:0',
            '--output-dir',str(directory)], timeout_seconds=360)
        validate_runtime_provenance(read(directory/'runtime.json'))
        campaign.run(stage+'_compare',[sys.executable,'-m','scripts.benchmark_him_tracking','compare',
            ref,str(directory),'--output-dir',str(output/(stage+'_vs_4_1_control'))],gpu=False,timeout_seconds=120)
        a, b = (assess_benchmark(campaign.contract, d) for d in (directory, ref))
        if (a['checkpoint']['sha256'] != completion['sha256'] or b['checkpoint']['sha256'] != control['identity']['sha256']
                or any(r['evaluation_seed'] != seed or r['total_trials'] != 18*512 for r in (a,b))):
            raise RuntimeError('Unexpected assessment population or weights')
        prior = assess_benchmark(campaign.contract, previous_by_seed[key]['directory'])
        if (prior['checkpoint']['sha256'] != plan['immutable'][plan['checkpoint']]
                or prior['evaluation_seed'] != seed or prior['total_trials'] != 18*512):
            raise RuntimeError('Previous assessment is not the reviewed same-layout population')
        campaign.run(stage+'_vs_5_14', [sys.executable,'-m','scripts.benchmark_him_tracking','compare',
            prior['directory'],str(directory),'--output-dir',str(output/(stage+'_vs_5_14'))],
            gpu=False,timeout_seconds=120)
        current[key], references[key], predecessors[key] = a, b, prior
        write_json(output/(stage+'_assessment.json'), a)
    campaign.posture_reference = dict(cpu_reference_directory=plan['posture_cpu_reference'], admitted_num_envs=[ENVS])
    campaign.measure_posture(TARGET, checkpoint)
    posture = campaign.state['posture_assessments'][str(TARGET)]
    stage_result = dict(completed_updates=TARGET, assessment=current[str(SEEDS[0])],
                        second_evaluation_seed=current[str(SEEDS[1])], posture=posture)
    result = review_screen(current, references, posture)
    continuation_changes = {key: dict(
        linear_relative_gain=1-current[key]['macro']['linear_error']['error']/prior['macro']['linear_error']['error'],
        angular_relative_gain=1-current[key]['macro']['angular_error']['error']/prior['macro']['angular_error']['error'],
        survival_delta=current[key]['overall_survival']-prior['overall_survival'],
        individual_error_targets_passed=sum(cell['passed'] for cell in current[key]['cell_checks']),
    ) for key, prior in predecessors.items()}
    write_json(output/'result.json', dict(batch=stage_result, control=references, screen=result,
        predecessor=predecessors, continuation_changes=continuation_changes,
        trajectory_update_limit_reached=True))
    campaign.state.update(stages=[stage_result], status='needs_diagnosis', stage='engineering_review',
                          result=str(output/'result.json'), result_sha256=sha(output/'result.json'), finished=now())
    campaign.publish()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', required=True, type=Path)
    p.add_argument('--plan-sha256', required=True)
    p.add_argument('--preflight-only', action='store_true')
    cmd = p.parse_args()
    require_server_workspace(ROOT)
    plan = read(cmd.plan)
    output = Path(plan['output'])
    if sha(cmd.plan) != cmd.plan_sha256:
        raise ValueError('Candidate plan identity differs')
    if cmd.preflight_only:
        if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
            raise RuntimeError('Contract preflight must be CPU-only')
        validate(plan, cmd.plan, output)
        print('Exact release, unchanged successful checkpoint, preserved course, prior review and budget verified; no GPU work.')
        return

    def interrupted(signum, frame):
        raise RuntimeError(f'Signal {signum}; preserve evidence, no automatic restart')

    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, interrupted)
    with GPU_LOCK.open('a') as gpu_lock, (output.parent/'gpu_ledger.lock').open('a') as ledger_lock:
        for lock in (gpu_lock, ledger_lock):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        contract, ledger, c, l, source = validate(plan, cmd.plan, output)
        campaign = EngineeringCampaign(argparse.Namespace(contract=contract, ledger=ledger, output_dir=output,
                                  max_wall_hours=11., seed=42))
        campaign.plan = plan
        campaign.ledger, campaign.contract, campaign.contract_sha, campaign.fingerprints = l, c, sha(contract), source
        campaign.reused_artifacts = {**plan['immutable'], str(cmd.plan):cmd.plan_sha256}
        campaign.guard()
        output.mkdir()
        campaign.owns_output = campaign.owns_ledger = True
        write_json(output/'source_hashes.json', source)
        shutil.copyfile(cmd.plan, output/'plan_at_launch.json')
        campaign.state.update(version=VERSION, workflow='complete_terrain_consolidation', resource_layout='ccd_execution_lane_v1',
            completed_updates=START, selected_num_envs=ENVS, checkpoint=plan['checkpoint'], preflight_complete=True,
            training_started=False, formal_goal_complete=False, candidate=CANDIDATE)
        try:
            campaign.ledger['candidate_configurations'].append(CANDIDATE)
            campaign.publish()
            execute(campaign)
        except BaseException as exc:
            campaign.stop_child()
            campaign.state.update(status='paused_user' if isinstance(exc, UserHold) else 'failed',
                                  stage='engineering_candidate_stopped', finished=now(), error=str(exc))
            campaign.publish()
            raise


if __name__ == '__main__':
    main()
