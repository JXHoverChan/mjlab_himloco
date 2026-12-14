"""Read-only, CPU audit of LP weights and submitted episodes between two saved stages.

Snapshots are instantaneous allocation probabilities, not counts or transition
exposure. Intermediate weights have freshly observed hashes, not independently
published completion events. Temperature sweeps freeze the observed progress.
"""
from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def sha(data):
    return sha256(data).hexdigest()


def canonical(data):
    return sha(json.dumps(data, sort_keys=True, separators=(',', ':'), allow_nan=False).encode())


def probabilities(progress, temperature):
    """Rows are complete all-task snapshots of the adaptive sampler."""
    values = np.asarray(progress, dtype=np.float64)
    if (values.ndim != 2 or min(values.shape) < 1 or not np.isfinite(values).all()
            or not np.isfinite(temperature) or temperature <= 0):
        raise ValueError('Invalid learning progress or temperature')
    unscaled = np.exp((values - values.max(axis=1, keepdims=True)) / temperature)
    return unscaled / unscaled.sum(axis=1, keepdims=True)


def allocation_summary(p):
    if (p.ndim != 2 or len(p) < 2 or not np.isfinite(p).all() or (p < 0).any()
            or not np.allclose(p.sum(axis=1), 1., rtol=0., atol=1e-12)):
        raise ValueError('Require a series of all-task probability distributions')
    q = np.zeros_like(p)
    np.log(p, out=q, where=p > 0)
    effective = np.exp(-(p * q).sum(axis=1))
    uniform = 1 / p.shape[1]
    return {'median_effective_tasks': float(np.median(effective)),
            'median_adjacent_total_variation': float(np.median(.5*np.abs(np.diff(p, axis=0)).sum(axis=1))),
            'median_snapshot_tv_from_uniform': float(np.median(.5*np.abs(p-uniform).sum(axis=1))),
            'average_snapshot_tv_from_uniform': float(.5*np.abs(p.mean(axis=0)-uniform).sum())}


def episode_profile(counts, prob, scope, group):
    """Count natural endings (including failures); do not infer starts or steps."""
    counts, prob = np.asarray(counts), np.asarray(prob)
    scope, group = np.asarray(scope, dtype=bool), np.asarray(group, dtype=bool)
    if (counts.ndim != 2 or len(counts) < 2 or counts.shape != prob.shape or counts.dtype.kind not in 'iu'
            or (counts < 0).any() or scope.shape != (counts.shape[1],) or group.shape != scope.shape
            or not scope.any() or not group.any() or (group & ~scope).any()):
        raise ValueError('Episode series or task scope does not match')
    ended = np.diff(counts.astype(np.int64), axis=0)
    if (ended < 0).any():
        raise ValueError('Cumulative task counts regressed within the training segment')
    denom = ended[:, scope].sum(axis=1)
    if (denom <= 0).any():
        raise ValueError('No ended episode in part of the requested scope')
    num = ended[:, group].sum(axis=1)
    p_scope = prob[:, scope].sum(axis=1)
    if not np.isfinite(prob).all() or (prob < 0).any() or (p_scope <= 0).any():
        raise ValueError('Invalid task probabilities')
    nominal = prob[:, group].sum(axis=1)/p_scope
    return {'uniform_share': float(group.sum()/scope.sum()),
            'nominal_share_at_start': float(nominal[0]), 'nominal_share_at_end': float(nominal[-1]),
            'nominal_share_min_max': [float(nominal.min()), float(nominal.max())],
            'submitted_episodes': int(num.sum()), 'submitted_scope_episodes': int(denom.sum()),
            'submitted_share': float(num.sum()/denom.sum()),
            'submitted_episodes_by_interval': num.tolist(), 'submitted_scope_by_interval': denom.tolist()}


def read_stage(campaign, state, updates, provenance):
    (stage,) = (s for s in state['stages'] if s['completed_updates'] == updates)
    tag = f'train_{updates}'
    run = Path(read(campaign/tag/'run_directory.json')['run_dir']).resolve(strict=True)
    event = read(run/'checkpoint_complete.json')
    path = run/f'model_{updates-1}.pt'
    saved = stage['assessment']['checkpoint']
    if (state['exit_codes'][tag] != 0 or state['exit_codes'][f'checkpoint_{updates}'] != 0
            or event['checkpoint'] != stage['checkpoint'] or event['checkpoint'] != str(path)
            or saved['path'] != str(path) or saved['sha256'] != event['sha256']
            or saved['iteration'] != updates-1 or event['completed_updates'] != updates
            or event['nan_guard_enabled'] is not True or event['guard_class'] != 'TrainingNanGuard'):
        raise ValueError(f'Unpublished or unguarded training stage: {path}')
    runtime = run/'params/runtime_rank0.json'
    data = runtime.read_bytes()
    provenance(json.loads(data))
    return run, event, sha(data)


def read_snapshot(torch, path, updates, expected=None):
    with path.open('rb') as stream:
        before = os.fstat(stream.fileno())
        raw = stream.read()
        after = os.fstat(stream.fileno())
    now = path.stat()
    identity = lambda st: (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
    digest = sha(raw)
    if identity(before) != identity(after) or identity(before) != identity(now):
        raise RuntimeError(f'Archive changed while being read: {path}')
    if expected is not None and expected != digest:
        raise ValueError(f'Checkpoint digest differs from publication: {path}')
    checkpoint = torch.load(BytesIO(raw), map_location='cpu', weights_only=True)
    state = checkpoint['infos']['lp_acrl']
    contract = state['contract']
    if checkpoint['iter'] != updates-1 or canonical(contract) != state['contract_sha256']:
        raise ValueError(f'Checkpoint update or task catalogue digest differs: {path}')
    fields = ('samples', 'windows', 'partial_count', 'progress', 'probabilities')
    c, w, partial, progress, p = (state[k].numpy() for k in fields)
    cfg = contract['cfg']
    if (cfg['sampling'] != 'adaptive' or not all(x.shape == (len(contract['tasks']),) for x in (c,w,partial,progress,p))
            or any(x.dtype.kind != 'i' for x in (c,w,partial)) or (w < 2).any()
            or (partial < 0).any() or (partial >= cfg['window_size']).any()
            or not np.array_equal(c, w*cfg['window_size'] + partial) or int(c.sum()) != state['clock']
            or not np.allclose(p, probabilities(progress[None, :], cfg['temperature'])[0], rtol=0., atol=1e-14)):
        raise ValueError(f'Archive is not a consistent, fully active adaptive LP snapshot: {path}')
    return contract, c, progress, p, {'path': str(path), 'sha256': digest, 'updates': updates,
                                      'published': expected is not None, 'clock': int(c.sum())}


def archive(torch, state_path, first, last, stride, provenance):
    state, campaign = read(state_path), state_path.parent
    plan = read(campaign/'plan.json')
    if plan['version'] != state['version'] or plan['seed'] != state['seed']:
        raise ValueError('Mismatched campaign version or training seed')
    exposure = {k: plan[k] for k in ('seed', 'rollout_steps', 'optimizer_epochs', 'optimizer_minibatches')}
    exposure['num_envs'] = state['selected_num_envs']
    early, early_event, early_runtime = read_stage(campaign, state, first, provenance)
    late, late_event, late_runtime = read_stage(campaign, state, last, provenance)
    resume = read(late/'params/resume.json')
    if (resume['checkpoint_sha256'] != early_event['sha256'] or resume['checkpoint'] != early_event['checkpoint']
            or resume['completed_iterations'] != first or resume['total_iterations'] != last
            or resume['physical_state_restored'] is not False):
        raise ValueError('Requested interval is not a single archived continuation segment')
    contract = None
    counts, scores, prob, records = [], [], [], []
    for n in range(first, last+1, stride):
        folder = early if n == first else late
        endpoint = early_event if n == first else late_event if n == last else None
        current, c, progress, p, record = read_snapshot(torch, folder/f'model_{n-1}.pt', n,
                                                       None if endpoint is None else endpoint['sha256'])
        if contract is not None and current != contract:
            raise ValueError('Task, score or environment contract changed within the interval')
        contract = current
        counts.append(c)
        scores.append(progress)
        prob.append(p)
        records.append(record)
    return state['version'], exposure, contract, np.array(counts), np.array(scores), np.array(prob), records, [early_runtime, late_runtime]


def describe(archive_data):
    version, exposure, contract, counts, progress, prob, records, runtime = archive_data
    tasks, commands = contract['tasks'], contract['commands']
    terr = np.array([t['terrain'] for t in tasks])
    task_commands = [commands[t['command_index']] for t in tasks]
    yaw = np.array([cmd[0] == 'yaw' for cmd in task_commands])
    fast = np.array([tuple(cmd) == ('yaw', 1., 2.) for cmd in task_commands])
    combo = np.array([cmd[0] == 'combined' for cmd in task_commands])
    groups = {}
    for name, scope in {'all': np.ones(len(tasks), dtype=bool), 'slopes': np.isin(terr, ['hf_pyramid_slope', 'hf_pyramid_slope_inv']),
                        'stairs': np.isin(terr, ['pyramid_stairs', 'pyramid_stairs_inv']),
                        'random_rough': terr == 'random_rough'}.items():
        groups[name] = {key: episode_profile(counts, prob, scope, scope & mask)
                        for key, mask in {'yaw': yaw, 'yaw_1_to_2_rad_s': fast, 'combined': combo}.items()}
    ended = counts[-1] - counts[0]
    realized_tv = .5*np.abs(ended/ended.sum()-1/len(tasks)).sum()
    temps = dict.fromkeys((contract['cfg']['temperature'], .1, .03, .01))
    return {'version': version, 'exposure': exposure, 'snapshots': records, 'runtime_sha256_at_endpoints': runtime,
            'by_scope': groups, 'submitted_episodes_total_variation_from_uniform': float(realized_tv),
            'all_tasks_allocation_by_temperature': {
                str(t): allocation_summary(probabilities(progress, t)) for t in temps}}


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('--reference-state', type=Path, required=True)
    p.add_argument('--candidate-state', type=Path, required=True)
    p.add_argument('--first', type=int, required=True)
    p.add_argument('--last', type=int, required=True)
    p.add_argument('--stride', type=int, default=100)
    args = p.parse_args()
    if args.stride < 1 or not 0 < args.first < args.last or (args.last-args.first) % args.stride:
        p.error('Require increasing, equally spaced archive indexes including both endpoints')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('Run the archive audit with CUDA_VISIBLE_DEVICES empty')
    import torch
    from scripts.run_lp_acrl_cycle import validate_runtime_provenance, validate_selected_runtime
    from src.experiment_control.server_runtime import require_server_workspace

    root = require_server_workspace(Path.cwd())
    dependency = validate_selected_runtime(root/'mujoco_warp.runtime.local.json')['expected_sha256']
    a,b = (archive(torch, s.resolve(strict=True), args.first, args.last, args.stride, validate_runtime_provenance)
           for s in (args.reference_state,args.candidate_state))
    if (a[0] == b[0] or a[1] != b[1] or any(a[2][k] != b[2][k] for k in
            ('cfg', 'tasks', 'commands', 'command_box_min', 'command_box_max'))):
        raise ValueError('Expected two different versions with the same sampler and training scale')
    left,right = (r[2]['context'] for r in (a,b))
    if (left['initial_states']['content_sha256'] != right['initial_states']['content_sha256']
            or left['terrain_bank'] != right['terrain_bank']):
        raise ValueError('Physical terrain or initial-pose bank differs')
    if torch.cuda.is_initialized():
        raise RuntimeError('CPU archive audit initialized CUDA')
    print(json.dumps({'observed_at_utc': datetime.now(timezone.utc).isoformat(), 'no_gpu': True,
                      'runtime_fingerprints': dependency, 'pose_content_sha256': left['initial_states']['content_sha256'],
                      'versions': {a[0]: describe(a), b[0]: describe(b)}}, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
