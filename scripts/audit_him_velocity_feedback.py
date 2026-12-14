"""Read-only intervention on the planar velocity input of a recorded HIM policy.

The real trajectory, latent vector, and all other actor inputs are held fixed.
No counterfactual action is sent to a simulator or a robot.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


@torch.inference_mode()
def feedback_responses(actor, obs, features, truth):
    """Return action differences under two interventions on the same MLP input.

    At a policy that only sees c-v, replacing v with v* and replacing c with
    c-(v*-v) would give the same response. The two paths need not be equivalent
    for an actual HIM actor. Keep its encoded state fixed for both probes.
    """
    width = actor.one_step_obs_dim
    require(obs.ndim == 2 and obs.shape[1] == width and features.shape == (len(obs), actor.policy_input_dim)
            and actor.source_encoder.velocity_dim == 3 and truth.shape == (len(obs), 3), 'Unexpected HIM input layout')
    require(all(x.device.type == 'cpu' and torch.isfinite(x).all() for x in (obs, features, truth)),
            'Finite CPU inputs are required')
    torch.testing.assert_close(actor.obs_normalizer(obs), features[:, :width], rtol=2e-5, atol=2e-5)
    velocity = features[:, width:width+2]
    corrected = features.clone()
    corrected[:, width:width+2] = truth[:, :2]
    command = obs.clone()
    command[:, 6:8] -= truth[:, :2] - velocity
    command_compensated = features.clone()
    command_compensated[:, 6:8] = actor.obs_normalizer(command)[:, 6:8]

    def act(x):
        result = actor.mlp(x)
        return result if actor.distribution is None else actor.distribution.deterministic_output(result)

    base = act(features)
    via_velocity, via_command = act(corrected) - base, act(command_compensated) - base
    require(all(torch.isfinite(x).all() for x in (base, via_velocity, via_command)), 'Nonfinite action response')
    return base, via_velocity, via_command


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text())


def observation_contract(path):
    import yaml

    def mapping(node):
        require(isinstance(node, yaml.MappingNode), 'Expected saved YAML mapping')
        return {k.value: v for k, v in node.value}

    cfg = mapping(yaml.compose(path.read_text(), Loader=yaml.SafeLoader))
    obs = mapping(cfg['observations'])
    actor = mapping(mapping(obs['actor'])['terms'])
    require(tuple(actor) == ('base_ang_vel', 'projected_gravity', 'command', 'phase',
                             'joint_pos', 'joint_vel', 'actions'), 'Actor input order differs')
    velocity = mapping(mapping(obs['velocity'])['terms'])
    for node, function in ((actor['command'], 'generated_commands'), (velocity['base_lin_vel'], 'base_lin_vel')):
        term = mapping(node)
        require(term['func'].tag == 'tag:yaml.org,2002:python/name:mjlab.envs.mdp.observations.' + function
                and all(term[key].value == 'null' for key in ('clip', 'noise', 'scale'))
                and term['delay_max_lag'].value == term['history_length'].value == '0',
                'Recorded command/velocity has incompatible processing')
    require(mapping(mapping(actor['command'])['params'])['command_name'].value == 'twist', 'Wrong command term')
    action = mapping(mapping(cfg['actions'])['joint_pos'])
    scale = float(action['scale'].value)
    require(np.isfinite(scale) and scale > 0., 'Expected uniform positive position-action scale')
    return scale


def stats(x):
    return {key: float(v) for key, v in zip(('median', 'p95', 'p99', 'maximum'),
                                           np.quantile(x, (.5, .95, .99, 1.)), strict=True)}


def group_summary(mask, error, dv, dc, production_diff, scale):
    p, c = dv[mask].astype(np.float64), dc[mask].astype(np.float64)
    if not len(p):
        return {'states': 0}
    product = np.linalg.norm(p, axis=-1) * np.linalg.norm(c, axis=-1)
    defined = product > 0.
    projection = (p*c).sum(-1)
    rms = lambda x: np.sqrt(np.mean(np.square(x, dtype=np.float64), axis=-1))*scale
    error_norm = error[mask]
    valid_error = error_norm > 0.
    vp, cp = rms(p), rms(c)
    return {'states': len(p), 'planar_estimate_error_norm_m_s': stats(error_norm),
            'truth_only_target_delta_rms_rad': stats(vp),
            'opposite_command_target_delta_rms_rad': stats(cp),
            'truth_response_rad_per_m_s_of_correction': stats(vp[valid_error]/error_norm[valid_error]) if valid_error.any() else None,
            'truth_to_command_response_norm_ratio': stats(vp[defined]/cp[defined]) if defined.any() else None,
            'original_tf32_vs_cpu_target_delta_rms_rad': stats(rms(production_diff[mask])),
            'response_cosine': stats(projection[defined]/product[defined]) if defined.any() else None,
            'states_with_defined_cosine': int(defined.sum()),
            'negative_response_dot_product': int((projection[defined] < 0.).sum())}


def audit(campaign):
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Must hide CUDA for this audit')
    from tensordict import TensorDict
    from scripts.run_lp_acrl_cycle import validate_runtime_provenance
    from src.benchmarks.blind_loco.policy import load_policy, state_sha

    campaign = Path(campaign).resolve(strict=True)
    probe = campaign/'policy_chain_probe'
    record = read(probe/'result.json')
    command = read(campaign/'policy_chain_probe.command.json')
    state = read(campaign/'state.json')
    manifest = read(campaign/'source_hashes.json')
    require(Path.cwd() == Path(command['cwd']).resolve(strict=True) == Path(state['source_root']).resolve(strict=True)
            and state['exit_codes'].get('policy_chain_probe') == 0
            and record['status'] == 'passed' and record['mode'] == 'probe'
            and record['policy_parameters_and_normalizers_unchanged'] is True,
            'Probe must be a completed frozen supervisor stage')
    relevant = ('scripts/benchmark_blind_locomotion_training.py', 'src/experiment_control/precision_contract.py',
                'src/tasks/velocity/rl/himactor.py', 'src/tasks/velocity/rl/himencoder.py',
                'src/benchmarks/blind_loco/policy.py')
    for name in relevant:
        require(sha(campaign/'source_at_launch'/name) == manifest[name] == sha(Path.cwd()/name), 'Frozen code differs: '+name)
    runtime = validate_runtime_provenance(read(probe/'runtime.json'))
    argv = command['argv']
    checkpoint = Path(argv[argv.index('--checkpoint')+1]).resolve(strict=True)
    require(Path(argv[argv.index('--output-dir')+1]).resolve(strict=True) == probe, 'Wrong probe record')
    actor, history_length, meta = load_policy(checkpoint, 'cpu')
    original = state_sha(actor)
    require(meta['sha256'] == record['checkpoint_sha256'] and meta['clip_actions'] is None,
            'Checkpoint hash or native action contract differs')
    captured = torch.load(probe/'actor_state_for_recompute.pt', map_location='cpu', weights_only=True)
    actual_state = actor.state_dict()
    require(captured.keys() == actual_state.keys() and all(torch.equal(value, actual_state[k]) for k, value in captured.items()),
            'Actor archive is not from this checkpoint')
    scale = observation_contract(probe/'env.yaml')
    path = probe/'real_policy_trace.npz'
    raw_digest = sha(path)
    with np.load(path, allow_pickle=False) as archive:
        data = {k: archive[k] for k in ('history', 'actor_normalized', 'velocity_estimated', 'velocity_true',
                                       'latent', 'policy_input', 'action', 'env_ids', 'done')}
    raw = data['history']
    steps, worlds, length, width = raw.shape
    require((length, width) == (history_length, actor.one_step_obs_dim) and len(data['env_ids']) == worlds
            and len(set(data['env_ids'].tolist())) == worlds and data['done'].shape == (steps, worlds)
            and np.isin(data['done'], [0, 1]).all() and all(np.isfinite(v).all() for v in data.values()),
            'Malformed recorded observations or terminations')
    x = data['policy_input']
    require(np.array_equal(x, np.concatenate([data[k] for k in ('actor_normalized', 'velocity_estimated', 'latent')], -1)),
            'Recorded policy features disagree with their components')
    # Reproduce the strict like-for-like IEEE controls saved by the GPU probe.
    controls = {}
    for step in (0, steps-1):
        with np.load(probe/f'fixed_input_step{step}.npz', allow_pickle=False) as proof:
            require(np.array_equal(proof['history'], raw[step])
                    and np.array_equal(proof['actual_production_action'], data['action'][step]),
                    'Precision proof does not describe the same trace')
            with torch.inference_mode():
                replay = actor(TensorDict({'actor': torch.from_numpy(raw[step])}, batch_size=[worlds]))
            gpu_ieee = torch.from_numpy(proof['gpu_ieee_fp32_action'])
            torch.testing.assert_close(replay, gpu_ieee, rtol=2e-5, atol=2e-5)
            controls[str(step)] = float((replay-gpu_ieee).abs().max())

    vhat, truth = data['velocity_estimated'], data['velocity_true']
    current = raw[:, :, -1, :]
    results = []
    for start in range(0, steps, 16):
        blocks = [torch.from_numpy(a[start:start+16].reshape(-1, a.shape[-1])) for a in (current, x, truth)]
        results.append([v.numpy() for v in feedback_responses(actor, *blocks)])
    base, dv, dc = (np.concatenate(parts).reshape(data['action'].shape) for parts in zip(*results, strict=True))
    cmd = current[:, :, 6:9]
    moving = np.any(cmd != 0., axis=-1)
    dual_high = (abs(cmd[:, :, 0]) > 1.) & (abs(cmd[:, :, 2]) > 1.)
    error = np.linalg.norm(truth[:, :, :2] - vhat[:, :, :2], axis=-1)
    diff = base - data['action']
    groups = {'all': np.ones_like(moving), 'moving': moving, 'standing': ~moving, 'both_abs_vx_and_yaw_over_1': dual_high}
    require(not torch.cuda.is_initialized() and state_sha(actor) == original and sha(path) == raw_digest,
            'Audit changed policy/trace or used CUDA')
    return {'schema': 'him-velocity-input-intervention-v1', 'checked_at_utc': datetime.now(timezone.utc).isoformat(),
            'campaign': str(campaign), 'checkpoint': str(checkpoint), 'checkpoint_sha256': meta['sha256'],
            'probe_trace_sha256': raw_digest, 'runtime_fingerprints': runtime, 'frames': steps, 'worlds': worlds,
            'recorded_episode_ends': int(data['done'].sum()), 'position_action_scale_rad': scale,
            'cpu_gpu_ieee_bookend_action_max_abs': controls,
            'groups': {k: group_summary(mask, error, dv, dc, diff, scale) | {'worlds': int(mask.any(0).sum())}
                       for k, mask in groups.items()},
            'scope': 'Counterfactual deterministic MLP action on recorded inputs only; no torque, dynamics, learning or new policy performance claim. All original states retained.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('campaign', type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.campaign), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
