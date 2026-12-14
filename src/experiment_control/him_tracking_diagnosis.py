"""Measurements for a paired velocity-estimate intervention, not a policy adapter."""
from __future__ import annotations

from collections import Counter

import numpy as np


CONDITIONS = (
    'slopes_combined_r2', 'rough_slopes_combined_r2', 'slopes_linear_r2',
    'slopes_combined_r1', 'stairs_linear_r1',
)
SEEDS = (20261010, 20261110)
TESTS = 512
IDENTITY = ('condition', 'repeat', 'test', 'level', 'terrain', 'initial_sha',
            'command_sha', 'cmd_vx', 'cmd_vy', 'cmd_yaw')
OUTCOMES = ('linear_error', 'angular_error', 'samples', 'survival', 'failure', 'end_time_s')


def with_oracle_xy(features, truth, *, observation_dim, velocity_dim):
    """Leave current observations, estimated z and the learned latent untouched."""
    if (features.ndim != 2 or truth.shape != (len(features), 3)
            or velocity_dim != 3 or not 0 < observation_dim < features.shape[1]-velocity_dim):
        raise ValueError('Wrong HIM input or three-component velocity contract')
    changed = features.clone()
    changed[:, observation_dim:observation_dim+2] = truth[:, :2]
    return changed


def pre_action_summary(estimate, actual, command, active, *, settle_steps):
    """Report physical errors in the same frame at the same pre-action instant.

    Score official tracking separately through the frozen post-step evaluator.
    Here the sum of squared vector errors includes their signed cross term.
    """
    if (active.ndim != 2 or active.dtype != np.bool_ or
            any(x.shape != (*active.shape, 3) for x in (estimate, actual, command)) or
            not 0 <= settle_steps < len(active) or not active[settle_steps:].any()):
        raise ValueError('Malformed trace, or no active samples in the measurement window')
    valid = active[settle_steps:]
    e, v, c = (x[settle_steps:][valid].astype(np.float64)[:, :2] for x in (estimate, actual, command))
    if not all(np.isfinite(x).all() for x in (e, v, c)):
        raise ValueError('Nonfinite active sample in pre-action trace')
    estimation, residual, tracking = v-e, e-c, v-c
    speed = np.linalg.norm(c, axis=-1)
    moving = speed > 0
    unit = c[moving] / speed[moving, None]
    norm2 = lambda x: float(np.square(x).sum(axis=-1).mean())
    projection = lambda x: float((x[moving] * unit).sum(axis=-1).mean()) if moving.any() else None
    return {'samples': len(v), 'nonzero_commands': int(moving.sum()),
            'estimation_rmse_xy_mps': norm2(estimation)**.5,
            'tracking_rmse_xy_mps': norm2(tracking)**.5,
            'estimated_minus_command_rmse_xy_mps': norm2(residual)**.5,
            'cross_term_m2ps2': float(2*(estimation*residual).sum(axis=-1).mean()),
            'estimated_minus_true_along_command_mps': projection(-estimation),
            'true_minus_command_along_command_mps': projection(tracking)}


def paired_outcomes(native, oracle, reference, *, expected_count=TESTS):
    """Maintain every trial, including falls and numerical failures."""
    def ordered(rows):
        return sorted(rows, key=lambda row: (row['condition'], row['repeat'], row['test']))
    native, oracle, reference = map(ordered, (native, oracle, reference))
    keys = [tuple(r[k] for k in IDENTITY) for r in native]
    if (len(set(keys)) != expected_count or len(native) != expected_count or
            any([tuple(r[k] for k in IDENTITY) for r in other] != keys for other in (oracle, reference))):
        raise ValueError('Different initial-state, terrain, command or trial identities')

    def summarize(rows):
        errors = np.asarray([[r['linear_error'], r['angular_error']] for r in rows], dtype=np.float64)
        if not np.isfinite(errors).all() or any(r['survival'] not in (0, 1) for r in rows):
            raise ValueError('Every planned trial must have finite recorded metrics and a survival outcome')
        failures = Counter(r['failure'] for r in rows if not r['survival'])
        return {'linear_error': float(errors[:, 0].mean()), 'angular_error': float(errors[:, 1].mean()),
                'survived': sum(r['survival'] for r in rows), 'failures': dict(failures)}
    a, b, ref = map(summarize, (native, oracle, reference))
    return {'trials': expected_count, 'native': a, 'oracle': b, 'reference': ref,
            'relative_linear_improvement': 1-b['linear_error']/a['linear_error'],
            'survival_delta': (b['survived']-a['survived'])/expected_count,
            'native_reference_max_linear_trial_diff': max(abs(x['linear_error']-y['linear_error'])
                                                         for x,y in zip(native, reference)),
            'native_reference_failed_trial_id_changes': sum(x['survival'] != y['survival']
                                                             for x,y in zip(native, reference))}


def interpretation(cells):
    """Screen for an engineering lead, not proof of algorithm superiority."""
    mapping = {(row['seed'], row['condition']): row for row in cells}
    if len(cells) != len(mapping) or set(mapping) != {(s, c) for s in SEEDS for c in CONDITIONS}:
        raise ValueError('Expected the prespecified complete paired screen')
    # This is an interpretation gate, not a change to the official metrics.
    reference_matched = all(
        all(abs(x['native'][k] - x['reference'][k]) <= .01*x['reference'][k]
            for k in ('linear_error','angular_error'))
        and x['native_reference_failed_trial_id_changes'] <= .01*x['trials'] for x in cells)
    key = [mapping[s,c] for s in SEEDS for c in CONDITIONS[:2]]
    slope_improvement = all(x['relative_linear_improvement'] >= .10 and x['survival_delta'] >= 0 for x in key)
    numerical_events = any('numerical' in reason.split(',')
                           for x in cells for arm in ('native', 'oracle') for reason in x[arm]['failures'])
    return {'native_reference_matched': reference_matched, 'numerical_events': numerical_events,
            'target_slope_gate_passed': slope_improvement,
            'candidate_estimator_redesign_supported': reference_matched and not numerical_events and slope_improvement}
