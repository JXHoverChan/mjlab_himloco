"""Read-only signed tracking decomposition for the frozen HIM replay trace.

All times are control-step indices, not physical substeps. The diagnostic
shares the frozen tracking evaluator's sample clock and never scores a failed
or empty window as zero. No simulator, model, or GPU import is needed.
"""
import math

import numpy as np


def _moments(velocity, command):
    if not len(velocity):
        return None
    error = velocity - command
    bias = error.mean(axis=0)
    centered = error - bias
    planar_squared = np.square(error[:, :2]).sum(axis=1)
    planar_speed = float(np.linalg.norm(command[:2]))
    along = command[:2] / planar_speed if planar_speed else None
    left = np.array([-along[1], along[0]]) if along is not None else None
    return {
        'samples': len(velocity),
        'planar_mae_m_s': float(np.sqrt(planar_squared).mean()),
        'angular_mae_rad_s': float(np.abs(error[:, 2]).mean()),
        'mean_body_velocity_xy_m_s': velocity.mean(axis=0)[:2].tolist(),
        'mean_body_yaw_rate_rad_s': float(velocity[:, 2].mean()),
        'planar_mean_bias_xy_m_s': bias[:2].tolist(),
        'planar_along_command_bias_m_s': float(bias[:2] @ along) if along is not None else None,
        'planar_left_of_command_bias_m_s': float(bias[:2] @ left) if left is not None else None,
        'yaw_mean_bias_rad_s': float(bias[2]),
        'yaw_along_command_bias_rad_s': float(bias[2] * np.sign(command[2])) if command[2] else None,
        'planar_mse_m2_s2': float(planar_squared.mean()),
        'planar_bias2_m2_s2': float(bias[:2] @ bias[:2]),
        'planar_variance_m2_s2': float(np.square(centered[:, :2]).sum(axis=1).mean()),
        'yaw_mse_rad2_s2': float(np.square(error[:, 2]).mean()),
        'yaw_bias2_rad2_s2': float(bias[2]**2),
        'yaw_variance_rad2_s2': float(np.square(centered[:, 2]).mean()),
    }


def analyze_tracking_trace(trace, rows, world_ids, *, settle_steps, planned_steps, step_dt,
                           windows=None):
    """Return per-trial moments, keeping setup, failures, and reset masks exact.

    ``windows`` optionally maps labels to half-open *scored* control step
    ranges. Full statistics must reproduce both published replay errors before
    any window diagnostics are returned. Never mix these MSE components with
    the frozen norm-based acceptance scores.
    """
    if (type(settle_steps) is not int or settle_steps < 0 or type(planned_steps) is not int
            or planned_steps < 1 or not math.isfinite(step_dt) or step_dt <= 0):
        raise ValueError('Invalid frozen control clock')
    windows = {} if windows is None else windows
    if any(type(start) is not int or type(stop) is not int or not 0 <= start < stop <= planned_steps
           for start, stop in windows.values()):
        raise ValueError('Tracking diagnostic window falls outside the planned trial')
    world_ids = tuple(world_ids)
    by_test = {r['test']: r for r in rows}
    if (not world_ids or len(world_ids) != len(set(world_ids)) or len(by_test) != len(rows)
            or not set(world_ids) <= by_test.keys()):
        raise ValueError('Expected unique replay world IDs bound to observed trial rows')
    active, finite = (np.asarray(trace[k]) for k in ('active', 'finite'))
    if (active.ndim != 2 or active.shape[1] != len(world_ids) or active.shape != finite.shape
            or active.dtype != np.bool_ or finite.dtype != np.bool_
            or not 0 < len(active) <= settle_steps + planned_steps
            or not active[0].all() or (active[1:] & ~active[:-1]).any()):
        raise ValueError('Invalid active/finite trace or logical trial re-entry')
    command, linear, angular = (np.asarray(trace[k]) for k in
                               ('applied_command', 'body_linear_velocity', 'body_angular_velocity'))
    if any(x.shape != (*active.shape, 3) or not np.issubdtype(x.dtype, np.floating)
           for x in (command, linear, angular)):
        raise ValueError('Invalid body velocity or command trace shape')
    velocity = np.concatenate((linear[..., :2], angular[..., 2:3]), axis=-1).astype(np.float64)
    observed = []
    for slot, test in enumerate(world_ids):
        r = by_test[test]
        end = int(active[:, slot].sum())
        step_count = max(0, end - settle_steps)
        usable = finite[settle_steps:end, slot]
        if int(usable.sum()) != r['samples']:
            raise ValueError(f'Trace disagrees with frozen sample count: test {test}')
        if (not math.isclose(step_count*step_dt, r['end_time_s'], rel_tol=0, abs_tol=2e-6)
                or r['survival'] not in (0, 1) or bool(r['survival']) == bool(r['failure'])
                or (r['survival'] and (step_count != planned_steps or not usable.all()))
                or not finite[:end-1, slot].all()):
            raise ValueError(f'Trace disagrees with frozen logical trial end: test {test}')
        target = np.array([r[k] for k in ('cmd_vx', 'cmd_vy', 'cmd_yaw')], dtype=command.dtype)
        if (not np.isfinite(target).all() or (command[:min(end, settle_steps), slot] != 0.).any()
                or (command[settle_steps:end, slot] != target).any()):
            raise ValueError(f'Trace disagrees with executed command: test {test}')
        target = target.astype(np.float64)
        scored = velocity[settle_steps:end, slot]
        if not np.isfinite(scored[usable]).all():
            raise ValueError(f'Nonfinite velocity marked as usable: test {test}')
        full = _moments(scored[usable], target)
        for name, column in (('linear', 'planar_mae_m_s'), ('angular', 'angular_mae_rad_s')):
            expected = r[f'{name}_error']
            if (full is None and expected is not None) or (full is not None and
                    (expected is None or not math.isclose(full[column], expected, rel_tol=3e-7, abs_tol=1e-7))):
                raise ValueError(f'Trace does not reproduce frozen {name} error: test {test}')
        observed.append({
            'test': test,
            'survival': r['survival'],
            'failure': r['failure'],
            'end_time_s': r['end_time_s'],
            'command': target.tolist(),
            'full': full,
            'windows': {name: _moments(scored[a:b][usable[a:b]], target) for name, (a, b) in windows.items()},
        })
    return observed
