"""Signed diagnostics use exactly the finite, original logical trial samples."""
from copy import deepcopy

import numpy as np
import pytest

from src.experiment_control.him_tracking_bias import analyze_tracking_trace


def sample():
    # Setup + three scored steps; slot 1 fails at scored step 2. A later reset
    # can leave arbitrary values in that slot and must never enter the analysis.
    active = np.ones((4, 2), dtype=bool)
    active[-1, 1] = False
    command = np.zeros((4, 2, 3), dtype=np.float32)
    command[1:, :, :] = [2., 0., -2.]
    command[-1, 1] = 99.
    linear, angular = np.zeros_like(command), np.zeros_like(command)
    linear[1:, 0, :2] = [1., 1.]
    linear[1:3, 1, :2] = [1., 1.]
    angular[1:, 0, 2] = [-1., -2., 0.]
    angular[1:3, 1, 2] = -3.
    linear[-1, 1] = np.nan
    trace = {'active': active, 'finite': np.isfinite(linear).all(-1), 'applied_command': command,
             'body_linear_velocity': linear, 'body_angular_velocity': angular}
    common = dict(cmd_vx=2., cmd_vy=0., cmd_yaw=-2., linear_error=2**.5, angular_error=1.)
    rows = [dict(common, test=1, samples=3, survival=1, failure='', end_time_s=.06),
            dict(common, test=5, samples=2, survival=0, failure='tilt', end_time_s=.04)]
    return trace, rows


def evaluate(trace, rows):
    return analyze_tracking_trace(trace, rows, (1, 5), settle_steps=1, planned_steps=3, step_dt=.02,
                                  windows={'late': (2, 3)})


def test_identical_absolute_yaw_scores_distinguish_underturn_and_overturn():
    trace, rows = sample()
    a, b = evaluate(trace, rows)
    aa, bb = (x['full'] for x in (a, b))
    assert aa['angular_mae_rad_s'] == bb['angular_mae_rad_s'] == 1.
    assert aa['yaw_along_command_bias_rad_s'] == -1.  # Negative command, too little turn.
    assert bb['yaw_along_command_bias_rad_s'] == 1.  # Negative command, too much turn.
    assert aa['yaw_mse_rad2_s2'] == pytest.approx(aa['yaw_bias2_rad2_s2'] + aa['yaw_variance_rad2_s2'])
    assert aa['yaw_variance_rad2_s2'] == pytest.approx(2/3)
    assert aa['planar_along_command_bias_m_s'] == -1.
    assert aa['planar_left_of_command_bias_m_s'] == 1.
    assert aa['planar_mse_m2_s2'] == aa['planar_bias2_m2_s2'] == 2.
    assert a['windows']['late']['samples'] == 1
    assert b['failure'] == 'tilt' and b['windows']['late'] is None


def test_requires_unchanged_sample_clock_and_reconstructed_frozen_error():
    trace, rows = sample()
    bad = deepcopy(rows)
    bad[1]['angular_error'] += .01
    with pytest.raises(ValueError, match='frozen angular'):
        evaluate(trace, bad)
    bad = deepcopy(rows)
    bad[1]['samples'] += 1
    with pytest.raises(ValueError, match='sample count'):
        evaluate(trace, bad)
    bad = deepcopy(trace)
    bad['applied_command'][1, 0, 2] = -3.
    with pytest.raises(ValueError, match='executed command'):
        evaluate(bad, rows)


def test_nonfinite_failure_with_no_measured_frames_is_preserved_not_scored_as_zero():
    trace, rows = sample()
    trace['active'][2:, 1] = False
    trace['finite'][1:, 1] = False
    rows[1].update(samples=0, survival=0, failure='numerical', end_time_s=.02,
                   linear_error=None, angular_error=None)
    r = evaluate(trace, rows)[1]
    assert r['failure'] == 'numerical' and r['full'] is None
    assert r['windows']['late'] is None


def test_zero_translation_and_zero_yaw_do_not_invent_a_command_direction():
    trace, rows = sample()
    trace['applied_command'].fill(0.)
    trace['body_linear_velocity'].fill(0.)
    trace['body_angular_velocity'].fill(0.)
    for r in rows:
        r.update(cmd_vx=0., cmd_vy=0., cmd_yaw=0., linear_error=0., angular_error=0.)
    r = evaluate(trace, rows)[0]['full']
    assert r['planar_along_command_bias_m_s'] is None
    assert r['planar_left_of_command_bias_m_s'] is None
    assert r['yaw_along_command_bias_rad_s'] is None
    assert r['planar_mse_m2_s2'] == r['yaw_mse_rad2_s2'] == 0.
