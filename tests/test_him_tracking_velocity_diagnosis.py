import numpy as np
import pytest

from src.experiment_control.him_tracking_diagnosis import (
    CONDITIONS, SEEDS, interpretation, paired_outcomes, pre_action_summary, with_oracle_xy,
)


def test_preserves_observation_z_latent_and_source_input():
    import torch
    features = torch.arange(18, device='cpu').reshape(2, 9).float()
    original = features.clone()
    truth = -torch.ones((2, 3), device='cpu')
    changed = with_oracle_xy(features, truth, observation_dim=4, velocity_dim=3)
    assert torch.equal(original, features)
    assert torch.equal(changed[:, 4:6], truth[:, :2])
    assert torch.equal(changed[:, :4], original[:, :4])
    assert torch.equal(changed[:, 6:], original[:, 6:])
    with pytest.raises(ValueError):
        with_oracle_xy(features, truth[:, :2], observation_dim=4, velocity_dim=3)


def test_decomposition_keeps_cross_term_and_excludes_post_terminal_rows():
    v = np.array([[[80, 0, 0]], [[1, 0, 0]], [[np.nan, 0, 0]]])
    e, c = 2*v, 3*v
    result = pre_action_summary(e, v, c, np.array([[True], [True], [False]]), settle_steps=1)
    assert result['samples'] == 1
    assert result['estimation_rmse_xy_mps'] == result['estimated_minus_command_rmse_xy_mps'] == 1
    assert result['tracking_rmse_xy_mps'] == result['cross_term_m2ps2'] == 2
    assert result['estimated_minus_true_along_command_mps'] == 1
    assert result['true_minus_command_along_command_mps'] == -2
    with pytest.raises(ValueError, match='Nonfinite'):
        pre_action_summary(e, v, c, np.ones((3,1), dtype=bool), settle_steps=1)


def test_paired_trials_retain_failed_observations_and_reject_changed_starts():
    def row(test, survived):
        return dict(condition='slopes_combined_r2', repeat=0, test=test, level=1, terrain='s',
                    initial_sha='i', command_sha='c', cmd_vx=1, cmd_vy=0, cmd_yaw=1,
                    linear_error=.25 if survived else .75, angular_error=.2, survival=survived,
                    failure='' if survived else 'thigh_contact')
    native = [row(0, 1), row(1, 0)]
    oracle = [row(0, 1), row(1, 1)]
    x = paired_outcomes(native, oracle, native, expected_count=2)
    assert x['native']['linear_error'] == .5 and x['native']['failures'] == {'thigh_contact':1}
    assert x['relative_linear_improvement'] == x['survival_delta'] == .5
    oracle[1]['initial_sha'] = 'different'
    with pytest.raises(ValueError, match='identities'):
        paired_outcomes(native, oracle, native, expected_count=2)


def test_screen_cannot_ignore_a_seed_survival_or_numerical_failure():
    arm = dict(linear_error=.2, angular_error=.1, survived=500, failures={})
    cells = [dict(seed=s, condition=c, native=dict(arm), reference=dict(arm), oracle=dict(arm), trials=512,
                  native_reference_failed_trial_id_changes=0, relative_linear_improvement=.11, survival_delta=0)
             for s in SEEDS for c in CONDITIONS]
    assert interpretation(cells)['candidate_estimator_redesign_supported']
    cells[-len(CONDITIONS)]['survival_delta'] = -.01
    assert not interpretation(cells)['candidate_estimator_redesign_supported']
    cells[-len(CONDITIONS)]['survival_delta'] = 0.
    cells[-1]['oracle']['failures'] = {'tilt,numerical':1}
    assert not interpretation(cells)['candidate_estimator_redesign_supported']
    with pytest.raises(ValueError, match='complete'):
        interpretation(cells[:-1])


def test_replay_calibration_keeps_same_drift_limits():
    from scripts.calibrate_him_tracking_replay import repeatability
    ref = {'linear_error':.1,'angular_error':.05}
    x = {'native':dict(ref),'reference':ref,'trials':512,'native_reference_failed_trial_id_changes':5}
    assert repeatability([x])
    assert not repeatability([{**x,'native_reference_failed_trial_id_changes':6}])
    assert not repeatability([{**x,'native':{**ref,'linear_error':.1011}}])
