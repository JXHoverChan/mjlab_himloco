from types import SimpleNamespace

import pytest
import torch

from scripts.audit_him_velocity_feedback import feedback_responses


def example(mode):
    obs = torch.zeros(2, 9, dtype=torch.float64)
    obs[:, 6:8] = torch.tensor([[1., 2.], [-1., 4.]])
    normalize = lambda x: x * 2. + .5
    vhat = torch.tensor([[.5, 1., -.5], [-2., 3., 2.]])
    true = torch.tensor([[1., .5, 100.], [-2., 3., -100.]])
    latent = torch.ones(2, 1, dtype=obs.dtype)
    features = torch.cat((normalize(obs), vhat, latent), -1)

    def policy(x):
        cmd = (x[:, 6:8] - .5) / 2.
        baseline = 3. * x[:, 11:12] + x[:, 12:13]
        return cmd - (x[:, 9:11] if mode == 'tracking' else 0.) + baseline

    actor = SimpleNamespace(one_step_obs_dim=9, policy_input_dim=13, distribution=None,
                            source_encoder=SimpleNamespace(velocity_dim=3), obs_normalizer=normalize, mlp=policy)
    return actor, obs, features, true


def test_tracking_error_only_actor_gives_identical_interventions():
    actor, obs, features, true = example('tracking')
    before = features.clone()
    _, dv, dc = feedback_responses(actor, obs, features, true)
    expected = torch.tensor([[-.5, .5], [0., 0.]], dtype=features.dtype)
    torch.testing.assert_close(dv, expected, rtol=0., atol=0.)
    torch.testing.assert_close(dc, expected, rtol=0., atol=0.)
    torch.testing.assert_close(features, before, rtol=0., atol=0.)


def test_command_only_actor_ignores_planar_truth_replacement():
    actor, obs, features, true = example('command')
    _, dv, dc = feedback_responses(actor, obs, features, true)
    assert torch.count_nonzero(dv) == 0
    torch.testing.assert_close(dc, torch.tensor([[-.5, .5], [0., 0.]], dtype=features.dtype))


def test_reject_nonfinite_inputs_and_wrong_saved_normalization():
    actor, obs, features, true = example('tracking')
    true[0, 0] = float('nan')
    with pytest.raises(ValueError, match='Finite CPU'):
        feedback_responses(actor, obs, features, true)
    true[0, 0] = 1.
    features[0, 6] += 10.
    with pytest.raises(AssertionError, match='not close'):
        feedback_responses(actor, obs, features, true)
