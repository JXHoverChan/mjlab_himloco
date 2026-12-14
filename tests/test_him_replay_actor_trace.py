from types import SimpleNamespace

import numpy as np
import pytest
from tensordict import TensorDict
import torch

from src.experiment_control.him_replay_actor_trace import ReplayActorTrace, verify_actor_trace
from src.tasks.velocity.rl.himactor import HIMActor
from src.tasks.velocity.rl.himencoder import HIMEncoder


def fixture():
    history = torch.zeros(2, 5, 47)
    obs = TensorDict({'actor': history}, batch_size=[2])
    encoder = HIMEncoder(47, 5, hidden_dims=[8], latent_dim=3, predict_velocity=True)
    actor = HIMActor(obs, {}, 'actor', 12, encoder, hidden_dims=[8]).eval()
    command = SimpleNamespace(command=torch.zeros(2, 3), active=torch.ones(2, dtype=torch.bool))
    data = SimpleNamespace(root_link_lin_vel_b=torch.zeros(2, 3))
    env = SimpleNamespace(device='cpu', scene={'robot': SimpleNamespace(data=data)},
                          command_manager=SimpleNamespace(get_term=lambda _: command))
    return history, obs, actor, env, command, data


@torch.inference_mode()
def test_actual_actor_capture_is_passive_and_bound_to_the_control_clock():
    history, obs, actor, env, command, data = fixture()
    trace = ReplayActorTrace(env, actor, (1, 0), steps=2)
    control = {k: [] for k in ('active', 'applied_command', 'applied_action')}
    inputs, outputs = [], []
    with trace.capture():
        for step in range(2):
            # The ended world is inactive on the next step, not a new trial.
            command.active[0] = step == 0
            command.command[1, 0] = step * 2.
            history[:, -1, 6:9] = command.command
            history[:, -1, 12] = step + 1
            data.root_link_lin_vel_b[1, 0] = step + .25
            inputs.append(history.clone())
            action = actor(obs)
            outputs.append(action.clone())
            control['active'].append(command.active.flip(0).numpy().copy())
            control['applied_command'].append(command.command.flip(0).numpy().copy())
            applied = torch.where(command.active[:, None], action, 0.)
            control['applied_action'].append(applied.flip(0).numpy().copy())
    assert not actor._forward_pre_hooks and not actor._forward_hooks and not actor.mlp._forward_pre_hooks
    control = {k: np.stack(v) for k, v in control.items()}
    rows = trace.arrays()
    np.testing.assert_array_equal(rows['active'], [[True, True], [True, False]])
    np.testing.assert_allclose(rows['velocity_true'][:, 0, 0], [.25, 1.25])
    for t, h in enumerate(inputs):
        obs = TensorDict({'actor': h}, batch_size=[2])
        torch.testing.assert_close(actor(obs), outputs[t], rtol=0., atol=0.)
        np.testing.assert_array_equal(rows['policy_input'][t], actor.get_latent(obs).flip(0).numpy())
    report = trace.verify(rows, control, clip_actions=None)
    assert report['active_states'] == 3
    assert report['velocity_truth_clock'] == 'pre_control_same_as_actor_input'


@pytest.mark.parametrize('fault', ['late_command', 'changed_action', 'invalid_velocity', 'wrong_clock'])
@torch.inference_mode()
def test_bad_capture_cannot_be_used_as_replay_evidence(fault):
    _, obs, actor, env, _, _ = fixture()
    trace = ReplayActorTrace(env, actor, (1,), steps=1)
    with trace.capture():
        action = actor(obs)
    rows = trace.arrays()
    control = {'active': np.array([[True]]), 'applied_command': np.zeros((1, 1, 3)),
               'applied_action': action[1:].numpy()[None, ...].copy()}
    if fault == 'late_command':
        control['applied_command'][0, 0, 0] = 2.
    elif fault == 'changed_action':
        control['applied_action'][0, 0, 0] += 1.
    elif fault == 'invalid_velocity':
        rows['velocity_true'][0, 0, 0] = np.nan
    else:
        rows['active'][0, 0] = False
    with pytest.raises(ValueError):
        verify_actor_trace(rows, control, history_length=5, obs_dim=47, policy_input_dim=53, clip_actions=None)


def test_capture_hooks_detach_on_actor_exception():
    _, obs, actor, env, _, _ = fixture()
    trace = ReplayActorTrace(env, actor, (1,), steps=1)
    with pytest.raises(KeyError):
        with trace.capture():
            actor(TensorDict({}, batch_size=obs.batch_size))
    assert not actor._forward_pre_hooks and not actor._forward_hooks and not actor.mlp._forward_pre_hooks
