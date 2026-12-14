"""Passive capture of the actual pre-control inputs of a frozen HIM actor."""
from contextlib import contextmanager

import numpy as np


class ReplayActorTrace:
    def __init__(self, env, actor, world_ids, *, steps):
        import torch

        self.env, self.actor, self.world_ids, self.steps = env, actor, tuple(world_ids), steps
        self._ids = torch.tensor(self.world_ids, dtype=torch.long, device=env.device)
        self._command = env.command_manager.get_term('twist')
        self._frames, self._pending = [], None
        self._capturing = False

    def _select(self, value):
        return value.index_select(0, self._ids).detach().cpu().numpy()

    def _start_forward(self, _module, args):
        if self._pending is not None or len(self._frames) >= self.steps or len(args) != 1:
            raise RuntimeError('Policy trace does not have exactly one actor call per control step')
        self._pending = {
            'history': self._select(args[0][self.actor.source_obs_group]),
            'velocity_true': self._select(self.env.scene['robot'].data.root_link_lin_vel_b),
            'command': self._select(self._command.command),
            'active': self._select(self._command.active),
        }

    def _capture_features(self, _module, args):
        if self._pending is None or len(args) != 1 or 'policy_input' in self._pending:
            raise RuntimeError('Policy trace must capture one control-network input inside the actor call')
        self._pending['policy_input'] = self._select(args[0])

    def _finish_forward(self, _module, _args, output):
        if self._pending is None or 'policy_input' not in self._pending:
            raise RuntimeError('Missing actual policy-network input')
        self._pending['raw_action'] = self._select(output)
        self._frames.append(self._pending)
        self._pending = None

    @contextmanager
    def capture(self):
        if self._capturing or self._frames or self._pending is not None:
            raise RuntimeError('Replay actor trace is single-use')
        self._capturing = True
        handles = []
        try:
            handles.append(self.actor.register_forward_pre_hook(self._start_forward))
            handles.append(self.actor.mlp.register_forward_pre_hook(self._capture_features))
            handles.append(self.actor.register_forward_hook(self._finish_forward))
            yield
        finally:
            for handle in reversed(handles):
                handle.remove()
            self._capturing = False

    def arrays(self):
        return {name: np.stack([r[name] for r in self._frames]) for name in self._frames[0]} if self._frames else {}

    def verify(self, recorded, control_steps, *, clip_actions):
        if self._pending is not None or not recorded:
            raise ValueError('Incomplete actor trace')
        return verify_actor_trace(recorded, control_steps, history_length=self.actor.history_length,
                                  obs_dim=self.actor.one_step_obs_dim, policy_input_dim=self.actor.policy_input_dim,
                                  clip_actions=clip_actions)


def verify_actor_trace(recorded, control_steps, *, history_length, obs_dim, policy_input_dim, clip_actions):
    """Bind actual actor input/output to the original replay clock and action."""
    mask = control_steps['active']
    if mask.dtype != np.bool_ or mask.ndim != 2 or not mask.size or not mask[0].all() or (mask[1:] & ~mask[:-1]).any():
        raise ValueError('Invalid replay control clock')
    if recorded['active'].dtype != np.bool_ or not np.array_equal(recorded['active'], mask):
        raise ValueError('Actor and physics clocks disagree')
    shapes = {'history': (history_length, obs_dim), 'policy_input': (policy_input_dim,),
              'velocity_true': (3,), 'command': (3,), 'raw_action': (12,)}
    for name, suffix in shapes.items():
        x = recorded[name]
        if x.shape != (*mask.shape, *suffix) or not np.issubdtype(x.dtype, np.floating):
            raise ValueError('Wrong recorded actor trace shape or dtype: ' + name)
        if not np.isfinite(x[mask]).all():
            raise ValueError('Nonfinite active actor evidence: ' + name)
    if (not np.array_equal(recorded['history'][..., -1, 6:9][mask], recorded['command'][mask])
            or not np.array_equal(recorded['command'][mask], control_steps['applied_command'][mask])):
        raise ValueError('Actor did not receive the executed command on the same step')
    raw = recorded['raw_action'][mask]
    expected = raw if clip_actions is None else np.clip(raw, -clip_actions, clip_actions)
    if not np.array_equal(expected, control_steps['applied_action'][mask]):
        raise ValueError('Actor output differs from the executed action on the same step')
    return {'schema': 'him-replay-actor-input-v1', 'control_steps': len(mask), 'traced_worlds': mask.shape[1],
            'active_states': int(mask.sum()), 'history_length': history_length,
            'obs_dim': obs_dim, 'policy_input_dim': policy_input_dim,
            'velocity_truth_clock': 'pre_control_same_as_actor_input', 'recorded_actions_verified': True}
