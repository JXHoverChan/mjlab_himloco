"""Exact frozen-batch failure reproduction and passive control-step evidence."""
from dataclasses import dataclass
import math

import numpy as np


IDENTITY = ('condition', 'repeat', 'test', 'level', 'terrain', 'initial_sha', 'command_sha',
            'cmd_vx', 'cmd_vy', 'cmd_yaw')
OUTCOME = ('survival', 'failure', 'samples', 'end_time_s')
CONDITIONS = ('slopes_combined_r2', 'rough_slopes_combined_r2', 'slopes_linear_r2')


@dataclass(frozen=True)
class ReplayPlan:
    condition: str
    terrain_kind: str
    seed: int
    tests: int
    worlds: int
    traced_ids: tuple[int, ...]

    @property
    def velocity_type(self):
        return self.condition.rsplit('_', 2)[1]

    @property
    def range_scale(self):
        return int(self.condition.rsplit('_r', 1)[1])


def _require_identity(reference, observed):
    if len(observed) != len(reference) or any(
        tuple(a[k] for k in IDENTITY) != tuple(b[k] for k in IDENTITY)
        for a, b in zip(reference, observed, strict=True)
    ):
        raise ValueError('Replay trial identity differs (including initial state, command and terrain)')


def _matched_batch(before, after, old_rows, new_rows, condition):
    for key in ('protocol_sha256', 'execution_sha256', 'protocol', 'batch_size', 'compiled_physics'):
        if before[key] != after[key]:
            raise ValueError(f'Frozen replay {key} differs between references')
    terrain, velocity_type, _ = condition.rsplit('_', 2)
    protocol = before['protocol']
    worlds, tests = before['batch_size'], protocol['tests_per_condition']
    if worlds != tests or protocol['trials_per_test'] != 1 or worlds < 1:
        raise ValueError('Require one complete original evaluation batch, without changing world count')
    if not before['compiled_physics'][terrain]:
        raise ValueError('Missing compiled-physics identity for the replay condition')
    for rows in (old_rows, new_rows):
        if [(r['condition'], r['repeat'], r['test']) for r in rows] != [
                (condition, 0, i) for i in range(worlds)]:
            raise ValueError('Missing, duplicate or reordered original batch trials')
    _require_identity(old_rows, new_rows)
    return terrain, velocity_type, protocol['seed'], tests, worlds


def plan_matched_pair(before, after, old_rows, new_rows, condition, trace_ids):
    """Keep the complete condition; trace a declared subset independent of score calculation."""
    if condition not in {c['name'] for c in before['protocol']['conditions']}:
        raise ValueError('Condition is not in the frozen screening catalogue')
    terrain, _, seed, tests, worlds = _matched_batch(before, after, old_rows, new_rows, condition)
    traced = tuple(trace_ids)
    if (not traced or len(set(traced)) != len(traced)
            or any(type(i) is not int or not 0 <= i < worlds for i in traced)):
        raise ValueError('Need distinct explicitly declared trace IDs in the original batch')
    return ReplayPlan(condition, terrain, seed, tests, worlds, tuple(sorted(traced)))


def plan_failure_pair(before, after, old_rows, new_rows, condition='slopes_combined_r2'):
    """Require the original complete screening batch; select traces, not scores."""
    if condition not in CONDITIONS:
        raise ValueError('Expected a supported frozen slope tracking condition')
    terrain, velocity_type, seed, tests, worlds = _matched_batch(before, after, old_rows, new_rows, condition)
    # Select the union of recorded exits, using the same slots for both
    # weights. Pure-translation exits have no yaw predicate; even the
    # low-speed exit is informative. The older combined probe remains focused
    # on simultaneous high translation and high yaw.
    selected = tuple(i for i, (a, b) in enumerate(zip(old_rows, new_rows, strict=True))
                     if (velocity_type == 'linear' or (abs(a['cmd_vx']) > 1. and abs(a['cmd_yaw']) > 1.))
                     and any('patch_exit' in r['failure'].split(',') for r in (a, b)))
    if not selected:
        raise ValueError('No targeted patch-exit trials in either reference')
    return ReplayPlan(condition, terrain, seed, tests, worlds, selected)


def verify_replay_batch(plan, reference, observed):
    """Keep negative reproductions explicit; a hash match is not a failure match."""
    if len(reference) != plan.worlds or len(observed) != plan.worlds:
        raise ValueError('Replay did not preserve the original batch population')
    _require_identity(reference, observed)
    matches = [a['survival'] == b['survival'] and a['failure'] == b['failure']
               for a, b in zip(reference, observed, strict=True)]
    return {'matched_trial_identities': len(matches), 'same_outcomes': sum(matches),
            'traced': [{'test': i, 'same_failure': matches[i],
                        'same_measured_end': all(reference[i][k] == observed[i][k] for k in OUTCOME[2:]),
                        'reference': {k: reference[i][k] for k in OUTCOME},
                        'observed': {k: observed[i][k] for k in OUTCOME}} for i in plan.traced_ids]}


class ReplayTrace:
    """Read the executed input before resampling and the exact scored state after forward.

    This is not a policy observation, a dynamics update or a scorer. The native
    actuator solve has its own per-substep record; do not pair its force with
    post-integration kinematics to reconstruct PD control.
    """
    def __init__(self, env, world_ids, *, steps, nonfoot_sensor=None):
        import torch

        if env.cfg.auto_reset or type(steps) is not int or steps < 1:
            raise ValueError('Require a bounded replay without environment auto-reset')
        self.env = env
        self.world_ids = tuple(world_ids)
        if (not self.world_ids or any(type(i) is not int or not 0 <= i < env.num_envs for i in self.world_ids)
                or len(set(self.world_ids)) != len(self.world_ids)):
            raise ValueError('Invalid distinct trace world IDs')
        self._ids = torch.tensor(self.world_ids, dtype=torch.long, device=env.device)
        self.command = env.command_manager.get_term('twist')
        self.nonfoot_sensor = None if nonfoot_sensor is None else env.scene[nonfoot_sensor]
        self.steps = steps
        self.initial = None
        self._frames = []
        self._input = None

    def _select(self, tensor):
        return tensor.index_select(0, self._ids).detach().cpu().numpy()

    def _state(self):
        env = self.env
        robot = env.scene['robot'].data
        fields = {
            'world_origin': env.scene.env_origins,
            'world_position': robot.root_link_pos_w,
            'world_quaternion_wxyz': robot.root_link_quat_w,
            'world_linear_velocity': robot.root_link_lin_vel_w,
            'body_linear_velocity': robot.root_link_lin_vel_b,
            'body_angular_velocity': robot.root_link_ang_vel_b,
            'projected_gravity': robot.projected_gravity_b,
            'qpos': env.sim.data.qpos,
            'qvel': env.sim.data.qvel,
            'thigh_force': env.scene['thigh'].data.force,
            'foot_force': env.scene['feet'].data.force,
        }
        if self.nonfoot_sensor is not None:
            fields.update(nonfoot_force=self.nonfoot_sensor.data.force,
                          nonfoot_found=self.nonfoot_sensor.data.found)
        return {name: self._select(tensor) for name, tensor in fields.items()}

    def record_reset(self):
        # Subsequent evaluator resets dispose of finished worlds. They are not
        # a new logical trial and cannot overwrite either endpoint.
        if self.initial is None:
            self.initial = self._state()

    def record_input(self):
        if self.initial is None or self._input is not None or len(self._frames) >= self.steps:
            raise RuntimeError('Replay input capture is not on a fresh control step')
        self._input = {'applied_command': self._select(self.command.command),
                       'active': self._select(self.command.active)}

    def record_post_step(self):
        if self._input is None:
            raise RuntimeError('Replay state captured without its executed input')
        env = self.env
        state = self._state()
        selected_obs = self._select(env.obs_buf['actor'])
        finite = (np.isfinite(state['qpos']).all(-1) & np.isfinite(state['qvel']).all(-1)
                  & np.isfinite(selected_obs).reshape(len(self.world_ids), -1).all(-1)
                  & np.isfinite(state['body_linear_velocity'][:, :2]).all(-1)
                  & np.isfinite(state['body_angular_velocity'][:, 2]))
        self._frames.append({**state, **self._input, 'finite': finite,
                             'applied_action': self._select(env.action_manager.action)})
        self._input = None

    def arrays(self):
        return {name: np.stack([row[name] for row in self._frames])
                for name in self._frames[0]} if self._frames else {}

    def verify(self, observed, *, settle_steps, dt, patch_size):
        """Cross-check first failure and sample counts against the frozen runner."""
        trace = self.arrays()
        if not trace or self._input is not None:
            raise ValueError('Empty or unfinished trajectory capture')
        active = trace['active']
        if not active[0].all() or (active[1:] & ~active[:-1]).any():
            raise ValueError('Replay trace re-entered a finished logical trial')
        offset = trace['world_position'][:, :, :2] - trace['world_origin'][:, :, :2]
        thigh = np.linalg.norm(trace['thigh_force'], axis=-1).reshape(len(active), len(self.world_ids), -1)
        flags = {'tilt': trace['projected_gravity'][:, :, 2] > -math.cos(math.radians(70.)),
                 'thigh_contact': thigh.max(-1) > 1.,
                 'patch_exit': (np.abs(offset) > patch_size/2-.5).any(-1),
                 'numerical': ~trace['finite']}
        results = []
        for j, i in enumerate(self.world_ids):
            n = int(active[:, j].sum())
            row = observed[i]
            events = np.flatnonzero(np.logical_or.reduce([x[:n, j] for x in flags.values()]))
            first = int(events[0]) if len(events) else None
            reason = ','.join(k for k, flag in flags.items() if first is not None and flag[first, j])
            if (reason != row['failure'] or int(first is None) != row['survival']
                    or (first is None and n != self.steps) or (first is not None and first != n - 1)):
                raise ValueError(f'Trace disagrees with the evaluator first failure: test {i}')
            measured = int(trace['finite'][settle_steps:n, j].sum())
            if measured != row['samples'] or not math.isclose(
                    max(0, n - settle_steps) * dt, row['end_time_s'], abs_tol=2e-6):
                raise ValueError(f'Trace disagrees with evaluator sample accounting: test {i}')
            command = trace['applied_command'][:n, j]
            expected = np.zeros_like(command)
            expected[settle_steps:] = [row['cmd_vx'], row['cmd_vy'], row['cmd_yaw']]
            if not np.array_equal(command, expected):
                raise ValueError(f'Trace input differs from the executed frozen command: test {i}')
            speed = np.linalg.norm(trace['world_linear_velocity'][:n, j, :2], axis=-1)
            results.append({'test': i, 'first_event_step': first, 'active_control_steps': n,
                            'maximum_offset_m': float(np.abs(offset[:n, j]).max()),
                            'maximum_world_planar_speed_m_s': float(speed.max())})
        return results
