"""Opt-in MjLab hooks for the passive HIM terrain contact diagnostic.

The frozen evaluator stays unchanged. Configure the native-substep metric and
post-control recorder on a *diagnostic copy* of its environment configuration.
Neither hook is registered as an actor observation or a reward.
"""
import numpy as np
import torch
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.recorder_manager import RecorderTerm, RecorderTermCfg

from .him_contact_audit import ControlContactFrames, NativeFootTerrainReader


class HimContactCapture:
    def __init__(self, env, *, sink, foot_groups, terrain_geoms):
        if env.cfg.auto_reset or not callable(sink):
            raise ValueError('Contact capture requires explicit trial resets and an archive sink')
        self._env = env
        self._sink = sink
        self._command = env.command_manager.get_term('twist')
        self._robot = env.scene['robot']
        self._frames = ControlContactFrames(env.cfg.decimation)
        self._reader = NativeFootTerrainReader(env.sim.mj_model, env.sim.wp_model, env.sim.wp_data,
                                               foot_groups=foot_groups, terrain_geoms=terrain_geoms)
        self._mask = None

    def after_native_step(self):
        env = self._env
        ordinal = env._sim_step_counter
        if self._mask is None:
            command = self._command.command.detach().cpu().numpy()
            self._mask = self._command.active.detach().cpu().numpy().copy()
            # This hook is *after* the first solve, but before MjLab advances
            # commands or resets. Save exactly the old command used by it.
            self._frames.begin(completed_controls=env.common_step_counter,
                               completed_native_steps=ordinal-1, command=command, active=self._mask)
        solved = self._reader.read_after_step(self._mask)
        self._frames.add_solve(ordinal, solved)
        return torch.as_tensor(np.bincount(solved.tags[:,0], minlength=env.num_envs),
                               dtype=torch.float32, device=env.device)

    def after_control_step(self):
        env, body = self._env, self._robot.data
        twist = torch.cat((body.root_link_lin_vel_b[:, :2], body.root_link_ang_vel_b[:, 2:3]), dim=-1)
        frame = self._frames.finish(completed_controls=env.common_step_counter,
                                    completed_native_steps=env._sim_step_counter,
                                    endpoint=twist.detach().cpu().numpy())
        # Preserve numeric failures as raw endpoint data for the unchanged
        # evaluator and diagnostics. This callback never drops them from score.
        self._sink(frame)
        self._mask = None


def _record_native_step(env):
    return env.him_contact_capture.after_native_step()


class _HimPostControlRecorder(RecorderTerm):
    def record_post_step(self):
        self._env.him_contact_capture.after_control_step()


def configure_him_contact_capture(cfg):
    """Install the two read-only hook terms before building a diagnostic env."""
    if cfg.auto_reset or 'him_native_contact_points' in cfg.metrics or 'him_control_endpoint' in cfg.recorders:
        raise ValueError('Unexpected reset or duplicate contact capture configuration')
    cfg.metrics['him_native_contact_points'] = MetricsTermCfg(func=_record_native_step, per_substep=True)
    cfg.recorders['him_control_endpoint'] = RecorderTermCfg(func=_HimPostControlRecorder)
