"""Read-only audit of the native force solve for direct position actuators.

`actuator_length`, `actuator_velocity` and `actuator_force` must come from
*the same solve*, before a later forward/reset overwrites the derived data.
Post-integration qpos/qvel do not describe that solve. Targets outside joint
travel and force clipping are different events; neither is a tracking score.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PositionDrive:
    joint_names: tuple[str, ...]
    dof_ids: np.ndarray
    travel: np.ndarray
    gain: np.ndarray
    bias: np.ndarray
    ctrl_limited: np.ndarray
    ctrl_range: np.ndarray
    force_range: np.ndarray

    @classmethod
    def from_model(cls, model):
        import mujoco

        opt = model.opt
        if opt.integrator not in (mujoco.mjtIntegrator.mjINT_EULER, mujoco.mjtIntegrator.mjINT_IMPLICIT,
                                  mujoco.mjtIntegrator.mjINT_IMPLICITFAST):
            raise ValueError('Unsupported integrator: require one native force solve per captured step')
        if opt.disableflags & mujoco.mjtDisableBit.mjDSBL_ACTUATION or opt.disableactuator:
            raise ValueError('Actuation is disabled')
        if (not model.nu or np.any(model.actuator_trntype != mujoco.mjtTrn.mjTRN_JOINT)
                or np.any(model.actuator_dyntype != mujoco.mjtDyn.mjDYN_NONE)
                or np.any(model.actuator_gaintype != mujoco.mjtGain.mjGAIN_FIXED)
                or np.any(model.actuator_biastype != mujoco.mjtBias.mjBIAS_AFFINE)
                or np.any(model.actuator_plugin >= 0) or np.any(model.actuator_actadr >= 0)
                or np.any(model.actuator_delay != 0) or not model.actuator_forcelimited.all()
                or not np.all(model.actuator_gear[:, 0] == 1.) or np.any(model.actuator_gear[:, 1:] != 0.)):
            raise ValueError('Require direct, undelayed, unit-gear, effort-limited position actuators')
        joints = model.actuator_trnid[:, 0]
        if (len(np.unique(joints)) != model.nu or np.any(model.jnt_type[joints] != mujoco.mjtJoint.mjJNT_HINGE)
                or not model.jnt_limited[joints].all() or model.jnt_actfrclimited[joints].any()
                or model.jnt_actgravcomp[joints].any()):
            raise ValueError('Require one actuator per limited hinge, with no extra joint torque limiting/gravcomp')
        gain = model.actuator_gainprm[:, 0]
        bias = model.actuator_biasprm[:, :3]
        if not ((gain > 0.).all() and (bias[:, 1] == -gain).all() and (bias[:, 2] <= 0.).all()):
            raise ValueError('Actuator is not a positive-stiffness position drive')
        ctrl_limited = model.actuator_ctrllimited.copy()
        if opt.disableflags & mujoco.mjtDisableBit.mjDSBL_CLAMPCTRL:
            ctrl_limited[:] = False
        travel, ctrl, force = model.jnt_range[joints], model.actuator_ctrlrange, model.actuator_forcerange
        for bounds in (travel, ctrl[ctrl_limited], force):
            if not np.isfinite(bounds).all() or not (bounds[:, 1] > bounds[:, 0]).all():
                raise ValueError('Invalid actuator or joint bounds')
        if not np.isfinite(gain).all() or not np.isfinite(bias).all():
            raise ValueError('Nonfinite position-drive coefficients')
        names = tuple(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, int(j)) for j in joints)
        return cls(names, model.jnt_dofadr[joints].copy(), travel.copy(), gain.copy(), bias.copy(),
                   ctrl_limited, ctrl.copy(), force.copy())


@dataclass(frozen=True)
class ActuationAudit:
    target_outside_travel: np.ndarray
    native_at_force_bound: np.ndarray
    confirmed_force_clip: np.ndarray
    force_boundary_unresolved: np.ndarray
    unlimited_force: np.ndarray


def audit_actuation(drive, ctrl, actuator_length, actuator_velocity, native_force, native_joint_torque):
    """Use native force as ground truth; classify clipping only when resolved.

    Input arrays have identical shape (..., actuators) and the simulator's
    storage precision (float32 Warp, float64 MuJoCo). Coefficients are first
    rounded to that precision, then the affine drive is evaluated in float64.
    An error envelope for a fixed number of operations accounts for rounding
    (including FMA), not for unmodelled changes in the native force.
    """
    inputs = tuple(map(np.asarray, (ctrl, actuator_length, actuator_velocity, native_force, native_joint_torque)))
    first = inputs[0]
    dtype = first.dtype
    if (dtype not in (np.dtype('float32'), np.dtype('float64')) or not first.size or not first.ndim
            or first.shape[-1] != len(drive.joint_names)
            or any(x.shape != first.shape or x.dtype != dtype for x in inputs)):
        raise ValueError('Expected aligned native floating point arrays with actuator axis last')
    if any(not np.isfinite(x).all() for x in inputs):
        raise ValueError('nonfinite native actuator trace')
    ctrl, length, velocity, force, joint_torque = (x.astype(np.float64, copy=False) for x in inputs)
    travel, gain, bias, cb, fb = (v.astype(dtype).astype(np.float64, copy=False) for v in
                                 (drive.travel, drive.gain, drive.bias, drive.ctrl_range, drive.force_range))
    target_outside = (ctrl < travel[:, 0]) | (ctrl > travel[:, 1])
    effective = np.where(drive.ctrl_limited, np.clip(ctrl, cb[:, 0], cb[:, 1]), ctrl)
    prop, pos, vel = gain * effective, bias[:, 1] * length, bias[:, 2] * velocity
    raw = prop + (bias[:, 0] + pos + vel)
    predicted = np.clip(raw, fb[:, 0], fb[:, 1])
    # Bound the roundoff of the 3 products and 3 additions (or fewer if fused).
    # Use eps rather than eps/2, and include the observed result in the bound.
    precision = np.finfo(dtype)
    bound = 8 * precision.eps * (np.abs(prop) + np.abs(bias[:, 0]) + np.abs(pos) + np.abs(vel) + np.abs(force)) + 8 * precision.tiny
    if (not np.isfinite(raw).all() or not np.isfinite(bound).all()
            or (np.abs(predicted - force) > bound).any()
            or (force < fb[:, 0]).any() or (force > fb[:, 1]).any()):
        raise ValueError('Affine drive does not reproduce native actuator force; check model and sample alignment')
    if (joint_torque != force).any():
        raise ValueError('Native joint actuation torque differs from the unit-gear actuator force')
    lower, upper = force == fb[:, 0], force == fb[:, 1]
    clipped = ((raw < fb[:, 0] - bound) & lower) | ((raw > fb[:, 1] + bound) & upper)
    at_bound = lower | upper
    return ActuationAudit(target_outside, at_bound, clipped, at_bound & ~clipped, raw)


def summarize_trace(drive, samples, active, *, decimation, settle_steps):
    """Per-trial counts with separate request, native bound, and resolved clipping.

    The captured mask is the benchmark's *pre-step* logical-trial mask. Every
    substep of the terminal control step remains included; later resets never
    count. A zero denominator is explicit (e.g. failure during settling).
    """
    samples, active = np.asarray(samples), np.asarray(active)
    if (samples.ndim != 4 or samples.shape[-1] != 5 or active.dtype != np.bool_
            or active.shape != samples.shape[:2] or not all(active.shape)
            or type(decimation) is not int or decimation <= 0 or len(active) % decimation
            or type(settle_steps) is not int or settle_steps < 0):
        raise ValueError('Invalid physics-substep trace or control-step boundaries')
    control_mask = active.reshape(-1, decimation, active.shape[1])
    if not np.all(control_mask == control_mask[:, :1]) or np.any(active[1:] & ~active[:-1]):
        raise ValueError('Logical trial mask changed mid-control-step or a finished trial re-entered')
    stats = audit_actuation(drive, *(samples[..., i] for i in range(5)))
    mask = active.copy()
    mask[:settle_steps * decimation] = False
    outside = stats.target_outside_travel
    clip = stats.confirmed_force_clip
    masks = {'target_outside_travel': outside, 'native_at_force_bound': stats.native_at_force_bound,
             'confirmed_force_clip': clip, 'force_boundary_unresolved': stats.force_boundary_unresolved,
             'outside_and_clipped': outside & clip, 'inside_and_clipped': ~outside & clip}
    return dict(joint_names=list(drive.joint_names), measured_substeps=mask.sum(axis=0).tolist(),
                counts={name: (flag & mask[..., None]).sum(axis=0).tolist() for name, flag in masks.items()})


class ActuationSubstepTrace:
    """Bounded passive recorder for MjLab's per-substep metrics hook.

    Captures five native arrays in actuator order (ctrl, solved length and
    velocity, actuator force, joint actuator torque). No pre-step qpos guess,
    extra forward call, control substitution, or guard replacement.
    """
    FIELDS = ('ctrl', 'actuator_length', 'actuator_velocity', 'actuator_force', 'qfrc_actuator')

    def __init__(self, env, *, max_substeps, world_ids=None):
        import torch
        import warp as wp

        if type(max_substeps) is not int or max_substeps < 1:
            raise ValueError('Require a positive declared substep cap')
        model = env.sim.mj_model
        self.env = env
        self.drive = PositionDrive.from_model(model)
        # The frozen diagnostic is not a randomized actuator model. Check
        # device copies, including the actual force limit used by the solver.
        for name in ('actuator_gainprm', 'actuator_biasprm', 'actuator_ctrlrange',
                     'actuator_forcerange', 'actuator_gear', 'jnt_range',
                     'actuator_ctrllimited', 'actuator_forcelimited'):
            actual = getattr(env.sim.wp_model, name).numpy()
            expected = np.asarray(getattr(model, name)).astype(actual.dtype)
            if (actual.shape != expected.shape and actual.shape[1:] != expected.shape
                    or not np.all(actual == expected)):
                raise ValueError(f'Runtime actuator model differs from compiled reference: {name}')
        self._arrays = tuple(wp.to_torch(getattr(env.sim.wp_data, field)) for field in self.FIELDS)
        ctrl, length, velocity, force, torque = self._arrays
        n, a = env.num_envs, model.nu
        if any(x.shape != (n, a) for x in (ctrl, length, velocity, force)) or torque.shape != (n, model.nv):
            raise ValueError('Native solve arrays do not match world/actuator shape')
        if any(x.device != ctrl.device or x.dtype != ctrl.dtype for x in self._arrays):
            raise ValueError('Native solve arrays differ in dtype/device')
        self._ids = torch.as_tensor(self.drive.dof_ids, device=ctrl.device, dtype=torch.long)
        self.world_ids = tuple(range(n)) if world_ids is None else tuple(world_ids)
        if (not self.world_ids or len(set(self.world_ids)) != len(self.world_ids)
                or any(type(i) is not int or not 0 <= i < n for i in self.world_ids)):
            raise ValueError('Invalid distinct actuation trace world IDs')
        self._worlds = (None if world_ids is None else
                        torch.tensor(self.world_ids, device=ctrl.device, dtype=torch.long))
        self._bounds = torch.as_tensor(self.drive.force_range, device=ctrl.device, dtype=ctrl.dtype)
        self._stream = wp.stream_to_torch(wp.get_stream(env.sim.wp_device)) if ctrl.is_cuda else None
        self._command = env.command_manager.get_term('twist')
        worlds = len(self.world_ids)
        self.samples = np.empty((max_substeps, worlds, a, len(self.FIELDS)), dtype=ctrl[:0].cpu().numpy().dtype)
        self.active = np.empty((max_substeps, worlds), dtype=bool)
        self.size = 0

    def record(self):
        from contextlib import nullcontext
        import torch

        if self.size == len(self.samples):
            raise RuntimeError('Physics capture exceeded declared substep cap')
        ctrl, length, velocity, force, torque = self._arrays
        if self._stream is not None:
            self._stream.wait_stream(torch.cuda.current_stream(ctrl.device))
        context = nullcontext() if self._stream is None else torch.cuda.stream(self._stream)
        with context, torch.no_grad():
            mask = self._command.active
            if mask.dtype != torch.bool or mask.shape != (ctrl.shape[0],):
                raise ValueError('Expected an active logical-trial mask for every world')
            fraction_at_bound = ((force == self._bounds[:, 0]) | (force == self._bounds[:, 1])).float().mean(-1)
            arrays = (ctrl, length, velocity, force, torque.index_select(-1, self._ids))
            if self._worlds is not None:
                arrays = tuple(x.index_select(0, self._worlds) for x in arrays)
                mask = mask.index_select(0, self._worlds)
            self.samples[self.size] = torch.stack(arrays, dim=-1).cpu().numpy()
            self.active[self.size] = mask.cpu().numpy()
            # Return the read-only metric on the caller's stream after the copy
            # above has synchronized the native-solve reads.
        self.size += 1
        return fraction_at_bound

    def arrays(self):
        return self.samples[:self.size], self.active[:self.size]


def record_actuation_substep(env):
    """Attach as MetricsTermCfg(func=..., per_substep=True) in diagnostics only."""
    return env.him_actuation_trace.record()
