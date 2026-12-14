"""Passive, native-solve foot/terrain contact sampling for tracking diagnosis.

Read immediately after a single-force-solve physics step, before forward() or
reset refreshes derived arrays. qpos/qvel already describe the integrated state;
contact, efc.force, cvel and subtree_com still describe that step's solve.
This is not an observation, reward, contact classifier or performance scorer.
"""
from dataclasses import dataclass

import numpy as np
import warp as wp
from mujoco_warp._src.support import contact_force_fn
from mujoco_warp._src.types import ConeType, vec5


@wp.func
def _point_velocity(world: int, body: int, point: wp.vec3, root_id: wp.array[int],
                    center: wp.array2d[wp.vec3], twist: wp.array2d[wp.spatial_vector]):
    spatial = twist[world, body]
    # MuJoCo's cvel linear part is expressed at the kinematic tree's center
    # of mass, not at the link origin or the foot geom center.
    rho = point - center[world, root_id[body]]
    return wp.spatial_bottom(spatial) + wp.cross(wp.spatial_top(spatial), rho)


@wp.kernel
def _sample_contacts(
    cone: int,
    worlds: int,
    ngeom: int,
    njmax: int,
    nacon: wp.array[int],
    nefc: wp.array[int],
    selected: wp.array[int],
    roles: wp.array[int],
    geom_body: wp.array[int],
    body_root: wp.array[int],
    center: wp.array2d[wp.vec3],
    twist: wp.array2d[wp.spatial_vector],
    contact_world: wp.array[int],
    geom: wp.array[wp.vec2i],
    pos: wp.array[wp.vec3],
    frame: wp.array[wp.mat33],
    friction: wp.array[vec5],
    dim: wp.array[int],
    address: wp.array2d[int],
    efc_force: wp.array2d[float],
    tags: wp.array2d[int],
    result: wp.array2d[wp.vec3],
    wrench_local: wp.array[wp.spatial_vector],
    mu: wp.array[vec5],
):
    i = wp.tid()
    tags[i, 0] = -1  # unused/other contact; -2 below means invalid, not a dropped row
    w = contact_world[i]
    if w < 0 or w >= worlds:
        tags[i, 0] = -2
        return
    if selected[w] == 0:
        return
    pair = geom[i]
    g0 = pair[0]
    g1 = pair[1]
    if g0 < 0 or g1 < 0 or g0 >= ngeom or g1 >= ngeom:
        tags[i, 0] = -2
        return
    foot = int(-1)
    ground = int(-1)
    sign = float(1.0)
    # Roles: positive = foot group, negative = terrain, zero = other geometry.
    if roles[g0] < 0 and roles[g1] > 0:
        ground = g0
        foot = g1
    elif roles[g1] < 0 and roles[g0] > 0:
        ground = g1
        foot = g0
        sign = -1.0
    else:
        return

    adr = address[i, 0]
    if adr < 0:
        return  # geometric contact not included in the force solve
    cd = dim[i]
    if cd != 1 and cd != 3 and cd != 4 and cd != 6:
        tags[i, 0] = -2
        return
    if cone == ConeType.PYRAMIDAL:
        nconstraint = int(1)
        if cd > 1:
            nconstraint = 2 * (cd - 1)
        if adr + nconstraint > nefc[w] or adr + nconstraint > njmax:
            tags[i, 0] = -2
            return
    else:
        for j in range(cd):
            at = address[i, j]
            if at < 0 or at >= nefc[w] or at >= njmax:
                tags[i, 0] = -2
                return
    # Use the native decoder for both solver cones, including spinning and
    # rolling components. No friction approximation or chosen "best force".
    native = contact_force_fn(cone, frame, friction, dim, address, efc_force, njmax, nacon, w, i, False)
    p = pos[i]
    axes = frame[i]
    v = (_point_velocity(w, geom_body[foot], p, body_root, center, twist)
         - _point_velocity(w, geom_body[ground], p, body_root, center, twist))
    n = sign * axes[0]
    # Native orthonormal tangent axes; project in the frame the solver used.
    tangent = wp.dot(v, axes[1]) * axes[1] + wp.dot(v, axes[2]) * axes[2]
    tags[i, 0] = w
    tags[i, 1] = roles[foot] - 1
    tags[i, 2] = foot
    tags[i, 3] = ground
    tags[i, 4] = cd
    result[i, 0] = p
    result[i, 1] = n
    result[i, 2] = sign * (wp.spatial_top(native) @ axes)
    result[i, 3] = v
    result[i, 4] = tangent
    wrench_local[i] = native  # original native contact order/frame, not a foot wrench in world axes
    mu[i] = friction[i]


@dataclass(frozen=True)
class FootTerrainContacts:
    """One sparse native snapshot; slot identity is local to this solve only."""

    native_slot: np.ndarray
    tags: np.ndarray  # world, foot group, foot geom, terrain geom, contact dim
    vectors: np.ndarray  # position, terrain->foot normal, force on foot, relative and tangent velocity
    native_wrench: np.ndarray  # original contact frame; normal first, N and N*m
    friction: np.ndarray  # solver's five coefficients


class NativeFootTerrainReader:
    """Batch read using the installed Warp backend; never executes a solve.

    A caller ties each read to a simulation substep and the active trial mask,
    on the simulator stream after step() and before any other forward or reset.
    Geometry IDs are explicit from the compiled scene. All solved points are
    retained separately. Presence of a contact is not a declaration of load.
    """

    def __init__(self, mj_model, wp_model, wp_data, *, foot_groups, terrain_geoms):
        import mujoco

        if mj_model.nflex or mj_model.opt.integrator not in (
                mujoco.mjtIntegrator.mjINT_EULER, mujoco.mjtIntegrator.mjINT_IMPLICIT,
                mujoco.mjtIntegrator.mjINT_IMPLICITFAST):
            raise ValueError('Rigid geoms and a single force solve per substep are required')
        if wp_model.opt.cone not in (ConeType.PYRAMIDAL, ConeType.ELLIPTIC) or int(wp_model.opt.cone) != mj_model.opt.cone:
            raise ValueError('Contact solver cone differs from compiled model')
        if (not np.array_equal(wp_model.geom_bodyid.numpy(), mj_model.geom_bodyid)
                or not np.array_equal(wp_model.body_rootid.numpy(), mj_model.body_rootid)):
            raise ValueError('Rigid-body indices differ from the compiled model')
        roles = np.zeros(mj_model.ngeom, dtype=np.int32)
        groups = tuple(tuple(ids) for ids in foot_groups)
        terrain = tuple(terrain_geoms)
        if not terrain or not groups or any(not group for group in groups):
            raise ValueError('Explicit nonempty ground and foot geometry groups are required')
        for role, ids in [(-1, terrain)] + [(i+1, ids) for i, ids in enumerate(groups)]:
            for gid in ids:
                if not isinstance(gid, (int, np.integer)) or not 0 <= gid < len(roles) or roles[gid] != 0:
                    raise ValueError('Geometry maps are not distinct compiled geom IDs')
                roles[gid] = role
        self._model = wp_model
        self._data = wp_data
        self._device = wp_data.cvel.device
        self._roles = wp.array(roles, dtype=int, device=self._device)
        self._selected = wp.empty(wp_data.nworld, dtype=int, device=self._device)
        n = wp_data.naconmax
        self._tags = wp.empty((n, 5), dtype=int, device=self._device)
        self._vectors = wp.empty((n, 5), dtype=wp.vec3, device=self._device)
        self._wrench = wp.empty(n, dtype=wp.spatial_vector, device=self._device)
        self._mu = wp.empty(n, dtype=vec5, device=self._device)

    def read_after_step(self, active):
        """Read contact forces and relative surface velocity of the last solve.

        `active` is the pre-step logical-trial mask. A step that ends a trial
        still counts; a reset or a later unrelated trial must not be sampled.
        The return is an owned CPU snapshot, not a live view of device arrays.
        """
        m, d = self._model, self._data
        active = np.asarray(active)
        if active.shape != (d.nworld,) or active.dtype != np.bool_:
            raise ValueError('Expected one explicit active-trial boolean per world')
        counts = d.nefc.numpy()
        overflow = d.overflow.numpy()
        n = int(d.nacon.numpy()[0])
        if n < 0 or n > d.naconmax or (overflow != 0).any() or ((counts < 0) | (counts > d.njmax)).any():
            raise RuntimeError(f'Native contact/constraint overflow: contacts={n}/{d.naconmax}, '
                               f'constraints={counts.tolist()}, flags={overflow.tolist()}')
        if n == 0 or not active.any():
            return FootTerrainContacts(np.empty(0, dtype=np.int32), np.empty((0, 5), dtype=np.int32),
                                       np.empty((0, 5, 3), dtype=np.float32), np.empty((0, 6), dtype=np.float32),
                                       np.empty((0, 5), dtype=np.float32))
        c = d.contact
        self._selected.assign(active.astype(np.int32))
        wp.launch(_sample_contacts, dim=n, device=self._device,
                  inputs=[m.opt.cone, d.nworld, len(self._roles), d.njmax, d.nacon, d.nefc, self._selected, self._roles,
                          m.geom_bodyid, m.body_rootid, d.subtree_com, d.cvel, c.worldid, c.geom, c.pos, c.frame,
                          c.friction, c.dim, c.efc_address, d.efc.force],
                  outputs=[self._tags, self._vectors, self._wrench, self._mu])
        tags = self._tags[:n].numpy()
        if (tags[:, 0] == -2).any():
            raise RuntimeError(f'Invalid solved contact identity/address at slots {np.flatnonzero(tags[:, 0] == -2).tolist()}')
        usable = tags[:, 0] >= 0
        vectors, wrench, mu = (array[:n].numpy()[usable] for array in (self._vectors, self._wrench, self._mu))
        if any(not np.isfinite(x).all() for x in (vectors, wrench, mu)):
            raise FloatingPointError('Nonfinite original native foot contact record')
        return FootTerrainContacts(np.flatnonzero(usable).astype(np.int32), tags[usable], vectors, wrench, mu)


@dataclass(frozen=True)
class AlignedContactControlFrame:
    """A control action, its ordered force solves, and the endpoint read by the scorer."""

    control_step: int  # one-based simulator control clock, not a resettable episode counter
    first_native_step: int
    active: np.ndarray
    command: np.ndarray  # [world, (vx, vy, wz)] used by this action, before command manager advances
    endpoint: np.ndarray  # [world, (vx, vy, wz)] from post-integration, refreshed scoring state
    contact_solves: tuple[FootTerrainContacts, ...]

    def signed_errors(self):
        """Body XY vector and yaw error; along/across only for nonzero XY commands.

        Returns active world IDs, raw [vx,vy,wz] errors, IDs with a defined
        command direction, and their [parallel, leftward] signed errors.
        Nonfinite samples stay in the raw frame and cannot be reduced.
        """
        worlds = np.flatnonzero(self.active)
        command = self.command[worlds].astype(np.float64)
        error = self.endpoint[worlds].astype(np.float64) - command
        if not np.isfinite(error).all():
            raise FloatingPointError('Nonfinite active tracking endpoint; keep the original frame')
        speeds = np.linalg.norm(command[:, :2], axis=1)
        moving = speeds > 0.
        parallel = command[moving, :2] / speeds[moving, None]
        left = np.stack((-parallel[:, 1], parallel[:, 0]), axis=-1)
        projection = np.column_stack(((error[moving, :2]*parallel).sum(axis=1),
                                      (error[moving, :2]*left).sum(axis=1)))
        return worlds, error, worlds[moving], projection


class ControlContactFrames:
    """Join one control frame at a time using the environment's two global clocks.

    The begin input is captured before any next-command update. The native hook
    runs after each physics solve; the endpoint hook runs after the final forward
    refresh and before the caller scores or resets a trial. No extra integration,
    interpolation, command replacement or post-terminal frame is inserted.
    """

    def __init__(self, decimation):
        if type(decimation) is not int or decimation < 1:
            raise ValueError('Expected positive physics substeps per control action')
        self.decimation = decimation
        self._pending = None

    def begin(self, *, completed_controls, completed_native_steps, command, active):
        if self._pending is not None:
            raise RuntimeError('Previous contact capture did not reach its scoring endpoint')
        if completed_controls < 0 or completed_native_steps != completed_controls*self.decimation:
            raise ValueError('Control and native clocks are not at an action boundary')
        active, command = np.asarray(active), np.asarray(command)
        if (active.ndim != 1 or active.dtype != np.bool_ or command.shape != (len(active), 3)
                or not np.isfinite(command[active]).all()):
            raise ValueError('Invalid applied command or logical trial mask')
        self._pending = (completed_controls+1, completed_native_steps+1, active.copy(), command.copy(), [])

    def add_solve(self, native_step, contacts):
        if self._pending is None:
            raise RuntimeError('Native contact capture has no control action')
        _, first, active, _, solves = self._pending
        if native_step != first + len(solves) or len(solves) == self.decimation:
            raise ValueError('Missing, duplicated or late contact solve')
        ids = contacts.tags[:, 0]
        if ((ids < 0) | (ids >= len(active))).any() or not active[ids].all():
            raise ValueError('Contact snapshot contains a world outside the logical trial mask')
        solves.append(contacts)

    def finish(self, *, completed_controls, completed_native_steps, endpoint):
        if self._pending is None:
            raise RuntimeError('No native contact capture for this tracking endpoint')
        control, first, active, command, solves = self._pending
        if (completed_controls != control or completed_native_steps != first + self.decimation-1
                or len(solves) != self.decimation):
            raise ValueError('Tracking endpoint does not close exactly one captured control action')
        endpoint = np.asarray(endpoint)
        if endpoint.shape != command.shape:
            raise ValueError('Endpoint does not match the frozen command/world layout')
        self._pending = None
        return AlignedContactControlFrame(control, first, active, command, endpoint.copy(), tuple(solves))
