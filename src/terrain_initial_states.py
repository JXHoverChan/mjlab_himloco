"""Terrain-aware, finite initial-state distribution, authored before simulation.

This is a task definition, not a dynamics correction. The same seeded XY/yaw
support is used for every terrain, difficulty and command. No pose is rejected
for difficulty or policy performance. Vertical placement uses an upper bound of
the ORIGINAL collision surface over the robot's collision AABB; native MuJoCo
collision detection verifies every authored pose. Runtime resets only gather a
pose, without raycasting, forward(), or modifying terrain/velocities after step.
"""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass
import hashlib
from pathlib import Path

import mujoco
import numpy as np


@dataclass
class PoseTables:
    poses: np.ndarray  # [logical level, terrain, pose, root xyz + wxyz], relative XY
    surface_span: np.ndarray
    max_initial_penetration_m: float


def exhaustive_collision_model(model):
    """Independent CPU verifier using native all-pair narrow-phase collisions.

    CPU model parameter authoring does not refit compiled static BVH nodes.
    Exhaustive geometry-pair enumeration is an exact collision algorithm, not
    an alternate force law or a fallback on failed poses. Enable it for EVERY
    offline pose check from the start. Never change the live training model or
    its collision/solver settings. Regression compares with fresh compilation.
    """
    result = copy(model)
    result.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_MIDPHASE)
    return result


def geom_bounds(model, data, ids):
    aabb = model.geom_aabb[ids].reshape(-1, 2, 3)
    rotation = data.geom_xmat[ids].reshape(-1, 3, 3)
    center = data.geom_xpos[ids] + np.einsum('gij,gj->gi', rotation, aabb[:, 0])
    extent = np.einsum('gij,gj->gi', np.abs(rotation), aabb[:, 1])
    return center - extent, center + extent


def _overlapping_terrain_slots(kinds, low, high, lower, upper):
    """Exact ordered AABB candidate predicate, evaluated in one NumPy pass.

    Infinite planes always remain candidates. Strict separation keeps touching
    edges in the candidate set, exactly as the original per-geometry checks.
    This changes neither the bounds nor native collision/ray calculations.
    """
    separated = np.any(high[:, :2] < lower, axis=1) | np.any(low[:, :2] > upper, axis=1)
    return np.flatnonzero((kinds == mujoco.mjtGeom.mjGEOM_PLANE) | ~separated)


def terrain_height_upper_bound(model, data, ids, lower, upper):
    """Conservative surface supremum over an XY rectangle, no sampled rays.

    A heightfield's surface is piecewise linear: all intersecting cells' vertices
    bound its height, including cell interiors and diagonal triangles. Boxes use
    their transformed AABBs. Overestimation can increase initial clearance; it
    never flattens terrain or allows penetration. Non-upright hfields are rejected
    explicitly; the current native terrain authoring uses upright heightfields.
    """
    lower, upper = np.asarray(lower), np.asarray(upper)
    low, high = geom_bounds(model, data, ids)
    heights = []
    for slot in _overlapping_terrain_slots(model.geom_type[ids], low, high, lower, upper):
        gid = ids[slot]
        kind = model.geom_type[gid]
        if kind == mujoco.mjtGeom.mjGEOM_PLANE:
            normal = data.geom_xmat[gid].reshape(3, 3)[:, 2]
            if normal[2] <= 0:
                raise ValueError('Initial-state support requires upward terrain planes')
            corners = np.array([[x, y] for x in (lower[0], upper[0]) for y in (lower[1], upper[1])])
            point = data.geom_xpos[gid]
            heights.append(float(np.max(point[2] - (corners - point[:2]) @ normal[:2] / normal[2])))
            continue
        if kind == mujoco.mjtGeom.mjGEOM_BOX:
            heights.append(float(high[slot, 2]))
        elif kind == mujoco.mjtGeom.mjGEOM_HFIELD:
            rotation = data.geom_xmat[gid].reshape(3, 3)
            if not np.allclose(rotation[2], [0, 0, 1], atol=1e-10):
                raise ValueError('Terrain-aware spawn does not support tilted heightfields')
            hid = model.geom_dataid[gid]
            nr, nc = int(model.hfield_nrow[hid]), int(model.hfield_ncol[hid])
            size = model.hfield_size[hid]
            corners = np.array([[x, y] for x in (lower[0], upper[0]) for y in (lower[1], upper[1])])
            local = (corners - data.geom_xpos[gid, :2]) @ rotation[:2, :2]
            uv = (local + size[:2]) / (2 * size[:2]) * np.array([nc - 1, nr - 1])
            start = np.maximum(np.floor(uv.min(0)).astype(int), 0)
            end = np.minimum(np.ceil(uv.max(0)).astype(int), [nc - 1, nr - 1])
            if np.any(end < start):
                continue
            adr = model.hfield_adr[hid]
            h = model.hfield_data[adr:adr + nr * nc].reshape(nr, nc)
            heights.append(float(data.geom_xpos[gid, 2] + size[2] *
                                 np.max(h[start[1]:end[1]+1, start[0]:end[0]+1])))
        else:
            raise ValueError(f'Unsupported terrain collision shape {kind}; no approximate fallback')
    if not heights:
        raise ValueError('Initial pose has no supporting original terrain geometry')
    return max(heights)


def terrain_height_at(model, data, ids, point):
    """Exact native per-geometry rays; no reliance on a mutated world's BVH."""
    point = np.asarray(point)
    start = np.r_[point, terrain_height_upper_bound(model, data, ids, point, point) + 1.]
    direction = np.array([0., 0., -1.])
    low, high = geom_bounds(model, data, ids)
    distances = []
    for slot in _overlapping_terrain_slots(model.geom_type[ids], low, high, point, point):
        gid = ids[slot]
        kind = model.geom_type[gid]
        if kind == mujoco.mjtGeom.mjGEOM_HFIELD:
            distance = mujoco.mj_rayHfield(model, data, int(gid), start, direction)
        else:
            distance = mujoco.mju_rayGeom(data.geom_xpos[gid], data.geom_xmat[gid], model.geom_size[gid], start, direction, int(kind))
        if distance >= 0:
            distances.append(distance)
    if not distances:
        raise ValueError('Native terrain probe found no surface')
    return float(start[2] - min(distances))


def build_pose_tables(model, origins, *, root_qadr, joint_qadr, joint_pos,
                      robot_geom_ids, settings, clearance_range, default_quat,
                      bank_tables=None):
    model = exhaustive_collision_model(model)  # Independent exact offline collision verification.
    data = mujoco.MjData(model)
    rng = np.random.default_rng(settings.initial_state_seed)
    n = settings.initial_state_samples
    xy = rng.uniform(-settings.initial_state_xy_extent, settings.initial_state_xy_extent, (n, 2))
    yaw = rng.uniform(-np.pi, np.pi, n)
    clearance = rng.uniform(*clearance_range, n)
    robot_geom_ids = np.asarray(robot_geom_ids, dtype=int)
    robot_geom_ids = robot_geom_ids[(model.geom_contype[robot_geom_ids] |
                                     model.geom_conaffinity[robot_geom_ids]) != 0]
    if len(robot_geom_ids) == 0 or len(root_qadr) != 7:
        raise ValueError('Terrain-aware initial states require collision geometry and one free root')
    all_ids = np.arange(model.ngeom)
    static = (model.body_weldid[model.geom_bodyid] == 0)
    terrain_ids = all_ids[static & ((model.geom_contype | model.geom_conaffinity) != 0)]
    poses = np.empty((*origins.shape[:2], n, 7))
    spans = np.empty(poses.shape[:3])
    max_penetration = 0.
    for level in range(origins.shape[0]):
        if bank_tables is not None:
            bank_tables.apply_cpu(model, level)
        for kind, origin in enumerate(origins[level]):
            for i in range(n):
                quat = np.empty(4)
                mujoco.mju_mulQuat(quat, np.array([np.cos(yaw[i]/2), 0, 0, np.sin(yaw[i]/2)]), default_quat)
                root = np.r_[origin[:2] + xy[i], 0., quat]
                data.qpos[:] = model.qpos0
                data.qpos[joint_qadr] = joint_pos
                data.qpos[root_qadr] = root
                mujoco.mj_kinematics(model, data)
                low, high = geom_bounds(model, data, robot_geom_ids)
                height = terrain_height_upper_bound(model, data, terrain_ids,
                                                     low[:, :2].min(0), high[:, :2].max(0))
                root[2] = height - low[:, 2].min() + clearance[i]
                data.qpos[root_qadr] = root
                # Collision check of the original complete model; never discard
                # a pose and draw an easier replacement if this proof fails.
                mujoco.mj_fwdPosition(model, data)
                for contact in data.contact[:data.ncon]:
                    a, b = contact.geom
                    if ((a in robot_geom_ids and b in terrain_ids) or
                            (b in robot_geom_ids and a in terrain_ids)):
                        max_penetration = max(max_penetration, -float(contact.dist))
                        if contact.dist < -1e-7:
                            raise ValueError(f'Authored initial state penetrates terrain: {level, kind, i, contact.dist}')
                # Diagnostic range of the true surface at footprint centre and
                # corners, not a criterion for accepting/rejecting positions.
                footprint = [low[:, :2].min(0), high[:, :2].max(0)]
                samples = [terrain_height_at(model, data, terrain_ids, point)
                           for point in [root[:2], *[np.array([x,y]) for x in (footprint[0][0],footprint[1][0])
                                                   for y in (footprint[0][1],footprint[1][1])]]]
                spans[level, kind, i] = max(samples) - min(samples)
                poses[level, kind, i] = np.r_[xy[i], root[2], quat]
    if not np.isfinite(poses).all():
        raise ValueError('Nonfinite terrain initial-state table')
    return PoseTables(poses, spans, max_penetration)


class TerrainInitialStates:
    def __init__(self, env, bank):
        import torch
        self.env = env
        cfg, robot = env.cfg, env.scene['robot']
        event = cfg.events['reset_robot_joints'].params
        if event['position_range'] != (0., 0.) or event['velocity_range'] != (0., 0.):
            raise ValueError('terrain_poses_v1 specifies the nominal fixed joint pose; nonzero joint reset is a different initial-state contract')
        pose = cfg.events['reset_base'].params['pose_range']
        if any(pose.get(k, (0.,0.)) != (0.,0.) for k in ('roll', 'pitch')):
            raise ValueError('terrain_poses_v1 specifies yaw-only orientation variation')
        index = robot.indexing
        kwargs = dict(root_qadr=index.free_joint_q_adr.cpu().numpy(),
            joint_qadr=index.joint_q_adr.cpu().numpy(),
            joint_pos=robot.data.default_joint_pos[0].cpu().numpy(),
            robot_geom_ids=index.geom_ids.cpu().numpy(), settings=cfg.lp_acrl,
            default_quat=robot.data.default_root_state[0,3:7].cpu().numpy(),
            clearance_range=pose['z'], bank_tables=None if bank is None else bank.cpu_tables)
        origins = env.scene.terrain.terrain_origins.cpu().numpy()
        # Exact content-addressed cache, including code, all model bytes, the
        # logical bank content, distribution and nominal articulation.
        payload = mujoco.mj_sizeModel(env.sim.mj_model)
        model_bytes = np.empty(payload, dtype=np.uint8)
        mujoco.mj_saveModel(env.sim.mj_model, buffer=model_bytes)
        from .tasks.velocity.mdp.lp_acrl import digest
        signature = dict(profile='terrain_poses_v1', extent=cfg.lp_acrl.initial_state_xy_extent,
                         samples=cfg.lp_acrl.initial_state_samples, seed=cfg.lp_acrl.initial_state_seed,
                         clearance=pose['z'], code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                         model_sha256=hashlib.sha256(model_bytes.tobytes()).hexdigest(),
                         bank=None if bank is None else bank.content_sha256,
                         joint_pos=kwargs['joint_pos'].tolist(), default_quat=kwargs['default_quat'].tolist())
        key = digest(signature)
        cache = Path(__file__).resolve().parents[1] / 'artifacts/cache/initial_states' / (key+'.npz')
        if cache.exists():
            with np.load(cache, allow_pickle=False) as z:
                tables = PoseTables(z['poses'].copy(), z['surface_span'].copy(), float(z['max_penetration']))
                actual = hashlib.sha256(tables.poses.tobytes()+tables.surface_span.tobytes()).hexdigest()
                if str(z['content_sha256']) != actual or not np.isfinite(tables.poses).all():
                    raise ValueError('Initial-state cache checksum/finite verification failed')
        else:
            print(f'[LP InitialStates] Authoring {origins.shape[:2]} x {cfg.lp_acrl.initial_state_samples} poses from original collision surfaces', flush=True)
            tables = build_pose_tables(env.sim.mj_model, origins, **kwargs)
            actual = hashlib.sha256(tables.poses.tobytes()+tables.surface_span.tobytes()).hexdigest()
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_suffix('.tmp.npz')
            np.savez(tmp, poses=tables.poses, surface_span=tables.surface_span,
                     max_penetration=tables.max_initial_penetration_m, content_sha256=actual)
            tmp.replace(cache)
        if tables.poses.shape != (*origins.shape[:2],cfg.lp_acrl.initial_state_samples,7):
            raise ValueError('Initial-state cache shape does not match logical terrain resources')
        self.poses = torch.as_tensor(tables.poses, device=env.device, dtype=torch.float32)
        self.surface_span = torch.as_tensor(tables.surface_span, device=env.device, dtype=torch.float32)
        self.selected_pose = torch.full((env.num_envs,), -1, device=env.device, dtype=torch.long)
        self.signature = {**signature, 'key':key, 'content_sha256':actual,
                          'max_initial_penetration_m':tables.max_initial_penetration_m,
                          'nonflat_native_probe_fraction_by_resource':(tables.surface_span>1e-5).mean(-1).tolist()}
        print(f'[LP InitialStates] verified {key[:16]}; penetration={tables.max_initial_penetration_m:g}m', flush=True)

    def reset(self, env_ids, sampler):
        import torch
        env, robot = self.env, self.env.scene['robot']
        ids = torch.randint(self.poses.shape[2], (len(env_ids),), generator=sampler.generator).to(env.device)
        self.selected_pose[env_ids] = ids
        terrain = env.scene.terrain
        root = self.poses[terrain.terrain_levels[env_ids], terrain.terrain_types[env_ids], ids].clone()
        root[:,:2] += terrain.env_origins[env_ids,:2]
        robot.write_root_link_pose_to_sim(root, env_ids=env_ids)
        robot.write_root_link_velocity_to_sim(robot.data.default_root_state[env_ids,7:13], env_ids=env_ids)
