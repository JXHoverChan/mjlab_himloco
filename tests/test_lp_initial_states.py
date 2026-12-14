"""CPU regression for task-independent, terrain-aware initial states."""
import math
from dataclasses import replace
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from src.tasks.velocity.mdp.lp_acrl import LpAcrlConfig


def test_explicit_initial_distribution_contract():
    cfg = LpAcrlConfig(initial_state_profile='terrain_poses_v1')
    assert cfg.initial_state_xy_extent == 4.
    assert cfg.initial_state_samples == 256
    for change in ({'initial_state_samples': 0}, {'initial_state_xy_extent': float('nan')},
                   {'initial_state_profile': 'unknown'}):
        with pytest.raises(ValueError):
            replace(cfg, **change)


def test_original_collision_surface_bounds_and_pose_coverage():
    from src.terrain_initial_states import build_pose_tables, terrain_height_upper_bound
    spec = mujoco.MjSpec()
    # The same collision geometry contains a flat central platform and steps.
    spec.worldbody.add_geom(name='ground', type=mujoco.mjtGeom.mjGEOM_BOX,
                            size=[6, 6, .1], pos=[0, 0, -.1])
    spec.worldbody.add_geom(name='step', type=mujoco.mjtGeom.mjGEOM_BOX,
                            size=[1, 6, .2], pos=[3, 0, .2])
    body = spec.worldbody.add_body(name='robot')
    body.add_freejoint()
    body.add_geom(name='foot', type=mujoco.mjtGeom.mjGEOM_SPHERE,
                  size=[.1, 0, 0], mass=1, pos=[0, 0, -.3])
    model = spec.compile()
    origins = np.zeros((2, 1, 3))
    cfg = LpAcrlConfig(initial_state_profile='terrain_poses_v1')
    kwargs = dict(root_qadr=np.arange(7), joint_qadr=np.empty(0, int), joint_pos=np.empty(0),
                  robot_geom_ids=np.array([model.geom('foot').id]), settings=cfg,
                  clearance_range=(.01, .05), default_quat=np.array([1., 0, 0, 0]))
    first = build_pose_tables(model, origins, **kwargs)
    second = build_pose_tables(model, origins, **kwargs)
    np.testing.assert_array_equal(first.poses, second.poses)
    # Same pose support for every command and level, not a yaw-specific patch.
    np.testing.assert_array_equal(first.poses[0, 0, :, :2], first.poses[1, 0, :, :2])
    assert np.max(np.abs(first.poses[..., :2])) <= 4.
    assert np.mean(np.max(np.abs(first.poses[0, 0, :, :2]), axis=-1) > 1.5) > .75
    data = mujoco.MjData(model)
    for pose in first.poses[0, 0]:
        data.qpos[:] = pose
        mujoco.mj_forward(model, data)
        assert all(data.contact[i].dist >= -1e-9 for i in range(data.ncon))
    data.qpos[:] = first.poses[0, 0, 0]
    mujoco.mj_forward(model, data)
    ids = np.array([model.geom('ground').id, model.geom('step').id])
    assert terrain_height_upper_bound(model, data, ids, [2.5, -.2], [2.8, .2]) == pytest.approx(.4)
    assert first.max_initial_penetration_m <= 1e-9


def test_new_profile_changes_only_planar_tracking_reward():
    from src.tasks.velocity.config.go2.env_cfgs import HIMloco_Go2_env_cfg
    from src.tasks.velocity.mdp.reward_profiles import apply_him_reward_profile
    from src.tasks.velocity.mdp import rewards
    a, b = HIMloco_Go2_env_cfg(), HIMloco_Go2_env_cfg()
    apply_him_reward_profile(a, 'baseline_v2')
    apply_him_reward_profile(b, 'planar_v3')
    assert b.rewards['track_linear_velocity'].func is rewards.track_planar_velocity
    assert b.rewards['track_linear_velocity'].params['std'] == .5
    for key in a.rewards.keys() - {'track_linear_velocity'}:
        assert a.rewards[key] == b.rewards[key]
    assert a.scene.sensors == b.scene.sensors


def test_terrain_initial_distribution_enters_geometry_and_checkpoint_contract():
    from src.tasks.velocity.config.go2.env_cfgs import HIMloco_Go2_LPACRL_env_cfg
    from src.tasks.velocity.mdp.lp_acrl import LearningProgressSampler
    cfg = HIMloco_Go2_LPACRL_env_cfg()
    new = replace(cfg, lp_acrl=replace(cfg.lp_acrl, initial_state_profile='terrain_poses_v1'))
    assert new.validate_task_geometry()['reset_xy_extent_m'] == 4.
    assert new.events['reset_base'].func.__name__ == 'reset_root_from_terrain_poses'
    old_state = LearningProgressSampler(cfg.lp_acrl).state_dict()
    with pytest.raises(ValueError):
        LearningProgressSampler(new.lp_acrl).load_state_dict(old_state)


def test_heightfield_upper_bound_covers_triangle_interiors():
    from src.terrain_initial_states import terrain_height_upper_bound
    spec=mujoco.MjSpec()
    hf=spec.add_hfield(name='h',nrow=3,ncol=3,size=[1,1,2,.1])
    hf.userdata=[0,0,0,0,1,0,0,0,0]
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_HFIELD,hfieldname='h')
    model=spec.compile();data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    upper=terrain_height_upper_bound(model,data,np.array([0]),[-.05,-.05],[.05,.05])
    assert upper == pytest.approx(2.)
    for x in np.linspace(-.05,.05,5):
        for y in np.linspace(-.05,.05,5):
            d=mujoco.mj_ray(model,data,np.array([x,y,4.]),np.array([0.,0.,-1.]),None,True,-1,np.zeros(1,dtype=np.int32))
            assert 4-d <= upper+1e-12


def test_cpu_pose_verification_does_not_trust_stale_static_bvh():
    from src.terrain_initial_states import exhaustive_collision_model
    xml='<mujoco><worldbody>'+''.join(
        f'<geom name="g{i}" type="box" size="1 1 .1" pos="{4*i} 0 -.1"/>' for i in range(6)) + (
        '<body pos="0 0 1.99"><freejoint/><geom type="sphere" size=".1" mass="1"/></body></worldbody></mujoco>')
    model=mujoco.MjModel.from_xml_string(xml)
    model.geom_pos[0,2]=1
    model.geom_size[0,2]=1
    model.geom_aabb.reshape(-1,2,3)[0,1,2]=1
    model.geom_rbound[0]=np.sqrt(3)
    native=mujoco.MjModel.from_xml_string(xml.replace(
        'name="g0" type="box" size="1 1 .1" pos="0 0 -.1"',
        'name="g0" type="box" size="1 1 1" pos="0 0 1"'))
    checked=exhaustive_collision_model(model)
    original_flags=model.opt.disableflags
    # Both easy and penetrating states, also outside the old static BVH.
    for z in [0.,1.8,1.99,2.05,2.2,3.]:
        a,b=mujoco.MjData(checked),mujoco.MjData(native)
        a.qpos[2]=b.qpos[2]=z
        mujoco.mj_forward(checked,a);mujoco.mj_forward(native,b)
        assert a.ncon==b.ncon
        np.testing.assert_allclose(sorted(c.dist for c in a.contact[:a.ncon]),
                                   sorted(c.dist for c in b.contact[:b.ncon]),atol=1e-12)
    assert model.opt.disableflags==original_flags  # no live-model flag changes


def _scalar_overlap_slots(kinds, low, high, lower, upper):
    """Exact scalar predicate used before the vectorization, including seams."""
    return np.array([i for i, kind in enumerate(kinds)
                     if kind == mujoco.mjtGeom.mjGEOM_PLANE or not (
                         np.any(high[i, :2] < lower) or np.any(low[i, :2] > upper))], dtype=int)


def test_vectorized_terrain_candidates_preserve_scalar_order_and_boundaries():
    from src.terrain_initial_states import _overlapping_terrain_slots
    rng = np.random.default_rng(721)
    low = rng.uniform(-12, 12, (128, 3))
    high = low + rng.uniform(.01, 3, (128, 3))
    kinds = np.full(128, int(mujoco.mjtGeom.mjGEOM_BOX))
    kinds[::17] = int(mujoco.mjtGeom.mjGEOM_PLANE)
    kinds[1::19] = int(mujoco.mjtGeom.mjGEOM_HFIELD)
    rectangles = [(v[:2], v[:2]) for v in low] + [(v[:2], v[:2]) for v in high]
    for _ in range(100):
        a = rng.uniform(-12, 12, 2)
        rectangles.append((a, a + rng.uniform(0, 4, 2)))
    for lower, upper in rectangles:
        expected = _scalar_overlap_slots(kinds, low, high, lower, upper)
        np.testing.assert_array_equal(_overlapping_terrain_slots(kinds, low, high, lower, upper), expected)


def test_vectorized_pose_authoring_is_bitwise_identical_to_scalar_candidates(monkeypatch):
    from src import terrain_initial_states as initial_states
    spec = mujoco.MjSpec()
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[10, 10, .1])
    field = spec.add_hfield(name='rough', nrow=5, ncol=5, size=[5, 5, .35, .1])
    field.userdata = np.random.default_rng(7).uniform(0, 1, 25).tolist()
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname='rough')
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[.8, 3, .3], pos=[2, 0, .3])
    for i in range(48):
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[.1, .1, .2], pos=[20+i, 0, .2])
    body = spec.worldbody.add_body()
    body.add_freejoint()
    body.add_geom(name='foot', type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[.1, 0, 0], pos=[0, 0, -.3], mass=1)
    model = spec.compile()
    kwargs = dict(root_qadr=np.arange(7), joint_qadr=np.empty(0, int), joint_pos=np.empty(0),
                  robot_geom_ids=np.array([model.geom('foot').id]),
                  settings=LpAcrlConfig(initial_state_profile='terrain_poses_v1', initial_state_samples=32),
                  clearance_range=(.01, .05), default_quat=np.array([1., 0, 0, 0]))
    origins = np.zeros((2, 1, 3))
    vectorized = initial_states.build_pose_tables(model, origins, **kwargs)
    monkeypatch.setattr(initial_states, '_overlapping_terrain_slots', _scalar_overlap_slots)
    scalar = initial_states.build_pose_tables(model, origins, **kwargs)
    np.testing.assert_array_equal(vectorized.poses, scalar.poses)
    np.testing.assert_array_equal(vectorized.surface_span, scalar.surface_span)
    assert vectorized.max_initial_penetration_m == scalar.max_initial_penetration_m
