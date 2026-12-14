"""Independent MuJoCo solve and Jacobian oracles; no policy or GPU simulation."""
import numpy as np
import unittest

from src.experiment_control.him_contact_audit import ControlContactFrames, NativeFootTerrainReader


def fixture(cone):
    import mujoco
    import mujoco_warp as mjw

    # An inclined box foot and a noncentral inertia on a floating articulated
    # robot, so a geom-center velocity or an incorrect cvel origin is observable.
    m = mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option timestep="0.004" gravity="0 0 -9.81" cone="{cone}" integrator="implicitfast"/>
      <worldbody>
        <geom name="ground" type="plane" size="4 4 .1" euler="0 20 0"
              condim="6" friction=".8 .03 .004"/>
        <body name="torso">
          <freejoint/>
          <inertial pos=".22 .08 .24" mass="3" diaginertia=".14 .15 .19"/>
          <body name="leg" pos=".15 .02 .05">
            <joint name="ankle" type="hinge" axis="0 1 0"/>
            <geom name="foot" type="box" size=".12 .08 .06" euler="0 20 0"
                  mass=".5" condim="6" friction=".7 .03 .005"/>
          </body>
        </body>
      </worldbody>
    </mujoco>''')
    d = mujoco.MjData(m)
    foot = m.geom('foot').id
    ground = m.geom('ground').id
    angle = np.deg2rad(20.)
    normal = np.array([np.sin(angle), 0., np.cos(angle)])
    d.qpos[:3] = .056*normal - m.body('leg').pos
    d.qvel[:] = [.45, .22, -.31, .66, 1.9, .21, -1.4]
    pre = mujoco.MjData(m)
    pre.qpos[:] = d.qpos
    pre.qvel[:] = d.qvel
    mujoco.mj_forward(m, pre)
    mujoco.mj_step(m, d)
    assert d.ncon == 4 and np.count_nonzero(d.contact.efc_address >= 0) == 4
    wm = mjw.put_model(m)
    wd = mjw.put_data(m, d, nworld=2, nconmax=8, njmax=96)
    return m, d, pre, wm, wd, foot, ground, normal


def cpu_expected(m, d, pre, foot, ground):
    import mujoco

    vectors, wrenches, frictions, jt = [], [], [], []
    a, b = np.empty((3, m.nv)), np.empty((3, m.nv))
    for i in range(d.ncon):
        c = d.contact[i]
        assert set(c.geom) == {foot, ground}
        sign = 1 if c.geom[1] == foot else -1
        wrench = np.zeros(6)
        mujoco.mj_contactForce(m, d, i, wrench)
        rotation = c.frame.reshape(3,3)
        normal = sign * rotation[0]
        mujoco.mj_jac(m, pre, a, None, c.pos, int(m.geom_bodyid[foot]))
        mujoco.mj_jac(m, pre, b, None, c.pos, int(m.geom_bodyid[ground]))
        jac = a-b
        velocity = jac@pre.qvel
        vectors.append([c.pos, normal, sign*(rotation.T@wrench[:3]), velocity,
                        velocity-normal*np.dot(normal,velocity)])
        wrenches.append(wrench)
        frictions.append(c.friction.copy())
        jt.append(jac)
    return np.asarray(vectors), np.asarray(wrenches), np.asarray(frictions), np.asarray(jt)


def check_native_contact_wrench_and_surface_velocity(cone):
    import warp as wp

    with wp.ScopedDevice('cpu'):
        m, d, pre, wm, wd, foot, ground, n = fixture(cone)
        want, force, friction, jac = cpu_expected(m, d, pre, foot, ground)
        before = [x.numpy().copy() for x in (wd.time, wd.qpos, wd.qvel, wd.cvel, wd.efc.force,
                                            wd.contact.efc_address, wd.contact.frame, wd.contact.geom)]
        probe = NativeFootTerrainReader(m, wm, wd, foot_groups=[(foot,)], terrain_geoms=[ground])
        got = probe.read_after_step(np.array([False, True]))
        np.testing.assert_array_equal(got.native_slot, np.arange(4,8))
        np.testing.assert_array_equal(got.tags, [[1,0,foot,ground,6]]*4)
        np.testing.assert_allclose(got.vectors, want, atol=2e-6, rtol=3e-6)
        np.testing.assert_allclose(got.native_wrench, force, atol=2e-6, rtol=3e-6)
        np.testing.assert_allclose(got.friction, friction, atol=1e-7, rtol=0)
        np.testing.assert_allclose(got.vectors[:,1], np.broadcast_to(n,(4,3)), atol=1e-7, rtol=0)
        assert (got.native_wrench[:,0] > 0).all()
        # qvel after integration is not the state used by the force solve.
        assert np.max(np.abs(jac@d.qvel - got.vectors[:,3])) > .01
        # Passive recording does not mutate either the solve or integrated state.
        for old, field in zip(before,(wd.time, wd.qpos, wd.qvel, wd.cvel, wd.efc.force,
                                      wd.contact.efc_address, wd.contact.frame, wd.contact.geom), strict=True):
            np.testing.assert_array_equal(field.numpy(), old)
        # Inactive/finished slots must not leak into the owned earlier snapshot.
        other = probe.read_after_step(np.array([True, False]))
        assert (other.tags[:,0]==0).all() and (got.tags[:,0]==1).all()
        np.testing.assert_allclose(other.vectors, got.vectors, atol=0, rtol=0)


def check_contact_order():
    import warp as wp

    with wp.ScopedDevice('cpu'):
        m, _, _, wm, wd, foot, ground, _ = fixture('elliptic')
        a = NativeFootTerrainReader(m, wm, wd, foot_groups=[(foot,)], terrain_geoms=[ground])
        b = NativeFootTerrainReader(m, wm, wd, foot_groups=[(ground,)], terrain_geoms=[foot])
        active = np.array([True, False])
        x, y = a.read_after_step(active), b.read_after_step(active)
        np.testing.assert_array_equal(x.native_slot, y.native_slot)
        np.testing.assert_allclose(x.vectors[:,0], y.vectors[:,0], atol=0, rtol=0)
        np.testing.assert_allclose(x.vectors[:,1:], -y.vectors[:,1:], atol=0, rtol=0)
        np.testing.assert_array_equal(x.native_wrench, y.native_wrench)


def check_native_overflow(raises):
    import warp as wp

    with wp.ScopedDevice('cpu'):
        m, _, _, wm, wd, foot, ground, _ = fixture('pyramidal')
        probe = NativeFootTerrainReader(m, wm, wd, foot_groups=[(foot,)], terrain_geoms=[ground])
        wd.nacon.assign(np.array([wd.naconmax+1], dtype=np.int32))
        with raises(RuntimeError, 'overflow'):
            probe.read_after_step(np.array([True, True]))


class NativeFootTerrainReaderTests(unittest.TestCase):
    def test_pyramidal_uses_same_solve(self):
        check_native_contact_wrench_and_surface_velocity('pyramidal')

    def test_elliptic_uses_same_solve(self):
        check_native_contact_wrench_and_surface_velocity('elliptic')

    def test_contact_order_does_not_flip_load_interpretation(self):
        check_contact_order()

    def test_native_overflow_is_a_failure_not_a_shortened_trace(self):
        check_native_overflow(self.assertRaisesRegex)

    def test_real_warp_substeps_are_read_only_and_aligned_to_applied_command(self):
        import mujoco_warp as mjw
        import warp as wp

        with wp.ScopedDevice('cpu'):
            m, d, _, wm, instance, foot, ground, _ = fixture('elliptic')
            same_initial = mjw.put_data(m, d, nworld=2, nconmax=8, njmax=96)
            probe = NativeFootTerrainReader(m, wm, instance, foot_groups=[(foot,)], terrain_geoms=[ground])
            window = ControlContactFrames(4)
            cmd = np.array([[3.,4.,.5],[0.,0.,0.]])
            active = np.array([True,True])
            window.begin(completed_controls=0, completed_native_steps=0, command=cmd, active=active)
            # The live command buffer belongs to the manager and will advance.
            # A recorded action must retain the command used during its solve.
            cmd[:] = 0.5
            for k in range(1,5):
                mjw.step(wm, instance)
                window.add_solve(k, probe.read_after_step(active))
                mjw.step(wm, same_initial)
                for name in ('time','qpos','qvel','cvel','nacon','nefc'):
                    np.testing.assert_array_equal(getattr(instance,name).numpy(),getattr(same_initial,name).numpy())
                np.testing.assert_array_equal(instance.efc.force.numpy(),same_initial.efc.force.numpy())
            mjw.forward(wm, instance)
            mjw.forward(wm, same_initial)
            for name in ('time','qpos','qvel','cvel','nacon','nefc'):
                np.testing.assert_array_equal(getattr(instance,name).numpy(),getattr(same_initial,name).numpy())
            # A worked example for the endpoint scorer; no simulated policy.
            frame = window.finish(completed_controls=1, completed_native_steps=4,
                                  endpoint=np.array([[2.,1.,.25],[-.3,.2,-.1]]))
            assert len(frame.contact_solves)==4 and frame.control_step==frame.first_native_step==1
            assert frame.contact_solves[0].native_slot.size>0
            ids, raw, moving, e = frame.signed_errors()
            np.testing.assert_array_equal(ids,[0,1])
            np.testing.assert_array_equal(moving,[0])
            np.testing.assert_allclose(e,[[-3.,-1.]],atol=1e-14)
            np.testing.assert_allclose(raw,[[-1.,-3.,-.25],[-.3,.2,-.1]],atol=1e-14)

    def test_no_shifted_or_reset_contact_frame_is_accepted(self):
        import warp as wp

        with wp.ScopedDevice('cpu'):
            m, _, _, wm, wd, foot, ground, _ = fixture('pyramidal')
            probe = NativeFootTerrainReader(m, wm, wd, foot_groups=[(foot,)], terrain_geoms=[ground])
            cmd, active = np.zeros((2,3)), np.array([True,False])
            contacts = probe.read_after_step(active)
            window = ControlContactFrames(4)
            window.begin(completed_controls=5, completed_native_steps=20, command=cmd, active=active)
            with self.assertRaisesRegex(ValueError,'Missing, duplicated or late'):
                window.add_solve(22,contacts)
            window.add_solve(21,contacts)
            with self.assertRaisesRegex(ValueError,'close exactly one'):
                window.finish(completed_controls=6, completed_native_steps=24, endpoint=cmd)
            with self.assertRaisesRegex(ValueError,'outside the logical trial mask'):
                window.add_solve(22,probe.read_after_step(np.array([False,True])))
