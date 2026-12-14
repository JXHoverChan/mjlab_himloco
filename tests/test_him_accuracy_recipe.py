"""CPU equations/configuration contracts; no simulator or GPU construction."""
from src.mujoco_warp_runtime import configure_runtime

configure_runtime()

from copy import deepcopy
from dataclasses import asdict
import math
from types import SimpleNamespace
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from tensordict import TensorDict

from src.experiment_control.him_accuracy_recipe import (
    ACTOR_HISTORY_LENGTH, ACTOR_MIRROR_CHUNK_SIZE, ACTOR_MIRROR_LOSS_COEF,
    ACTOR_MIRROR_PHASE_NEGATE, ACTOR_MIRROR_WARMUP_ITERS, ACTOR_TEMPORAL_CHANNELS, ACTOR_TEMPORAL_DIM,
    ACTOR_TEMPORAL_LAYERNORM, ACTOR_TEMPORAL_MODE, AUX_HIDDEN_DIMS, AUX_LOSS_COEF, AUX_OBS_GROUP,
    AUX_STATE_DIM, CAPACITY_CASES, CAPACITY_UPDATES, COMMAND_REFERENCE,
    DESIRED_KL, ENABLE_AUX_TERRAIN_STATE, ENCODER_LEARNING_RATE, ENTROPY_COEF, EPOCHS, EPISODE_LENGTH_S,
    ESTIMATION_LOSS_COEF, FIRST_REVIEW, FOOT_FRICTION_RANGE, GRADIENT_ACCUMULATION_STEPS,
    HIM_TEMPERATURE, KL_ADAPT_SCOPE, LEARNING_RATE, LP_REFERENCE_MIX_RATIO, LP_TEMPERATURE, LP_WINDOW_SIZE,
    MAX_LEARNING_RATE, MINIBATCH_SAMPLES, MIN_LEARNING_RATE, PUSH_INTERVAL_S,
    PUSH_PLANAR_ONLY, RESUME_KL_GRACE_ITERS, REWARD_PROFILE, ROLLOUT_CHUNKS, ROLLOUT_STEPS,
    SOURCE_ENCODER_DECOUPLE_VELOCITY, SOURCE_ENCODER_HIDDEN_DIMS, SWAP_LOSS_COEF,
    TASK_PRIOR_PROFILE, VELOCITY_CONV_CHANNELS, VELOCITY_CONV_DILATIONS, VELOCITY_HIDDEN_DIMS,
    VERSION, capture_configuration, configuration_snapshot,
    flags_from_command, select_capacity, summarize_capacity, training_command,
)
from src.tasks.velocity.config.go2.env_cfgs import (
    HIMLpAcrlGo2EnvCfg, HIMloco_Go2_LPACRL_env_cfg, HIMloco_Go2_env_cfg,
)
from src.tasks.velocity.config.go2.rl_cfg import unitree_go2_him_runner_cfg
from src.tasks.velocity.mdp import rewards
from src.tasks.velocity.mdp.lp_acrl_terms import _contract_value
from src.tasks.velocity.mdp.reward_profiles import apply_him_reward_profile
from src.tasks.velocity.rl.himencoder import HIMEncoder
from src.tasks.velocity.rl.himppo import HIM_PPO


class AccuracyRewardTests(unittest.TestCase):
    def environment(self, commands, linear=None, angular=None):
        return SimpleNamespace(
            command_manager=SimpleNamespace(get_command=lambda _: commands),
            scene={'robot':SimpleNamespace(data=SimpleNamespace(
                root_link_lin_vel_b=torch.zeros_like(commands) if linear is None else linear,
                root_link_ang_vel_b=torch.zeros_like(commands) if angular is None else angular))})

    def test_exact_equations_axes_and_signs(self):
        commands=torch.tensor([[0.,0.,0.],[.3,.4,-.5],[-.3,-.4,.5],[1.5,0.,1.5]])
        env=self.environment(commands)
        expected=torch.exp(-torch.tensor([0.,.5,.5,1.5])/.5)
        for fn in (rewards.track_planar_velocity_laplace,rewards.track_yaw_velocity_laplace):
            torch.testing.assert_close(fn(env,.5,'twist'),expected)
        modified=self.environment(commands,torch.tensor([[0.,0.,99.]]).expand(4,3),
                                  torch.tensor([[99.,-99.,0.]]).expand(4,3))
        torch.testing.assert_close(rewards.track_planar_velocity_laplace(modified,.5,'twist'),expected)
        torch.testing.assert_close(rewards.track_yaw_velocity_laplace(modified,.5,'twist'),expected)

    def test_scales_rejected_and_perfect_match_is_finite(self):
        command=torch.zeros(2,3)
        for fn in (rewards.track_planar_velocity_laplace,rewards.track_yaw_velocity_laplace):
            for bad in (0.,-1.,float('nan'),float('inf')):
                with self.assertRaises(ValueError):fn(self.environment(command),bad,'twist')
            self.assertTrue(torch.equal(fn(self.environment(command),.5,'twist'),torch.ones(2)))

    def test_only_tracking_functions_change_and_profile_is_repeatable(self):
        cfg=HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest')
        before=configuration_snapshot(cfg)
        apply_him_reward_profile(cfg,'paper_stable_rest_laplace')
        after=configuration_snapshot(cfg)
        for term in ('track_linear_velocity','track_angular_velocity'):
            after['rewards'][term]['func']=before['rewards'][term]['func']
        self.assertEqual(before,after)
        expected=configuration_snapshot(cfg)
        apply_him_reward_profile(cfg,'paper_stable_rest_laplace')
        self.assertEqual(expected,configuration_snapshot(cfg))
        self.assertEqual(cfg.rewards['is_terminated'].weight,-100.)
        self.assertEqual(cfg.rewards['stand_still'].weight,-1.)

    def test_laplace_v2_decoupled_rewards_and_round_trip(self):
        baseline=HIMloco_Go2_env_cfg(reward_profile='legacy')
        baseline_snap=configuration_snapshot(baseline)
        cfg=HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v2')
        self.assertEqual(cfg.rewards['track_linear_velocity'].func, rewards.track_planar_velocity_laplace)
        self.assertEqual(cfg.rewards['track_linear_velocity'].weight, 2.0)
        self.assertEqual(cfg.rewards['track_linear_velocity'].params['std'], 0.35)
        self.assertEqual(cfg.rewards['track_angular_velocity'].func, rewards.track_yaw_velocity_laplace)
        self.assertEqual(cfg.rewards['track_angular_velocity'].weight, 1.0)
        self.assertEqual(cfg.rewards['track_angular_velocity'].params['std'], 0.35)
        self.assertEqual(cfg.rewards['vertical_velocity_l2'].weight, -0.3)
        self.assertEqual(cfg.rewards['smoothness_l2'].weight, -0.005)
        self.assertEqual(cfg.rewards['foot_slip'].weight, -0.08)
        self.assertEqual(cfg.rewards['foot_clearance'].func, rewards.feet_terrain_clearance)
        self.assertEqual(cfg.rewards['foot_clearance'].weight, -0.15)
        self.assertEqual(cfg.rewards['foot_clearance'].params['target_height'], 0.10)
        self.assertEqual(cfg.rewards['foot_clearance'].params['height_sensor_name'], 'foot_height_scan')
        self.assertEqual(cfg.rewards['excess_swing_time'].func, rewards.excess_feet_air_time)
        self.assertEqual(cfg.rewards['excess_swing_time'].weight, -1.0)
        snap=configuration_snapshot(cfg)
        apply_him_reward_profile(cfg, 'paper_stable_rest_laplace_v2')
        self.assertEqual(snap, configuration_snapshot(cfg))
        apply_him_reward_profile(cfg, 'legacy')
        self.assertEqual(baseline_snap, configuration_snapshot(cfg))

    def test_laplace_v3_multiscale_and_round_trip(self):
        from mjlab.sensor.terrain_height_sensor import TerrainHeightSensor
        baseline=HIMloco_Go2_env_cfg(reward_profile='legacy')
        baseline_snap=configuration_snapshot(baseline)
        cfg=HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v3')
        self.assertEqual(cfg.rewards['track_linear_velocity'].func, rewards.track_planar_velocity_multiscale)
        self.assertEqual(cfg.rewards['track_linear_velocity'].weight, 2.2)
        self.assertEqual(cfg.rewards['track_linear_velocity'].params, {
            'command_name': 'twist', 'fine_std': 0.28, 'coarse_std': 1.0, 'fine_weight': 0.55,
        })
        self.assertEqual(cfg.rewards['track_angular_velocity'].func, rewards.track_yaw_velocity_laplace)
        self.assertEqual(cfg.rewards['track_angular_velocity'].weight, 1.0)
        self.assertEqual(cfg.rewards['terrain_progress'].weight, 0.35)
        self.assertEqual(cfg.rewards['foot_clearance'].func, rewards.feet_min_terrain_clearance)
        self.assertEqual(cfg.rewards['foot_clearance'].weight, -0.05)
        self.assertEqual(cfg.rewards['foot_clearance'].params['target_height'], 0.08)
        self.assertEqual(cfg.rewards['excess_swing_time'].params['max_air_time'], 0.55)
        snap=configuration_snapshot(cfg)
        apply_him_reward_profile(cfg, 'paper_stable_rest_laplace_v3')
        self.assertEqual(snap, configuration_snapshot(cfg))
        apply_him_reward_profile(cfg, 'legacy')
        self.assertEqual(baseline_snap, configuration_snapshot(cfg))

        # Verify multiscale monotonicity/bounds and lower-bound-only clearance semantics.
        cmds=torch.tensor([[0., 0., 0.], [0.3, 0., 0.], [1.8, 0., 0.]])
        ms=rewards.track_planar_velocity_multiscale(
            self.environment(cmds), fine_std=0.28, coarse_std=1.0, fine_weight=0.55, command_name='twist'
        )
        self.assertTrue(torch.isclose(ms[0], torch.tensor(1.0)))
        self.assertTrue(0.0 < ms[2] < ms[1] < ms[0])
        with self.assertRaises(ValueError):
            rewards.track_planar_velocity_multiscale(
                self.environment(cmds), fine_std=0.0, coarse_std=1.0, fine_weight=0.5, command_name='twist'
            )

        sensor=object.__new__(TerrainHeightSensor)
        sensor._cache_valid=True
        sensor._cached_data=SimpleNamespace(heights=torch.tensor([[0.03, 0.25], [0.10, 0.22]]))
        robot=SimpleNamespace(data=SimpleNamespace(site_lin_vel_w=torch.ones(2, 2, 3)))
        fake_env=SimpleNamespace(
            scene={'robot': robot, 'foot_height_scan': sensor},
            command_manager=SimpleNamespace(get_command=lambda _: torch.tensor([[1., 0., 0.], [1., 0., 0.]])),
        )
        from mjlab.managers.scene_entity_config import SceneEntityCfg
        sc=SceneEntityCfg('robot', site_names=('a', 'b'))
        sc.site_ids=slice(None)
        pen=rewards.feet_min_terrain_clearance(fake_env, 0.08, 'foot_height_scan', 'twist', asset_cfg=sc)
        expected0=(0.08 - 0.03) * math.hypot(1.0, 1.0)
        self.assertAlmostEqual(float(pen[0]), expected0, places=5)
        self.assertEqual(float(pen[1]), 0.0)

    def test_laplace_v4_anti_thigh_contact_and_round_trip(self):
        baseline=HIMloco_Go2_env_cfg(reward_profile='legacy')
        baseline_snap=configuration_snapshot(baseline)
        cfg=HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v4')
        self.assertEqual(cfg.rewards['track_linear_velocity'].func, rewards.track_planar_velocity_multiscale)
        self.assertEqual(cfg.rewards['track_linear_velocity'].weight, 1.6)
        self.assertEqual(cfg.rewards['track_linear_velocity'].params, {
            'command_name': 'twist', 'fine_std': 0.22, 'coarse_std': 0.85, 'fine_weight': 0.65,
        })
        self.assertEqual(cfg.rewards['track_angular_velocity'].func, rewards.track_yaw_velocity_laplace)
        self.assertEqual(cfg.rewards['track_angular_velocity'].weight, 1.05)
        self.assertEqual(cfg.rewards['track_angular_velocity'].params['std'], 0.28)
        self.assertEqual(cfg.rewards['terrain_progress'].weight, 0.10)
        self.assertEqual(cfg.rewards['is_terminated'].weight, -250.0)
        self.assertEqual(cfg.rewards['base_height_l2'].weight, -2.5)
        self.assertEqual(cfg.rewards['vertical_velocity_l2'].weight, -0.5)
        self.assertEqual(cfg.rewards['action_rate_l2'].weight, -0.015)
        self.assertEqual(cfg.rewards['smoothness_l2'].weight, -0.006)
        self.assertEqual(cfg.rewards['foot_clearance'].func, rewards.feet_min_terrain_clearance)
        self.assertEqual(cfg.rewards['foot_clearance'].weight, -0.18)
        self.assertEqual(cfg.rewards['foot_clearance'].params['target_height'], 0.11)
        self.assertEqual(cfg.rewards['excess_swing_time'].params['max_air_time'], 0.55)
        snap=configuration_snapshot(cfg)
        apply_him_reward_profile(cfg, 'paper_stable_rest_laplace_v4')
        self.assertEqual(snap, configuration_snapshot(cfg))
        apply_him_reward_profile(cfg, 'legacy')
        self.assertEqual(baseline_snap, configuration_snapshot(cfg))

    def test_laplace_v5_launch_basin_and_round_trip(self):
        baseline=HIMloco_Go2_env_cfg(reward_profile='legacy')
        baseline_snap=configuration_snapshot(baseline)
        cfg=HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v5')
        self.assertEqual(cfg.rewards['track_linear_velocity'].func, rewards.track_planar_velocity_multiscale)
        self.assertEqual(cfg.rewards['track_linear_velocity'].weight, 2.1)
        self.assertEqual(cfg.rewards['track_linear_velocity'].params, {
            'command_name': 'twist', 'fine_std': 0.25, 'coarse_std': 1.0, 'fine_weight': 0.55,
        })
        self.assertEqual(cfg.rewards['track_angular_velocity'].func, rewards.track_yaw_velocity_laplace)
        self.assertEqual(cfg.rewards['track_angular_velocity'].weight, 1.15)
        self.assertEqual(cfg.rewards['track_angular_velocity'].params['std'], 0.30)
        self.assertEqual(cfg.rewards['terrain_progress'].weight, 0.30)
        self.assertEqual(cfg.rewards['is_terminated'].weight, -160.0)
        self.assertEqual(cfg.rewards['base_height_l2'].weight, -2.2)
        self.assertEqual(cfg.rewards['body_orientation_l2'].weight, -0.35)
        self.assertEqual(cfg.rewards['vertical_velocity_l2'].weight, -0.35)
        self.assertEqual(cfg.rewards['action_rate_l2'].weight, -0.012)
        self.assertEqual(cfg.rewards['smoothness_l2'].weight, -0.006)
        self.assertEqual(cfg.rewards['foot_clearance'].func, rewards.feet_min_terrain_clearance)
        self.assertEqual(cfg.rewards['foot_clearance'].weight, -0.08)
        self.assertEqual(cfg.rewards['foot_clearance'].params['target_height'], 0.095)
        self.assertEqual(cfg.rewards['excess_swing_time'].params['max_air_time'], 0.55)
        snap=configuration_snapshot(cfg)
        apply_him_reward_profile(cfg, 'paper_stable_rest_laplace_v5')
        self.assertEqual(snap, configuration_snapshot(cfg))
        apply_him_reward_profile(cfg, 'legacy')
        self.assertEqual(baseline_snap, configuration_snapshot(cfg))
        enc15=HIMEncoder(input_dim=47, history_length=15,
                         hidden_dims=SOURCE_ENCODER_HIDDEN_DIMS, predict_velocity=True)
        self.assertEqual(tuple(enc15.mlp[0].weight.shape), (512, 705))

    def test_terrain_plane_normal_height_and_orientation_geometry(self):
        theta=math.radians(23.43)
        slope=math.tan(theta)
        xs=torch.tensor([-0.15, 0.0, 0.15]).repeat(3)
        ys=torch.tensor([-0.15, 0.0, 0.15]).repeat_interleave(3)
        flat_hits=torch.stack((xs, ys, torch.full_like(xs, 1.0)), dim=-1).unsqueeze(0)
        slope_hits=torch.stack((xs, ys, slope * xs), dim=-1).unsqueeze(0)
        quat_flat=torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        # Pitch nose-up around +Y by theta corresponds to Ry(-theta) mapping body +Z to (-sin(theta), 0, cos(theta)).
        quat_aligned=torch.tensor([[math.cos(-theta / 2.0), 0.0, math.sin(-theta / 2.0), 0.0]])

        def make_env(hits, pos, quat):
            robot=SimpleNamespace(data=SimpleNamespace(root_link_pos_w=pos, root_link_quat_w=quat,
                                                       projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]])))
            sensor=SimpleNamespace(data=SimpleNamespace(hit_pos_w=hits))
            return SimpleNamespace(scene={'robot': robot, 'him_base_height_scan': sensor})

        flat_env=make_env(flat_hits, torch.tensor([[0.0, 0.0, 1.35]]), quat_flat)
        torch.testing.assert_close(
            rewards.base_normal_height_above_terrain_l2(flat_env, 0.30, 'him_base_height_scan'),
            rewards.base_height_above_terrain_l2(flat_env, 0.30, 'him_base_height_scan'),
        )
        self.assertLess(float(rewards.terrain_orientation_l2(flat_env, 'him_base_height_scan')[0]), 1e-6)

        slope_pos=torch.tensor([[0.0, 0.0, 0.30 / math.cos(theta)]])
        slope_horiz_env=make_env(slope_hits, slope_pos, quat_flat)
        slope_aligned_env=make_env(slope_hits, slope_pos, quat_aligned)
        self.assertLess(float(rewards.base_normal_height_above_terrain_l2(slope_aligned_env, 0.30, 'him_base_height_scan')[0]), 1e-6)
        self.assertLess(float(rewards.terrain_orientation_l2(slope_aligned_env, 'him_base_height_scan')[0]), 1e-6)
        torch.testing.assert_close(
            rewards.terrain_orientation_l2(slope_horiz_env, 'him_base_height_scan'),
            torch.tensor([math.sin(theta) ** 2]), rtol=1e-4, atol=1e-4,
        )

    def test_laplace_v6_terrain_aligned_and_round_trip(self):
        baseline=HIMloco_Go2_env_cfg(reward_profile='legacy')
        baseline_snap=configuration_snapshot(baseline)
        cfg=HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v6')
        self.assertEqual(cfg.rewards['track_linear_velocity'].func, rewards.track_planar_velocity_multiscale)
        self.assertEqual(cfg.rewards['track_linear_velocity'].weight, 2.2)
        self.assertEqual(cfg.rewards['track_linear_velocity'].params, {
            'command_name': 'twist', 'fine_std': 0.24, 'coarse_std': 1.0, 'fine_weight': 0.55,
        })
        self.assertEqual(cfg.rewards['track_angular_velocity'].func, rewards.track_yaw_velocity_laplace)
        self.assertEqual(cfg.rewards['track_angular_velocity'].weight, 1.22)
        self.assertEqual(cfg.rewards['track_angular_velocity'].params['std'], 0.28)
        self.assertEqual(cfg.rewards['terrain_progress'].weight, 0.35)
        self.assertEqual(cfg.rewards['is_terminated'].weight, -180.0)
        self.assertEqual(cfg.rewards['base_height_l2'].func, rewards.base_normal_height_above_terrain_l2)
        self.assertEqual(cfg.rewards['base_height_l2'].weight, -1.8)
        self.assertEqual(cfg.rewards['base_height_l2'].params['max_slope'], 0.85)
        self.assertEqual(cfg.rewards['body_orientation_l2'].func, rewards.terrain_orientation_l2)
        self.assertEqual(cfg.rewards['body_orientation_l2'].weight, -0.30)
        self.assertEqual(cfg.rewards['body_orientation_l2'].params['sensor_name'], 'him_base_height_scan')
        self.assertEqual(cfg.rewards['vertical_velocity_l2'].weight, -0.30)
        self.assertEqual(cfg.rewards['foot_clearance'].func, rewards.feet_min_terrain_clearance)
        self.assertEqual(cfg.rewards['foot_clearance'].weight, -0.09)
        self.assertEqual(cfg.rewards['foot_clearance'].params['target_height'], 0.10)
        snap=configuration_snapshot(cfg)
        apply_him_reward_profile(cfg, 'paper_stable_rest_laplace_v6')
        self.assertEqual(snap, configuration_snapshot(cfg))
        apply_him_reward_profile(cfg, 'legacy')
        self.assertEqual(baseline_snap, configuration_snapshot(cfg))
        enc=HIMEncoder(input_dim=47, history_length=20,
                       hidden_dims=SOURCE_ENCODER_HIDDEN_DIMS, predict_velocity=True)
        self.assertEqual(tuple(enc.mlp[0].weight.shape), (512, 940))

    def test_step_protected_terrain_frame_geometry(self):
        xs=torch.tensor([-0.15, 0.0, 0.15]).repeat(3)
        ys=torch.tensor([-0.15, 0.0, 0.15]).repeat_interleave(3)

        def make_env(hits, pos, quat):
            robot=SimpleNamespace(data=SimpleNamespace(
                root_link_pos_w=pos,
                root_link_quat_w=quat,
                projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]),
            ))
            sensor=SimpleNamespace(data=SimpleNamespace(hit_pos_w=hits))
            return SimpleNamespace(scene={'robot': robot, 'him_base_height_scan': sensor})

        flat_hits=torch.stack((xs, ys, torch.full_like(xs, 1.0)), dim=-1).unsqueeze(0)
        quat_flat=torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        flat_env=make_env(flat_hits, torch.tensor([[0.0, 0.0, 1.35]]), quat_flat)
        torch.testing.assert_close(
            rewards.base_step_protected_height_l2(flat_env, 0.30, 'him_base_height_scan'),
            rewards.base_height_above_terrain_l2(flat_env, 0.30, 'him_base_height_scan'),
        )
        self.assertLess(float(rewards.anisotropic_terrain_orientation_l2(flat_env, 'him_base_height_scan')[0]), 1e-6)

        # Rotate a 23.43 deg slope to yaw=pi/4 and check zero-cost pitch alignment along forward axis.
        theta=math.radians(23.43)
        slope=math.tan(theta)
        psi=math.pi / 4.0
        cos_p, sin_p=math.cos(psi), math.sin(psi)
        s_x, s_y=slope * cos_p, slope * sin_p
        slope_hits=torch.stack((xs, ys, s_x * xs + s_y * ys), dim=-1).unsqueeze(0)
        # q_z(psi) * q_y(-theta) aligns body +X up the slope normal.
        qz=torch.tensor([math.cos(psi / 2.0), 0.0, 0.0, math.sin(psi / 2.0)])
        qy=torch.tensor([math.cos(-theta / 2.0), 0.0, math.sin(-theta / 2.0), 0.0])
        w1, x1, y1, z1=qz
        w2, x2, y2, z2=qy
        quat_aligned=torch.tensor([[
            w1*w2 - x1*x2 - y1*y2 - z1*z2,
            w1*x2 + x1*w2 + y1*z2 - z1*y2,
            w1*y2 - x1*z2 + y1*w2 + z1*x2,
            w1*z2 + x1*y2 - y1*x2 + z1*w2,
        ]])
        aligned_env=make_env(slope_hits, torch.tensor([[0.0, 0.0, 0.30 / math.cos(theta)]]), quat_aligned)
        self.assertLess(float(rewards.anisotropic_terrain_orientation_l2(aligned_env, 'him_base_height_scan')[0]), 1e-5)
        self.assertLess(float(rewards.base_step_protected_height_l2(aligned_env, 0.30, 'him_base_height_scan')[0]), 1e-5)

        # Lateral 18 cm stair riser (step along world Y, robot facing +X): roll should be tightly damped/clamped and boost > 0.04m.
        riser_z=torch.where(ys > 0.05, torch.full_like(ys, 0.18), torch.zeros_like(ys))
        stair_hits=torch.stack((xs, ys, riser_z), dim=-1).unsqueeze(0)
        stair_env=make_env(stair_hits, torch.tensor([[0.0, 0.0, 0.36]]), quat_flat)
        _, normal_w, step_boost=rewards._step_protected_terrain_frame(stair_env, 'him_base_height_scan')
        self.assertGreater(float(step_boost[0]), 0.04)
        self.assertLessEqual(float(abs(normal_w[0, 1] / normal_w[0, 2])), 0.22 + 1e-5)

    def test_laplace_v7_step_protected_and_round_trip(self):
        baseline=HIMloco_Go2_env_cfg(reward_profile='legacy')
        baseline_snap=configuration_snapshot(baseline)
        cfg=HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v7')
        self.assertEqual(cfg.rewards['track_linear_velocity'].func, rewards.track_planar_velocity_multiscale)
        self.assertEqual(cfg.rewards['track_linear_velocity'].weight, 2.25)
        self.assertEqual(cfg.rewards['track_linear_velocity'].params, {
            'command_name': 'twist', 'fine_std': 0.22, 'coarse_std': 1.0, 'fine_weight': 0.58,
        })
        self.assertEqual(cfg.rewards['track_angular_velocity'].weight, 1.25)
        self.assertEqual(cfg.rewards['track_angular_velocity'].params['std'], 0.26)
        self.assertEqual(cfg.rewards['is_terminated'].weight, -200.0)
        self.assertEqual(cfg.rewards['base_height_l2'].func, rewards.base_step_protected_height_l2)
        self.assertEqual(cfg.rewards['base_height_l2'].weight, -2.0)
        self.assertEqual(cfg.rewards['base_height_l2'].params['step_max_boost'], 0.075)
        self.assertEqual(cfg.rewards['body_orientation_l2'].func, rewards.anisotropic_terrain_orientation_l2)
        self.assertEqual(cfg.rewards['body_orientation_l2'].weight, -0.32)
        self.assertEqual(cfg.rewards['foot_clearance'].params['target_height'], 0.11)
        snap=configuration_snapshot(cfg)
        apply_him_reward_profile(cfg, 'paper_stable_rest_laplace_v7')
        self.assertEqual(snap, configuration_snapshot(cfg))
        apply_him_reward_profile(cfg, 'legacy')
        self.assertEqual(baseline_snap, configuration_snapshot(cfg))

    def test_motion_gated_yaw_and_true_plane_protrusion(self):
        cmds=torch.tensor([
            [0.0, 0.0, 0.5],
            [0.25, 0.0, 0.0],
            [1.8, 0.0, 0.0],
            [1.8, 0.0, 0.0],
            [1.8, 0.0, 0.0],
        ])
        vels=torch.tensor([
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.8, 0.0, 0.0],
            [-0.4, 0.0, 0.0],
        ])
        angs=torch.tensor([
            [0.0, 0.0, 0.5],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ])
        env=self.environment(cmds, linear=vels, angular=angs)
        gated=rewards.track_yaw_velocity_motion_gated(
            env, std=0.26, command_name='twist', gate_min_speed=0.30, gate_full_speed=0.70, stall_yaw_floor=0.25,
        )
        base=rewards.track_yaw_velocity_laplace(env, std=0.26, command_name='twist')
        torch.testing.assert_close(gated[:2], base[:2])
        torch.testing.assert_close(gated[2], torch.tensor(0.25))
        torch.testing.assert_close(gated[3], torch.tensor(1.0))
        torch.testing.assert_close(gated[4], torch.tensor(0.25))

        xs=torch.arange(-0.25, 0.251, 0.05)
        ys=torch.arange(-0.20, 0.201, 0.05)
        gx, gy=torch.meshgrid(xs, ys, indexing='ij')
        gx_f, gy_f=gx.reshape(-1), gy.reshape(-1)
        # Smooth steep cross-slope z = 0.35*x + 0.48*y exceeds max_roll_slope=0.22 yet has zero true-plane protrusion.
        smooth_hits=torch.stack((gx_f, gy_f, 0.35 * gx_f + 0.48 * gy_f), dim=-1).unsqueeze(0)
        quat_flat=torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        def make_ray_env(hits):
            robot=SimpleNamespace(data=SimpleNamespace(
                root_link_pos_w=torch.tensor([[0.0, 0.0, 0.30]]),
                root_link_quat_w=quat_flat,
                projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]),
            ))
            sensor=SimpleNamespace(data=SimpleNamespace(hit_pos_w=hits))
            return SimpleNamespace(scene={'robot': robot, 'him_base_height_scan': sensor})
        _, _, smooth_boost=rewards._step_protected_terrain_frame(
            make_ray_env(smooth_hits), 'him_base_height_scan',
            max_pitch_slope=0.80, max_roll_slope=0.22, step_quantile=0.80, use_true_plane_protrusion=True,
        )
        self.assertEqual(float(smooth_boost[0]), 0.0)

        # Rear step riser at x <= -0.18 m triggers positive boost inside expanded (0.55, 0.45) footprint
        # (completely unseen by v7's [-0.15, +0.15] scan box).
        riser_z=torch.where(gx_f <= -0.18, torch.full_like(gx_f, 0.16), torch.zeros_like(gx_f))
        riser_hits=torch.stack((gx_f, gy_f, riser_z), dim=-1).unsqueeze(0)
        _, _, riser_boost=rewards._step_protected_terrain_frame(
            make_ray_env(riser_hits), 'him_base_height_scan',
            max_pitch_slope=0.80, max_roll_slope=0.55, roughness_roll_scale=0.025,
            step_deadzone=0.015, step_max_boost=0.085, step_quantile=0.80, use_true_plane_protrusion=True,
        )
        self.assertGreater(float(riser_boost[0]), 0.01)

    def test_laplace_v8_sensor_and_round_trip(self):
        v7_cfg=HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v7')
        v7_snap=configuration_snapshot(v7_cfg)
        legacy_snap=configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='legacy'))
        cfg=HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v8')
        scan=[s for s in cfg.scene.sensors if s.name == 'him_base_height_scan'][0]
        self.assertEqual(scan.pattern.size, (0.55, 0.45))
        self.assertEqual(cfg.rewards['track_linear_velocity'].weight, 2.35)
        self.assertEqual(cfg.rewards['track_angular_velocity'].func, rewards.track_yaw_velocity_motion_gated)
        self.assertEqual(cfg.rewards['track_angular_velocity'].weight, 1.28)
        self.assertEqual(cfg.rewards['terrain_progress'].weight, 0.50)
        self.assertEqual(cfg.rewards['is_terminated'].weight, -190.0)
        self.assertEqual(cfg.rewards['base_height_l2'].params['step_max_boost'], 0.085)
        self.assertEqual(cfg.rewards['base_height_l2'].params['step_quantile'], 0.80)
        self.assertIs(cfg.rewards['base_height_l2'].params['use_true_plane_protrusion'], True)
        self.assertEqual(cfg.rewards['body_orientation_l2'].params['max_roll_slope'], 0.55)
        snap=configuration_snapshot(cfg)
        apply_him_reward_profile(cfg, 'paper_stable_rest_laplace_v8')
        self.assertEqual(snap, configuration_snapshot(cfg))
        apply_him_reward_profile(cfg, 'paper_stable_rest_laplace_v7')
        self.assertEqual(v7_snap, configuration_snapshot(cfg))
        apply_him_reward_profile(cfg, 'legacy')
        self.assertEqual(legacy_snap, configuration_snapshot(cfg))

    def test_heading_coupled_stall_rewards_and_v9_round_trip(self):
        from mjlab.managers.reward_manager import RewardTermCfg
        from mjlab.managers.scene_entity_config import SceneEntityCfg

        def yaw_quat(psi):
            half = 0.5 * psi
            return torch.tensor([[math.cos(t), 0.0, 0.0, math.sin(t)] for t in half], dtype=torch.float32)

        cmds = torch.zeros(4, 3)
        quats = yaw_quat(torch.zeros(4))
        vels = torch.zeros(4, 3)
        angs = torch.zeros(4, 3)
        robot_data = SimpleNamespace(
            root_link_quat_w=quats,
            root_link_lin_vel_b=vels,
            root_link_ang_vel_b=angs,
        )
        env = SimpleNamespace(
            num_envs=4,
            device=torch.device('cpu'),
            command_manager=SimpleNamespace(get_command=lambda _: cmds),
            scene={'robot': SimpleNamespace(data=robot_data)},
        )
        coupled = rewards.track_planar_velocity_heading_coupled(
            RewardTermCfg(func=rewards.track_planar_velocity_heading_coupled, weight=2.40,
                          params={'asset_cfg': SceneEntityCfg('robot')}),
            env,
        )
        prog = rewards.heading_locked_terrain_progress(
            RewardTermCfg(func=rewards.heading_locked_terrain_progress, weight=0.42,
                          params={'asset_cfg': SceneEntityCfg('robot')}),
            env,
        )
        stall = rewards.planar_stall_penalty(
            RewardTermCfg(func=rewards.planar_stall_penalty, weight=-1.05,
                          params={'asset_cfg': SceneEntityCfg('robot')}),
            env,
        )

        # Initialize anchor at standing settle yaw = 0, then verify:
        # 0: flat low speed 0.30 m/s -> gate=1, stall=0
        # 1: 25 deg rough-terrain yaw bump (< 0.45 / 0.55 rad deadzones) -> gate=1, full progress, stall=0
        # 2: combined cheat cmd=(1.7, 0, -1.9), actual=(1.7, 0, 0) -> g_yaw=0.15
        # 3: 180 deg U-turn downhill cheat cmd=(1.5, 0, 0), actual=(1.5, 0, 0), yaw=pi -> g_head=0.10, prog=0, stall=1
        cmds.zero_()
        coupled(env, 0.21, 1.10, 0.56, 'twist')
        prog(env, 'twist')
        stall(env, 'twist')

        cmds[:] = torch.tensor([
            [0.30, 0.0, 0.0],
            [1.50, 0.0, 0.0],
            [1.70, 0.0, -1.90],
            [1.50, 0.0, 0.0],
        ])
        robot_data.root_link_quat_w = yaw_quat(torch.tensor([0.0, math.radians(25.0), 0.0, math.pi]))
        vels[:] = torch.tensor([
            [0.30, 0.0, 0.0],
            [1.50, 0.0, 0.0],
            [1.70, 0.0, 0.0],
            [1.50, 0.0, 0.0],
        ])
        angs.zero_()

        c_vals = coupled(env, 0.21, 1.10, 0.56, 'twist')
        p_vals = prog(env, 'twist')
        s_vals = stall(env, 'twist')
        torch.testing.assert_close(c_vals[:2], torch.ones(2))
        torch.testing.assert_close(c_vals[2], torch.tensor(0.15), atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(c_vals[3], torch.tensor(0.10), atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(p_vals[1], torch.tensor(1.50))
        torch.testing.assert_close(p_vals[2], torch.tensor(1.70 * 0.15), atol=1e-4, rtol=1e-4)
        self.assertEqual(float(p_vals[3]), 0.0)
        self.assertEqual(float(s_vals[0]), 0.0)
        self.assertEqual(float(s_vals[1]), 0.0)
        torch.testing.assert_close(s_vals[3], torch.tensor(1.0))

        # Partial reset re-anchors only env 3 without affecting envs 0..2.
        coupled.reset(torch.tensor([3]))
        prog.reset(torch.tensor([3]))
        stall.reset(torch.tensor([3]))
        c_after = coupled(env, 0.21, 1.10, 0.56, 'twist')
        p_after = prog(env, 'twist')
        s_after = stall(env, 'twist')
        torch.testing.assert_close(c_after[:3], c_vals[:3])
        torch.testing.assert_close(c_after[3], torch.tensor(1.0))
        torch.testing.assert_close(p_after[3], torch.tensor(1.50))
        self.assertEqual(float(s_after[3]), 0.0)

        # Full round-trip v9 -> v8 -> v7 -> legacy.
        v8_snap=configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v8'))
        v7_snap=configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v7'))
        legacy_snap=configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='legacy'))
        cfg=HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v9')
        scan=[s for s in cfg.scene.sensors if s.name == 'him_base_height_scan'][0]
        self.assertEqual(scan.pattern.size, (0.625, 0.50))
        self.assertEqual(scan.pattern.resolution, 0.0625)
        self.assertEqual(cfg.rewards['track_linear_velocity'].func, rewards.track_planar_velocity_heading_coupled)
        self.assertEqual(cfg.rewards['track_angular_velocity'].func, rewards.track_yaw_velocity_laplace)
        self.assertEqual(cfg.rewards['track_angular_velocity'].weight, 1.42)
        self.assertEqual(cfg.rewards['terrain_progress'].func, rewards.heading_locked_terrain_progress)
        self.assertEqual(cfg.rewards['planar_stall_penalty'].func, rewards.planar_stall_penalty)
        self.assertEqual(cfg.rewards['planar_stall_penalty'].weight, -1.05)
        self.assertEqual(cfg.rewards['base_height_l2'].params['step_quantile'], 0.90)
        self.assertEqual(cfg.rewards['base_height_l2'].params['step_max_boost'], 0.095)
        snap=configuration_snapshot(cfg)
        apply_him_reward_profile(cfg, 'paper_stable_rest_laplace_v9')
        self.assertEqual(snap, configuration_snapshot(cfg))
        apply_him_reward_profile(cfg, 'paper_stable_rest_laplace_v8')
        self.assertEqual(v8_snap, configuration_snapshot(cfg))
        apply_him_reward_profile(cfg, 'paper_stable_rest_laplace_v7')
        self.assertEqual(v7_snap, configuration_snapshot(cfg))
        apply_him_reward_profile(cfg, 'legacy')
        self.assertEqual(legacy_snap, configuration_snapshot(cfg))

    def test_v10_anchor_gated_yaw_bridged_linear_step_foot_and_round_trip(self):
        from mjlab.managers.reward_manager import RewardTermCfg
        from mjlab.managers.scene_entity_config import SceneEntityCfg

        def yaw_quat(psi):
            half = 0.5 * psi
            return torch.tensor([[math.cos(t), 0.0, 0.0, math.sin(t)] for t in half], dtype=torch.float32)

        cmds = torch.zeros(5, 3)
        vels = torch.zeros(5, 3)
        angs = torch.zeros(5, 3)
        robot_data = SimpleNamespace(
            root_link_quat_w=yaw_quat(torch.zeros(5)),
            root_link_lin_vel_b=vels,
            root_link_ang_vel_b=angs,
            root_link_pos_w=torch.tensor([[0.0, 0.0, 0.30]] * 5),
            projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]] * 5),
            site_lin_vel_w=torch.ones(5, 4, 3),
        )
        foot_heights = torch.full((5, 4), 0.11)
        foot_sensor = SimpleNamespace(data=SimpleNamespace(heights=foot_heights))

        # Mock isinstance check cleanly via TerrainHeightSensor subclass not needed if we use real sensor or keep standalone
        env = SimpleNamespace(
            num_envs=5,
            device=torch.device('cpu'),
            command_manager=SimpleNamespace(get_command=lambda _: cmds),
            scene={'robot': SimpleNamespace(data=robot_data), 'foot_height_scan': foot_sensor},
        )
        yaw_term = rewards.track_yaw_velocity_anchor_gated(
            RewardTermCfg(func=rewards.track_yaw_velocity_anchor_gated, weight=1.18,
                          params={'asset_cfg': SceneEntityCfg('robot')}),
            env,
        )
        lin_term = rewards.track_planar_velocity_heading_coupled(
            RewardTermCfg(func=rewards.track_planar_velocity_heading_coupled, weight=2.75,
                          params={'asset_cfg': SceneEntityCfg('robot')}),
            env,
        )
        # Initialize anchor at zero command
        yaw_term(env, 0.26, 'twist')
        lin_term(env, 0.18, 1.20, 0.42, 'twist', mid_std=0.48, mid_weight=0.36, zero_yaw_rate_deadzone=0.45)

        # 0: low speed 0.25 -> yaw gate = 1.0
        # 1: pure yaw -> yaw gate = 1.0
        # 2: high speed stall (cmd=1.5, v=0, wz=0) -> yaw gate = 0.25
        # 3: 180 deg U-turn cheat (cmd=1.5, v=1.5, yaw=pi, wz=0) -> yaw gate = 0.25
        # 4: passive 0.35 rad/s yaw bump at cmd=(1.5,0,0) with v=(1.5,0,0) -> zero_yaw_rate_deadzone=0.45 keeps g_yaw=1.0
        cmds[:] = torch.tensor([
            [0.25, 0.0, 0.0],
            [0.0, 0.0, 0.8],
            [1.50, 0.0, 0.0],
            [1.50, 0.0, 0.0],
            [1.50, 0.0, 0.0],
        ])
        robot_data.root_link_quat_w = yaw_quat(torch.tensor([0.0, 0.0, 0.0, math.pi, 0.0]))
        vels[:] = torch.tensor([
            [0.25, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.50, 0.0, 0.0],
            [1.50, 0.0, 0.0],
        ])
        angs[:] = torch.tensor([
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.8],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.35],
        ])
        y_vals = yaw_term(env, 0.26, 'twist')
        l_vals = lin_term(env, 0.18, 1.20, 0.42, 'twist', mid_std=0.48, mid_weight=0.36, zero_yaw_rate_deadzone=0.45)
        torch.testing.assert_close(y_vals[:2], torch.ones(2))
        torch.testing.assert_close(y_vals[2], torch.tensor(0.25))
        torch.testing.assert_close(y_vals[3], torch.tensor(0.25))
        torch.testing.assert_close(y_vals[4], torch.tensor(math.exp(-0.35 / 0.26)))
        torch.testing.assert_close(l_vals[4], torch.tensor(1.0))

        # Verify zero_yaw_rate_deadzone still crushes combined yaw-ignore cheat (cmd_yaw=-1.9, wz=0) to g_yaw=0.15
        cmds[4] = torch.tensor([1.70, 0.0, -1.90])
        vels[4] = torch.tensor([1.70, 0.0, 0.0])
        angs[4] = torch.tensor([0.0, 0.0, 0.0])
        l_comb = lin_term(env, 0.18, 1.20, 0.42, 'twist', mid_std=0.48, mid_weight=0.36, zero_yaw_rate_deadzone=0.45)
        torch.testing.assert_close(l_comb[4], torch.tensor(0.15), atol=1e-4, rtol=1e-4)

        # Verify feet_step_adaptive_min_clearance raises swing height requirement on step riser vs flat
        from mjlab.sensor import TerrainHeightSensor
        class FakeTerrainSensor(TerrainHeightSensor):
            def __init__(self, heights):
                self._data = SimpleNamespace(heights=heights)
            @property
            def data(self):
                return self._data
        xs = torch.arange(-0.3125, 0.3126, 0.0625)
        ys = torch.arange(-0.25, 0.251, 0.0625)
        gx, gy = torch.meshgrid(xs, ys, indexing='ij')
        gx_f, gy_f = gx.reshape(-1), gy.reshape(-1)
        flat_hits = torch.stack((gx_f, gy_f, torch.zeros_like(gx_f)), dim=-1)
        riser_hits = torch.stack((gx_f, gy_f, torch.where(gx_f >= 0.12, torch.full_like(gx_f, 0.16), torch.zeros_like(gx_f))), dim=-1)
        step_env = SimpleNamespace(
            scene={
                'robot': SimpleNamespace(data=SimpleNamespace(
                    root_link_pos_w=torch.tensor([[0.0, 0.0, 0.30], [0.0, 0.0, 0.30]]),
                    root_link_quat_w=yaw_quat(torch.zeros(2)),
                    site_lin_vel_w=torch.tensor([[[1.0, 0.0, 0.0]] * 4, [[1.0, 0.0, 0.0]] * 4]),
                )),
                'foot_height_scan': FakeTerrainSensor(torch.full((2, 4), 0.11)),
                'him_base_height_scan': SimpleNamespace(data=SimpleNamespace(hit_pos_w=torch.stack((flat_hits, riser_hits), dim=0))),
            },
            command_manager=SimpleNamespace(get_command=lambda _: torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])),
        )
        foot_cost = rewards.feet_step_adaptive_min_clearance(
            step_env, 0.102, 'foot_height_scan',
            asset_cfg=SceneEntityCfg('robot', site_ids=slice(None)),
        )
        self.assertEqual(float(foot_cost[0]), 0.0)
        self.assertGreater(float(foot_cost[1]), 0.04)

        # Full round-trip v10 -> v9 -> v8 -> v7 -> legacy.
        v9_snap=configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v9'))
        v8_snap=configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v8'))
        v7_snap=configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v7'))
        legacy_snap=configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='legacy'))
        cfg=HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v10')
        self.assertEqual(cfg.rewards['track_linear_velocity'].weight, 2.75)
        self.assertEqual(cfg.rewards['track_linear_velocity'].params['mid_std'], 0.48)
        self.assertEqual(cfg.rewards['track_linear_velocity'].params['zero_yaw_rate_deadzone'], 0.45)
        self.assertEqual(cfg.rewards['track_angular_velocity'].func, rewards.track_yaw_velocity_anchor_gated)
        self.assertEqual(cfg.rewards['track_angular_velocity'].weight, 1.18)
        self.assertEqual(cfg.rewards['foot_clearance'].func, rewards.feet_step_adaptive_min_clearance)
        snap=configuration_snapshot(cfg)
        apply_him_reward_profile(cfg, 'paper_stable_rest_laplace_v10')
        self.assertEqual(snap, configuration_snapshot(cfg))
        apply_him_reward_profile(cfg, 'paper_stable_rest_laplace_v9')
        self.assertEqual(v9_snap, configuration_snapshot(cfg))
        apply_him_reward_profile(cfg, 'paper_stable_rest_laplace_v8')
        self.assertEqual(v8_snap, configuration_snapshot(cfg))
        apply_him_reward_profile(cfg, 'paper_stable_rest_laplace_v7')
        self.assertEqual(v7_snap, configuration_snapshot(cfg))
        apply_him_reward_profile(cfg, 'legacy')
        self.assertEqual(legacy_snap, configuration_snapshot(cfg))

    def test_v11_high_speed_gates_step_gain_nonfoot_touch_damped_stand_and_round_trip(self):
        from mjlab.managers.reward_manager import RewardTermCfg
        from mjlab.managers.scene_entity_config import SceneEntityCfg
        from mjlab.sensor import TerrainHeightSensor

        def yaw_quat(psi):
            half = 0.5 * psi
            return torch.tensor([[math.cos(t), 0.0, 0.0, math.sin(t)] for t in half], dtype=torch.float32)

        cmds = torch.zeros(4, 3)
        vels = torch.zeros(4, 3)
        angs = torch.zeros(4, 3)
        default_q = torch.zeros(4, 12)
        joint_q = torch.zeros(4, 12)
        joint_qd = torch.zeros(4, 12)
        contact_time = torch.ones(4, 4)
        nonfoot_hist = torch.zeros(4, 12, 4, 3)
        robot_data = SimpleNamespace(
            root_link_quat_w=yaw_quat(torch.zeros(4)),
            root_link_lin_vel_b=vels,
            root_link_ang_vel_b=angs,
            root_link_pos_w=torch.tensor([[0.0, 0.0, 0.30]] * 4),
            projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]] * 4),
            default_joint_pos=default_q,
            joint_pos=joint_q,
            joint_vel=joint_qd,
        )
        env = SimpleNamespace(
            num_envs=4,
            device=torch.device('cpu'),
            command_manager=SimpleNamespace(get_command=lambda _: cmds),
            scene={
                'robot': SimpleNamespace(data=robot_data),
                'feet_ground_contact': SimpleNamespace(data=SimpleNamespace(current_contact_time=contact_time, found=None)),
                'nonfoot_ground_touch': SimpleNamespace(data=SimpleNamespace(force_history=nonfoot_hist, force=None, found=None)),
            },
        )
        yaw_term = rewards.track_yaw_velocity_anchor_gated(
            RewardTermCfg(func=rewards.track_yaw_velocity_anchor_gated, weight=1.28,
                          params={'asset_cfg': SceneEntityCfg('robot')}),
            env,
        )
        lin_term = rewards.track_planar_velocity_heading_coupled(
            RewardTermCfg(func=rewards.track_planar_velocity_heading_coupled, weight=2.80,
                          params={'asset_cfg': SceneEntityCfg('robot')}),
            env,
        )
        stall_term = rewards.planar_stall_penalty(
            RewardTermCfg(func=rewards.planar_stall_penalty, weight=-0.75,
                          params={'asset_cfg': SceneEntityCfg('robot')}),
            env,
        )
        # Initialize heading anchors at zero command.
        yaw_term(env, 0.24, 'twist')
        lin_term(env, 0.17, 1.25, 0.44, 'twist', mid_std=0.48, mid_weight=0.34, zero_yaw_rate_deadzone=0.45, yaw_cmd_rate_gain=0.16)
        stall_term(env, 'twist', target_speed_cap=1.50, target_speed_frac=0.72)

        # 0: high-speed cmd=(1.8,0,0), stalling at 0.70 m/s -> under v11 gates (cap 1.50, full 1.65) still penalized!
        # 1: high-speed cmd=(1.8,0,0), actual=(1.50,0,0) -> gates satisfied (yaw gate=1.0, stall=0.0)
        # 2: combined cmd=(1.8,0,-1.8), actual=(1.8,0,-1.35) -> yaw_err=0.45 <= 0.26 + 0.16*1.8 = 0.548 -> g_yaw=1.0
        # 3: combined cheat cmd=(1.8,0,-1.8), actual=(1.8,0,0) -> g_yaw=min_yaw_gate=0.20
        cmds[:] = torch.tensor([
            [1.80, 0.0, 0.0],
            [1.80, 0.0, 0.0],
            [1.80, 0.0, -1.80],
            [1.80, 0.0, -1.80],
        ])
        vels[:] = torch.tensor([
            [0.70, 0.0, 0.0],
            [1.50, 0.0, 0.0],
            [1.80, 0.0, 0.0],
            [1.80, 0.0, 0.0],
        ])
        angs[:] = torch.tensor([
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, -1.35],
            [0.0, 0.0, 0.0],
        ])
        y_vals = yaw_term(env, 0.24, 'twist', gate_full_speed=1.65, gate_speed_frac=0.78, stall_yaw_floor=0.22)
        s_vals = stall_term(env, 'twist', full_cmd_speed=0.80, target_speed_cap=1.50, target_speed_frac=0.72)
        l_vals = lin_term(
            env, 0.17, 1.25, 0.44, 'twist',
            mid_std=0.48, mid_weight=0.34,
            yaw_err_deadzone=0.26, zero_yaw_rate_deadzone=0.45, yaw_cmd_rate_gain=0.16,
            yaw_err_scale=0.55, min_yaw_gate=0.20,
        )
        self.assertLess(float(y_vals[0]), 0.65)
        self.assertGreater(float(s_vals[0]), 0.20)
        torch.testing.assert_close(y_vals[1], torch.tensor(1.0))
        self.assertEqual(float(s_vals[1]), 0.0)
        torch.testing.assert_close(l_vals[2], torch.tensor(1.0))
        expected_l3 = 0.20 + 0.80 * math.exp(-((1.80 - (0.26 + 0.16 * 1.80)) / 0.55) ** 2)
        torch.testing.assert_close(l_vals[3], torch.tensor(expected_l3), atol=1e-4, rtol=1e-4)

        # Verify stand_still_damped_contact_on_zero_command & nonfoot_terrain_touch_cost.
        cmds[:] = torch.tensor([
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.3, 0.0, 0.0],
        ])
        joint_qd[1, :] = 1.0
        contact_time[2, 3] = 0.0
        stand_costs = rewards.stand_still_damped_contact_on_zero_command(
            env, 'twist', vel_weight=0.08, air_weight=0.80,
            asset_cfg=SceneEntityCfg('robot', joint_ids=slice(None)),
        )
        self.assertEqual(float(stand_costs[0]), 0.0)
        torch.testing.assert_close(stand_costs[1], torch.tensor(12.0 * 0.08))
        torch.testing.assert_close(stand_costs[2], torch.tensor(0.80))
        self.assertEqual(float(stand_costs[3]), 0.0)

        nonfoot_hist[0, 0, :, 2] = 0.5
        nonfoot_hist[1, 0, :, 2] = 31.0
        touch_costs = rewards.nonfoot_terrain_touch_cost(env, 'nonfoot_ground_touch', force_threshold=1.0, force_scale=15.0)
        self.assertEqual(float(touch_costs[0]), 0.0)
        torch.testing.assert_close(touch_costs[1], torch.tensor(math.tanh(2.0)), atol=1e-5, rtol=1e-5)

        # Verify step_boost_gain=1.85 amplifies riser step_boost while flat remains 0.
        class FakeTerrainSensor(TerrainHeightSensor):
            def __init__(self, heights):
                self._data = SimpleNamespace(heights=heights)
            @property
            def data(self):
                return self._data
        xs = torch.arange(-0.3125, 0.3126, 0.0625)
        ys = torch.arange(-0.25, 0.251, 0.0625)
        gx, gy = torch.meshgrid(xs, ys, indexing='ij')
        gx_f, gy_f = gx.reshape(-1), gy.reshape(-1)
        flat_hits = torch.stack((gx_f, gy_f, torch.zeros_like(gx_f)), dim=-1)
        riser_hits = torch.stack((gx_f, gy_f, torch.where(gx_f >= 0.12, torch.full_like(gx_f, 0.12), torch.zeros_like(gx_f))), dim=-1)
        step_env = SimpleNamespace(
            scene={
                'robot': SimpleNamespace(data=SimpleNamespace(
                    root_link_pos_w=torch.tensor([[0.0, 0.0, 0.30], [0.0, 0.0, 0.30]]),
                    root_link_quat_w=yaw_quat(torch.zeros(2)),
                    site_lin_vel_w=torch.tensor([[[1.0, 0.0, 0.0]] * 4, [[1.0, 0.0, 0.0]] * 4]),
                )),
                'foot_height_scan': FakeTerrainSensor(torch.full((2, 4), 0.11)),
                'him_base_height_scan': SimpleNamespace(data=SimpleNamespace(hit_pos_w=torch.stack((flat_hits, riser_hits), dim=0))),
            },
            command_manager=SimpleNamespace(get_command=lambda _: torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])),
        )
        foot_g1 = rewards.feet_step_adaptive_min_clearance(
            step_env, 0.106, 'foot_height_scan', step_clearance_gain=0.95, step_deadzone=0.015, step_boost_gain=1.0,
            asset_cfg=SceneEntityCfg('robot', site_ids=slice(None)),
        )
        foot_g185 = rewards.feet_step_adaptive_min_clearance(
            step_env, 0.106, 'foot_height_scan', step_clearance_gain=0.95, step_deadzone=0.015, step_boost_gain=1.85,
            asset_cfg=SceneEntityCfg('robot', site_ids=slice(None)),
        )
        self.assertEqual(float(foot_g185[0]), 0.0)
        self.assertGreater(float(foot_g185[1]), float(foot_g1[1]) + 0.02)

        # Full round-trip v11 -> v10 -> v9 -> v8 -> v7 -> legacy.
        v10_snap=configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v10'))
        v9_snap=configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v9'))
        v8_snap=configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v8'))
        v7_snap=configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v7'))
        legacy_snap=configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='legacy'))
        cfg=HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v11')
        self.assertEqual(cfg.rewards['track_linear_velocity'].weight, 2.80)
        self.assertEqual(cfg.rewards['track_linear_velocity'].params['yaw_cmd_rate_gain'], 0.16)
        self.assertEqual(cfg.rewards['track_angular_velocity'].params['gate_full_speed'], 1.65)
        self.assertEqual(cfg.rewards['stand_still'].func, rewards.stand_still_damped_contact_on_zero_command)
        self.assertEqual(cfg.rewards['base_height_l2'].params['step_boost_gain'], 1.85)
        self.assertEqual(cfg.rewards['nonfoot_terrain_touch'].func, rewards.nonfoot_terrain_touch_cost)
        self.assertEqual(cfg.rewards['nonfoot_terrain_touch'].weight, -0.45)
        snap=configuration_snapshot(cfg)
        apply_him_reward_profile(cfg, 'paper_stable_rest_laplace_v11')
        self.assertEqual(snap, configuration_snapshot(cfg))
        apply_him_reward_profile(cfg, 'paper_stable_rest_laplace_v10')
        self.assertEqual(v10_snap, configuration_snapshot(cfg))
        apply_him_reward_profile(cfg, 'paper_stable_rest_laplace_v9')
        self.assertEqual(v9_snap, configuration_snapshot(cfg))
        apply_him_reward_profile(cfg, 'paper_stable_rest_laplace_v8')
        self.assertEqual(v8_snap, configuration_snapshot(cfg))
        apply_him_reward_profile(cfg, 'paper_stable_rest_laplace_v7')
        self.assertEqual(v7_snap, configuration_snapshot(cfg))
        apply_him_reward_profile(cfg, 'legacy')
        self.assertEqual(legacy_snap, configuration_snapshot(cfg))

    def test_v12_settled_stand_anti_slip_step_boost_revert_and_round_trip(self):
        from mjlab.managers.scene_entity_config import SceneEntityCfg

        cmds = torch.tensor([
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.3, 0.0, 0.0],
        ])
        ep_len = torch.tensor([10, 25, 25], dtype=torch.long)
        joint_q = torch.tensor([[0.1] * 12, [0.1] * 12, [0.1] * 12])
        default_q = torch.zeros(3, 12)
        joint_qd = torch.ones(3, 12) * 0.5
        contact_time = torch.zeros(3, 4)  # All 4 feet in mid-air.
        env = SimpleNamespace(
            step_dt=0.02,
            episode_length_buf=ep_len,
            command_manager=SimpleNamespace(get_command=lambda _: cmds),
            scene={
                'robot': SimpleNamespace(data=SimpleNamespace(
                    default_joint_pos=default_q,
                    joint_pos=joint_q,
                    joint_vel=joint_qd,
                )),
                'feet_ground_contact': SimpleNamespace(data=SimpleNamespace(current_contact_time=contact_time, found=None)),
            },
        )
        costs = rewards.stand_still_damped_contact_on_zero_command(
            env, 'twist', vel_weight=0.05, air_weight=0.35, min_episode_time=0.5,
            asset_cfg=SceneEntityCfg('robot', joint_ids=slice(None)),
        )
        pos_only = 12.0 * (0.1 ** 2)
        damped_air = 0.05 * 12.0 * (0.5 ** 2) + 0.35 * 4.0
        # t = 10 * 0.02 = 0.20s < 0.5s -> only pos_cost applies (zero drop-reset air/vel tax).
        torch.testing.assert_close(costs[0], torch.tensor(pos_only))
        # t = 25 * 0.02 = 0.50s >= 0.5s -> full damped + contact penalty active.
        torch.testing.assert_close(costs[1], torch.tensor(pos_only + damped_air))
        # Non-zero command -> 0.0.
        self.assertEqual(float(costs[2]), 0.0)
        for bad in (-0.1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                rewards.stand_still_damped_contact_on_zero_command(
                    env, 'twist', min_episode_time=bad,
                    asset_cfg=SceneEntityCfg('robot', joint_ids=slice(None)),
                )

        # Also verify min_episode_time=1.6 preparation isolation (step=75 -> 1.50s zero extra tax; step=81 -> 1.62s active).
        ep_len_16 = torch.tensor([75, 81, 81], dtype=torch.long)
        env_16 = SimpleNamespace(
            step_dt=0.02,
            episode_length_buf=ep_len_16,
            command_manager=env.command_manager,
            scene=env.scene,
        )
        costs_16 = rewards.stand_still_damped_contact_on_zero_command(
            env_16, 'twist', vel_weight=0.04, air_weight=0.30, min_episode_time=1.6,
            asset_cfg=SceneEntityCfg('robot', joint_ids=slice(None)),
        )
        damped_air_16 = 0.04 * 12.0 * (0.5 ** 2) + 0.30 * 4.0
        torch.testing.assert_close(costs_16[0], torch.tensor(pos_only))
        torch.testing.assert_close(costs_16[1], torch.tensor(pos_only + damped_air_16))
        self.assertEqual(float(costs_16[2]), 0.0)

        # Full round-trip v15 -> v14 -> v13 -> v12 -> v11 -> v10 -> v9 -> v8 -> v7 -> legacy.
        v14_snap=configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v14'))
        v13_snap=configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v13'))
        v12_snap=configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v12'))
        v11_snap=configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v11'))
        v10_snap=configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v10'))
        v9_snap=configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v9'))
        v8_snap=configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v8'))
        v7_snap=configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v7'))
        legacy_snap=configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='legacy'))
        cfg_v15=HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v15')
        self.assertEqual(cfg_v15.rewards['track_linear_velocity'].weight, 2.90)
        self.assertEqual(cfg_v15.rewards['track_linear_velocity'].params['fine_std'], 0.15)
        self.assertEqual(cfg_v15.rewards['track_linear_velocity'].params['mid_std'], 0.42)
        self.assertEqual(cfg_v15.rewards['track_linear_velocity'].params['coarse_std'], 1.15)
        self.assertEqual(cfg_v15.rewards['track_linear_velocity'].params['fine_weight'], 0.44)
        self.assertEqual(cfg_v15.rewards['track_linear_velocity'].params['mid_weight'], 0.34)
        self.assertEqual(cfg_v15.rewards['track_linear_velocity'].params['zero_yaw_rate_deadzone'], 0.28)
        self.assertEqual(cfg_v15.rewards['track_linear_velocity'].params['heading_deadzone'], 0.35)
        self.assertEqual(cfg_v15.rewards['track_angular_velocity'].weight, 1.22)
        self.assertEqual(cfg_v15.rewards['track_angular_velocity'].params['std'], 0.24)
        self.assertEqual(cfg_v15.rewards['track_angular_velocity'].params['gate_ramp_speed'], 0.70)
        self.assertEqual(cfg_v15.rewards['track_angular_velocity'].params['gate_full_speed'], 1.15)
        self.assertEqual(cfg_v15.rewards['track_angular_velocity'].params['gate_speed_frac'], 0.70)
        self.assertEqual(cfg_v15.rewards['track_angular_velocity'].params['heading_deadzone'], 0.35)
        self.assertEqual(cfg_v15.rewards['terrain_progress'].weight, 0.54)
        self.assertEqual(cfg_v15.rewards['terrain_progress'].params['zero_yaw_rate_deadzone'], 0.28)
        self.assertEqual(cfg_v15.rewards['terrain_progress'].params['heading_deadzone'], 0.35)
        self.assertEqual(cfg_v15.rewards['planar_stall_penalty'].weight, -0.58)
        self.assertEqual(cfg_v15.rewards['planar_stall_penalty'].params['target_speed_cap'], 1.10)
        self.assertEqual(cfg_v15.rewards['planar_stall_penalty'].params['target_speed_frac'], 0.62)
        self.assertEqual(cfg_v15.rewards['planar_stall_penalty'].params['heading_deadzone'], 0.35)
        self.assertEqual(cfg_v15.rewards['base_height_l2'].weight, -2.2)
        self.assertEqual(cfg_v15.rewards['base_height_l2'].params['step_quantile'], 0.96)
        self.assertEqual(cfg_v15.rewards['base_height_l2'].params['step_boost_gain'], 1.15)
        self.assertEqual(cfg_v15.rewards['base_height_l2'].params['step_max_boost'], 0.120)
        self.assertEqual(cfg_v15.rewards['base_height_l2'].params['roughness_roll_scale'], 0.065)
        self.assertEqual(cfg_v15.rewards['base_height_l2'].params['max_roll_slope'], 0.58)
        self.assertEqual(cfg_v15.rewards['foot_clearance'].weight, -0.11)
        self.assertEqual(cfg_v15.rewards['foot_clearance'].params['target_height'], 0.106)
        self.assertEqual(cfg_v15.rewards['foot_clearance'].params['step_clearance_gain'], 0.88)
        self.assertEqual(cfg_v15.rewards['foot_clearance'].params['step_quantile'], 0.96)
        self.assertEqual(cfg_v15.rewards['foot_clearance'].params['step_boost_gain'], 1.15)
        self.assertEqual(cfg_v15.rewards['foot_clearance'].params['step_max_boost'], 0.120)
        self.assertEqual(cfg_v15.rewards['foot_slip'].weight, -0.08)
        self.assertEqual(cfg_v15.rewards['action_rate_l2'].weight, -0.012)
        self.assertEqual(cfg_v15.rewards['smoothness_l2'].weight, -0.006)
        self.assertEqual(cfg_v15.rewards['stand_still'].params['min_episode_time'], 1.6)
        self.assertEqual(cfg_v15.rewards['is_terminated'].weight, -225.0)
        self.assertNotIn('nonfoot_terrain_touch', cfg_v15.rewards)
        scan_v15 = next(s for s in cfg_v15.scene.sensors if s.name == 'him_base_height_scan')
        self.assertEqual(scan_v15.pattern.size, (0.75, 0.625))
        self.assertEqual(scan_v15.pattern.resolution, 0.0625)
        snap_v15=configuration_snapshot(cfg_v15)
        apply_him_reward_profile(cfg_v15, 'paper_stable_rest_laplace_v15')
        self.assertEqual(snap_v15, configuration_snapshot(cfg_v15))
        apply_him_reward_profile(cfg_v15, 'paper_stable_rest_laplace_v14')
        self.assertEqual(v14_snap, configuration_snapshot(cfg_v15))
        apply_him_reward_profile(cfg_v15, 'legacy')
        self.assertNotIn('gate_ramp_speed', cfg_v15.rewards['track_angular_velocity'].params)
        self.assertEqual(legacy_snap, configuration_snapshot(cfg_v15))

        # Decoupled gate_ramp_speed preserves r1 alpha=1.0 while lifting high-speed v_ref cap.
        gate_term = object.__new__(rewards.track_yaw_velocity_anchor_gated)
        gate_term.asset_cfg = rewards._DEFAULT_ASSET_CFG
        gate_term.anchor_yaw = torch.zeros(3)
        gate_term.anchor_initialized = torch.ones(3, dtype=torch.bool)
        gate_robot = SimpleNamespace(data=SimpleNamespace(
            root_link_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 3),
            root_link_lin_vel_b=torch.tensor([[0.60, 0.0, 0.0], [0.0, 0.0, 0.0], [0.70, 0.0, 0.0]]),
            root_link_ang_vel_b=torch.tensor([[0.0, 0.0, 1.0]] * 3),
        ))
        gate_cmds = torch.tensor([[0.70, 0.0, 1.0], [0.70, 0.0, 1.0], [1.80, 0.0, 1.0]])
        gate_env = SimpleNamespace(
            scene={'robot': gate_robot},
            command_manager=SimpleNamespace(get_command=lambda _: gate_cmds),
        )
        rew_decoupled = gate_term(
            gate_env, std=0.24, command_name='twist',
            gate_min_speed=0.30, gate_full_speed=1.15, gate_speed_frac=0.70,
            stall_yaw_floor=0.25, gate_ramp_speed=0.70,
        )
        # Row 0 (cmd=0.70, vel=0.60 >= 0.70*0.70=0.49): fulfill=1.0 -> full yaw reward 1.0
        # Row 1 (cmd=0.70, vel=0.0): alpha=1.0 because gate_ramp_speed=0.70 -> stall floor 0.25
        # Row 2 (cmd=1.80, vel=0.70): v_ref=min(1.15, 0.7*1.8=1.26)=1.15 -> fulfill=0.70/1.15 < 1 -> gated < 1.0
        torch.testing.assert_close(rew_decoupled[0], torch.tensor(1.0))
        torch.testing.assert_close(rew_decoupled[1], torch.tensor(0.25))
        torch.testing.assert_close(rew_decoupled[2], torch.tensor(0.25 + 0.75 * (0.70 / 1.15)))
        with self.assertRaises(ValueError):
            gate_term(gate_env, std=0.24, command_name='twist', gate_min_speed=0.30, gate_full_speed=1.15, gate_ramp_speed=0.30)
        cfg_v14=HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v14')
        self.assertEqual(cfg_v14.rewards['track_linear_velocity'].weight, 2.75)
        self.assertEqual(cfg_v14.rewards['track_linear_velocity'].params['fine_std'], 0.18)
        self.assertEqual(cfg_v14.rewards['track_linear_velocity'].params['coarse_std'], 1.20)
        self.assertEqual(cfg_v14.rewards['track_angular_velocity'].weight, 1.18)
        self.assertEqual(cfg_v14.rewards['track_angular_velocity'].params['std'], 0.26)
        self.assertEqual(cfg_v14.rewards['track_angular_velocity'].params['gate_full_speed'], 0.70)
        self.assertEqual(cfg_v14.rewards['planar_stall_penalty'].weight, -0.55)
        self.assertEqual(cfg_v14.rewards['planar_stall_penalty'].params['target_speed_cap'], 0.70)
        self.assertEqual(cfg_v14.rewards['action_rate_l2'].weight, -0.012)
        self.assertEqual(cfg_v14.rewards['smoothness_l2'].weight, -0.006)
        self.assertEqual(cfg_v14.rewards['foot_slip'].weight, -0.08)
        self.assertEqual(cfg_v14.rewards['base_height_l2'].params['roughness_roll_scale'], 0.065)
        self.assertEqual(cfg_v14.rewards['base_height_l2'].params['max_roll_slope'], 0.58)
        self.assertNotIn('nonfoot_terrain_touch', cfg_v14.rewards)
        self.assertEqual(cfg_v14.rewards['stand_still'].func, rewards.stand_still_damped_contact_on_zero_command)
        self.assertEqual(cfg_v14.rewards['stand_still'].weight, -1.0)
        self.assertEqual(cfg_v14.rewards['stand_still'].params['vel_weight'], 0.04)
        self.assertEqual(cfg_v14.rewards['stand_still'].params['air_weight'], 0.30)
        self.assertEqual(cfg_v14.rewards['stand_still'].params['min_episode_time'], 1.6)
        self.assertEqual(cfg_v14.rewards['is_terminated'].weight, -225.0)
        snap_v14=configuration_snapshot(cfg_v14)
        apply_him_reward_profile(cfg_v14, 'paper_stable_rest_laplace_v14')
        self.assertEqual(snap_v14, configuration_snapshot(cfg_v14))
        apply_him_reward_profile(cfg_v14, 'paper_stable_rest_laplace_v13')
        self.assertEqual(v13_snap, configuration_snapshot(cfg_v14))
        apply_him_reward_profile(cfg_v14, 'paper_stable_rest_laplace_v10')
        self.assertEqual(v10_snap, configuration_snapshot(cfg_v14))
        apply_him_reward_profile(cfg_v14, 'legacy')
        self.assertEqual(legacy_snap, configuration_snapshot(cfg_v14))

        cfg_v13=HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v13')
        self.assertEqual(cfg_v13.rewards['track_linear_velocity'].weight, 3.00)
        self.assertEqual(cfg_v13.rewards['track_linear_velocity'].params['fine_std'], 0.16)
        self.assertEqual(cfg_v13.rewards['track_linear_velocity'].params['coarse_std'], 1.35)
        self.assertEqual(cfg_v13.rewards['track_linear_velocity'].params['yaw_cmd_rate_gain'], 0.14)
        self.assertEqual(cfg_v13.rewards['terrain_progress'].weight, 0.58)
        self.assertEqual(cfg_v13.rewards['track_angular_velocity'].weight, 1.25)
        self.assertEqual(cfg_v13.rewards['track_angular_velocity'].params['std'], 0.24)
        self.assertEqual(cfg_v13.rewards['track_angular_velocity'].params['gate_full_speed'], 1.45)
        self.assertEqual(cfg_v13.rewards['planar_stall_penalty'].weight, -0.60)
        self.assertEqual(cfg_v13.rewards['planar_stall_penalty'].params['target_speed_cap'], 1.40)
        self.assertEqual(cfg_v13.rewards['foot_slip'].weight, -0.08)
        self.assertEqual(cfg_v13.rewards['action_rate_l2'].weight, -0.009)
        self.assertEqual(cfg_v13.rewards['smoothness_l2'].weight, -0.0045)
        self.assertEqual(cfg_v13.rewards['is_terminated'].weight, -220.0)
        self.assertEqual(cfg_v13.rewards['stand_still'].func, rewards.stand_still_damped_contact_on_zero_command)
        self.assertEqual(cfg_v13.rewards['stand_still'].weight, -1.05)
        self.assertEqual(cfg_v13.rewards['stand_still'].params['vel_weight'], 0.04)
        self.assertEqual(cfg_v13.rewards['stand_still'].params['air_weight'], 0.30)
        self.assertEqual(cfg_v13.rewards['stand_still'].params['min_episode_time'], 0.5)
        self.assertEqual(cfg_v13.rewards['base_height_l2'].params['step_boost_gain'], 1.0)
        self.assertEqual(cfg_v13.rewards['base_height_l2'].params['roughness_roll_scale'], 0.036)
        self.assertEqual(cfg_v13.rewards['foot_clearance'].params['step_max_boost'], 0.100)
        self.assertEqual(cfg_v13.rewards['nonfoot_terrain_touch'].func, rewards.nonfoot_terrain_touch_cost)
        self.assertEqual(cfg_v13.rewards['nonfoot_terrain_touch'].weight, -0.35)
        self.assertEqual(cfg_v13.rewards['nonfoot_terrain_touch'].params['force_threshold'], 0.8)
        self.assertEqual(cfg_v13.rewards['nonfoot_terrain_touch'].params['force_scale'], 12.0)
        snap_v13=configuration_snapshot(cfg_v13)
        apply_him_reward_profile(cfg_v13, 'paper_stable_rest_laplace_v13')
        self.assertEqual(snap_v13, configuration_snapshot(cfg_v13))
        apply_him_reward_profile(cfg_v13, 'paper_stable_rest_laplace_v12')
        self.assertEqual(v12_snap, configuration_snapshot(cfg_v13))
        cfg=HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v12')
        self.assertEqual(cfg.rewards['track_linear_velocity'].weight, 2.75)
        self.assertEqual(cfg.rewards['track_linear_velocity'].params['yaw_cmd_rate_gain'], 0.12)
        self.assertEqual(cfg.rewards['track_angular_velocity'].weight, 1.35)
        self.assertEqual(cfg.rewards['track_angular_velocity'].params['std'], 0.23)
        self.assertEqual(cfg.rewards['track_angular_velocity'].params['gate_full_speed'], 1.35)
        self.assertEqual(cfg.rewards['planar_stall_penalty'].weight, -0.45)
        self.assertEqual(cfg.rewards['planar_stall_penalty'].params['target_speed_cap'], 1.15)
        self.assertEqual(cfg.rewards['foot_slip'].weight, -0.22)
        self.assertEqual(cfg.rewards['is_terminated'].weight, -240.0)
        self.assertEqual(cfg.rewards['stand_still'].func, rewards.stand_still_damped_contact_on_zero_command)
        self.assertEqual(cfg.rewards['stand_still'].weight, -1.10)
        self.assertEqual(cfg.rewards['stand_still'].params['min_episode_time'], 0.5)
        self.assertEqual(cfg.rewards['base_height_l2'].params['step_boost_gain'], 1.0)
        self.assertEqual(cfg.rewards['base_height_l2'].params['roughness_roll_scale'], 0.028)
        self.assertEqual(cfg.rewards['nonfoot_terrain_touch'].func, rewards.nonfoot_terrain_touch_cost)
        self.assertEqual(cfg.rewards['nonfoot_terrain_touch'].weight, -0.60)
        self.assertEqual(cfg.rewards['nonfoot_terrain_touch'].params['force_threshold'], 0.5)
        self.assertEqual(cfg.rewards['nonfoot_terrain_touch'].params['force_scale'], 10.0)
        snap=configuration_snapshot(cfg)
        apply_him_reward_profile(cfg, 'paper_stable_rest_laplace_v12')
        self.assertEqual(snap, configuration_snapshot(cfg))
        apply_him_reward_profile(cfg, 'paper_stable_rest_laplace_v11')
        self.assertEqual(v11_snap, configuration_snapshot(cfg))
        apply_him_reward_profile(cfg, 'paper_stable_rest_laplace_v10')
        self.assertEqual(v10_snap, configuration_snapshot(cfg))
        apply_him_reward_profile(cfg, 'paper_stable_rest_laplace_v9')
        self.assertEqual(v9_snap, configuration_snapshot(cfg))
        apply_him_reward_profile(cfg, 'paper_stable_rest_laplace_v8')
        self.assertEqual(v8_snap, configuration_snapshot(cfg))
        apply_him_reward_profile(cfg, 'paper_stable_rest_laplace_v7')
        self.assertEqual(v7_snap, configuration_snapshot(cfg))
        apply_him_reward_profile(cfg, 'legacy')
        self.assertEqual(legacy_snap, configuration_snapshot(cfg))

    def test_decoupled_temporal_velocity_encoder_invariants_and_export(self):
        import yaml
        from src.benchmarks.blind_loco.policy import load_policy
        from src.tasks.velocity.rl.himactor import HIMActor

        torch.manual_seed(7)
        cfg=asdict(unitree_go2_him_runner_cfg())
        cfg['num_steps_per_env']=2
        for k in ('actor', 'critic'):
            cfg[k]['hidden_dims']=(32, 16)
        cfg['algorithm']['source_encoder'].update(
            hidden_dims=list(SOURCE_ENCODER_HIDDEN_DIMS),
            decouple_velocity_estimator=True,
            velocity_conv_channels=VELOCITY_CONV_CHANNELS,
            velocity_hidden_dims=list(VELOCITY_HIDDEN_DIMS),
        )
        cfg['algorithm']['target_encoder']['hidden_dims']=[64, 32]
        cfg['algorithm'].update(num_learning_epochs=1, num_mini_batches=1, num_prototypes=16)

        def make_obs():
            v=torch.randn(4, 3)
            return TensorDict({
                'actor': torch.randn(4, ACTOR_HISTORY_LENGTH, 47),
                'critic': torch.randn(4, 64),
                'target_encoder': torch.cat((torch.randn(4, 42), v), -1),
                'velocity': v,
            }, batch_size=[4])

        obs=make_obs()
        alg=HIM_PPO.construct_algorithm(obs, SimpleNamespace(num_envs=4, num_actions=12), cfg, 'cpu')
        self.assertEqual(tuple(alg.source_encoder.mlp[0].weight.shape), (512, ACTOR_HISTORY_LENGTH * 47))
        alg.source_encoder.update_normalization(obs['actor'])

        # Predicted velocity must be invariant to exogenous command[6:9] and phase[9:11] perturbations.
        alt=obs['actor'].clone()
        alt[..., 6:11]=torch.randn_like(alt[..., 6:11]) * 5.0
        with torch.no_grad():
            vel_orig, _=alg.source_encoder.encode(obs['actor'])
            vel_alt, _=alg.source_encoder.encode(alt)
        torch.testing.assert_close(vel_orig, vel_alt, rtol=0.0, atol=0.0)

        # Gradients from estimation vs swap loss must stay strictly disjoint across source branches.
        vel_pred, lat_src=alg.source_encoder.encode(obs['actor'])
        est_loss=torch.nn.functional.mse_loss(vel_pred, obs['velocity'])
        est_loss.backward(retain_graph=True)
        for p in alg.source_encoder.mlp.parameters():
            self.assertIsNone(p.grad)
        self.assertTrue(any(p.grad is not None and p.grad.abs().max() > 0 for p in alg.source_encoder.velocity_conv.parameters()))
        alg.encoder_optimizer.zero_grad()

        swap_proxy=(lat_src @ alg.prototypes.T).sum()
        swap_proxy.backward()
        for p in (*alg.source_encoder.velocity_conv.parameters(), *alg.source_encoder.velocity_mlp.parameters()):
            self.assertIsNone(p.grad)
        alg.encoder_optimizer.zero_grad()

        # Verify load_policy strict compatibility and _HIMActorExport / JIT equivalence.
        with TemporaryDirectory() as name:
            run_dir=Path(name)
            (run_dir / 'params').mkdir(parents=True)
            agent_yaml=asdict(unitree_go2_him_runner_cfg())
            agent_yaml['actor']['hidden_dims']=[32, 16]
            agent_yaml['algorithm']['source_encoder']['hidden_dims']=list(SOURCE_ENCODER_HIDDEN_DIMS)
            agent_yaml['algorithm']['source_encoder']['decouple_velocity_estimator']=True
            agent_yaml['algorithm']['source_encoder']['velocity_conv_channels']=VELOCITY_CONV_CHANNELS
            agent_yaml['algorithm']['source_encoder']['velocity_hidden_dims']=list(VELOCITY_HIDDEN_DIMS)
            (run_dir / 'params/agent.yaml').write_text(yaml.safe_dump(agent_yaml))
            ckpt_path=run_dir / 'model_0.pt'
            torch.save(alg.save(), ckpt_path)
            loaded_actor, hist_len, _=load_policy(ckpt_path, 'cpu')
            self.assertEqual(hist_len, ACTOR_HISTORY_LENGTH)
            test_hist=torch.randn(2, ACTOR_HISTORY_LENGTH, 47)
            with torch.inference_mode():
                expected_act=loaded_actor(TensorDict({'actor': test_hist}, batch_size=[2]))
                traced=torch.jit.trace(loaded_actor.as_onnx().eval(), (test_hist,))
                exported_act=traced(test_hist)
            torch.testing.assert_close(exported_act, expected_act, rtol=1e-5, atol=1e-5)

    def test_actor_temporal_reflex_branch_isolation_and_export(self):
        import yaml
        from src.benchmarks.blind_loco.policy import load_policy

        torch.manual_seed(62)
        cfg=asdict(unitree_go2_him_runner_cfg())
        cfg['num_steps_per_env']=2
        for k in ('actor', 'critic'):
            cfg[k]['hidden_dims']=(32, 16)
        cfg['algorithm']['source_encoder'].update(
            hidden_dims=list(SOURCE_ENCODER_HIDDEN_DIMS),
            decouple_velocity_estimator=True,
            velocity_conv_channels=VELOCITY_CONV_CHANNELS,
            velocity_hidden_dims=list(VELOCITY_HIDDEN_DIMS),
            actor_temporal_channels=ACTOR_TEMPORAL_CHANNELS,
            actor_temporal_dim=ACTOR_TEMPORAL_DIM,
        )
        cfg['algorithm']['target_encoder']['hidden_dims']=[64, 32]
        cfg['algorithm'].update(num_learning_epochs=1, num_mini_batches=1, num_prototypes=16)

        obs=TensorDict({
            'actor': torch.randn(4, ACTOR_HISTORY_LENGTH, 47),
            'critic': torch.randn(4, 64),
            'target_encoder': torch.cat((torch.randn(4, 42), torch.randn(4, 3)), -1),
            'velocity': torch.randn(4, 3),
        }, batch_size=[4])
        alg=HIM_PPO.construct_algorithm(obs, SimpleNamespace(num_envs=4, num_actions=12), cfg, 'cpu')
        self.assertEqual(alg.actor.policy_input_dim, 47 + 3 + 16 + ACTOR_TEMPORAL_DIM)
        alg.actor.update_normalization(obs)
        alg.source_encoder.update_normalization(obs['actor'])

        # PPO action loss updates actor.temporal_mlp, never source_encoder.
        alg.ppo_optimizer.zero_grad()
        alg.encoder_optimizer.zero_grad()
        loss_ppo=alg.actor(obs).square().mean()
        loss_ppo.backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().max() > 0 for p in alg.actor.temporal_mlp.parameters()))
        for p in alg.source_encoder.parameters():
            self.assertIsNone(p.grad)
        alg.ppo_optimizer.zero_grad()

        # Auxiliary losses update source_encoder only, leaving temporal_mlp untouched.
        vel_pred, lat_src=alg.source_encoder.encode(obs['actor'])
        aux_loss=torch.nn.functional.mse_loss(vel_pred, obs['velocity']) + (lat_src @ alg.prototypes.T).sum()
        aux_loss.backward()
        for p in alg.actor.temporal_mlp.parameters():
            self.assertIsNone(p.grad)
        alg.encoder_optimizer.zero_grad()

        # Verify strict load_policy & JIT/ONNX equivalence.
        with TemporaryDirectory() as name:
            run_dir=Path(name)
            (run_dir / 'params').mkdir(parents=True)
            agent_yaml=asdict(unitree_go2_him_runner_cfg())
            agent_yaml['actor']['hidden_dims']=[32, 16]
            agent_yaml['algorithm']['source_encoder']['hidden_dims']=list(SOURCE_ENCODER_HIDDEN_DIMS)
            agent_yaml['algorithm']['source_encoder']['decouple_velocity_estimator']=True
            agent_yaml['algorithm']['source_encoder']['velocity_conv_channels']=VELOCITY_CONV_CHANNELS
            agent_yaml['algorithm']['source_encoder']['velocity_hidden_dims']=list(VELOCITY_HIDDEN_DIMS)
            agent_yaml['algorithm']['source_encoder']['actor_temporal_channels']=ACTOR_TEMPORAL_CHANNELS
            agent_yaml['algorithm']['source_encoder']['actor_temporal_dim']=ACTOR_TEMPORAL_DIM
            (run_dir / 'params/agent.yaml').write_text(yaml.safe_dump(agent_yaml))
            ckpt_path=run_dir / 'model_0.pt'
            torch.save(alg.save(), ckpt_path)
            loaded_actor, hist_len, _=load_policy(ckpt_path, 'cpu')
            self.assertEqual(hist_len, ACTOR_HISTORY_LENGTH)
            self.assertEqual(loaded_actor.policy_input_dim, 47 + 3 + 16 + ACTOR_TEMPORAL_DIM)
            test_hist=torch.randn(2, ACTOR_HISTORY_LENGTH, 47)
            with torch.inference_mode():
                expected_act=loaded_actor(TensorDict({'actor': test_hist}, batch_size=[2]))
                traced=torch.jit.trace(loaded_actor.as_onnx().eval(), (test_hist,))
                exported_act=traced(test_hist)
            torch.testing.assert_close(exported_act, expected_act, rtol=1e-5, atol=1e-5)

    def test_dilated_causal_velocity_conv_causality_and_export(self):
        import yaml
        from src.benchmarks.blind_loco.policy import load_policy

        torch.manual_seed(69)
        enc_default = HIMEncoder(
            input_dim=47, history_length=ACTOR_HISTORY_LENGTH,
            hidden_dims=SOURCE_ENCODER_HIDDEN_DIMS, predict_velocity=True,
            decouple_velocity_estimator=True, velocity_conv_channels=16,
            velocity_hidden_dims=(32, 16),
        )
        self.assertEqual(enc_default.velocity_conv_dilations, (1, 1))
        self.assertEqual(len(enc_default.velocity_conv), 4)
        with self.assertRaises(ValueError):
            HIMEncoder(input_dim=47, history_length=24, predict_velocity=True, velocity_conv_dilations=(0, 1))

        cfg = asdict(unitree_go2_him_runner_cfg())
        cfg['num_steps_per_env'] = 2
        for k in ('actor', 'critic'):
            cfg[k]['hidden_dims'] = (32, 16)
        cfg['algorithm']['source_encoder'].update(
            hidden_dims=list(SOURCE_ENCODER_HIDDEN_DIMS),
            decouple_velocity_estimator=True,
            velocity_conv_channels=VELOCITY_CONV_CHANNELS,
            velocity_conv_dilations=list(VELOCITY_CONV_DILATIONS),
            velocity_hidden_dims=list(VELOCITY_HIDDEN_DIMS),
            actor_temporal_channels=ACTOR_TEMPORAL_CHANNELS,
            actor_temporal_dim=ACTOR_TEMPORAL_DIM,
        )
        cfg['algorithm']['target_encoder']['hidden_dims'] = [64, 32]
        cfg['algorithm'].update(num_learning_epochs=1, num_mini_batches=1, num_prototypes=16)

        obs = TensorDict({
            'actor': torch.randn(4, ACTOR_HISTORY_LENGTH, 47),
            'critic': torch.randn(4, 64),
            'target_encoder': torch.cat((torch.randn(4, 42), torch.randn(4, 3)), -1),
            'velocity': torch.randn(4, 3),
        }, batch_size=[4])
        alg = HIM_PPO.construct_algorithm(obs, SimpleNamespace(num_envs=4, num_actions=12), cfg, 'cpu')
        self.assertEqual(alg.source_encoder.velocity_conv_dilations, (1, 2, 4))
        self.assertEqual(len(alg.source_encoder.velocity_conv), 9)
        alg.source_encoder.update_normalization(obs['actor'])

        # Strict left-only causality: changing future frames t > k never alters conv features at step k.
        proprio = alg.source_encoder._extract_proprio_3d(obs['actor'])
        norm_p = alg.source_encoder.velocity_obs_normalizer(proprio.reshape(-1, 42)).reshape(-1, ACTOR_HISTORY_LENGTH, 42)
        diff_p = torch.cat((torch.zeros_like(norm_p[:, :1, :]), norm_p[:, 1:, :] - norm_p[:, :-1, :]), dim=1)
        kin = torch.cat((norm_p, diff_p), dim=-1).transpose(1, 2).contiguous()
        kin_future_perturbed = kin.clone()
        kin_future_perturbed[:, :, 16:] += 7.5
        with torch.no_grad():
            feat_a = alg.source_encoder.velocity_conv(kin)
            feat_b = alg.source_encoder.velocity_conv(kin_future_perturbed)
        torch.testing.assert_close(feat_a[:, :, :16], feat_b[:, :, :16], rtol=0.0, atol=0.0)

        with TemporaryDirectory() as name:
            run_dir = Path(name)
            (run_dir / 'params').mkdir(parents=True)
            agent_yaml = asdict(unitree_go2_him_runner_cfg())
            agent_yaml['actor']['hidden_dims'] = [32, 16]
            agent_yaml['algorithm']['source_encoder']['hidden_dims'] = list(SOURCE_ENCODER_HIDDEN_DIMS)
            agent_yaml['algorithm']['source_encoder']['decouple_velocity_estimator'] = True
            agent_yaml['algorithm']['source_encoder']['velocity_conv_channels'] = VELOCITY_CONV_CHANNELS
            agent_yaml['algorithm']['source_encoder']['velocity_conv_dilations'] = list(VELOCITY_CONV_DILATIONS)
            agent_yaml['algorithm']['source_encoder']['velocity_hidden_dims'] = list(VELOCITY_HIDDEN_DIMS)
            agent_yaml['algorithm']['source_encoder']['actor_temporal_channels'] = ACTOR_TEMPORAL_CHANNELS
            agent_yaml['algorithm']['source_encoder']['actor_temporal_dim'] = ACTOR_TEMPORAL_DIM
            (run_dir / 'params/agent.yaml').write_text(yaml.safe_dump(agent_yaml))
            ckpt_path = run_dir / 'model_0.pt'
            torch.save(alg.save(), ckpt_path)
            loaded_actor, hist_len, _ = load_policy(ckpt_path, 'cpu')
            self.assertEqual(hist_len, ACTOR_HISTORY_LENGTH)
            test_hist = torch.randn(2, ACTOR_HISTORY_LENGTH, 47)
            with torch.inference_mode():
                expected_act = loaded_actor(TensorDict({'actor': test_hist}, batch_size=[2]))
                traced = torch.jit.trace(loaded_actor.as_onnx().eval(), (test_hist,))
                exported_act = traced(test_hist)
            torch.testing.assert_close(exported_act, expected_act, rtol=1e-5, atol=1e-5)

    def test_update_encoders_fixed_shape_matches_masked_input_gradients(self):
        from rsl_rl.storage import RolloutStorage

        torch.manual_seed(610)
        cfg = asdict(unitree_go2_him_runner_cfg())
        cfg['num_steps_per_env'] = 2
        for k in ('actor', 'critic'):
            cfg[k]['hidden_dims'] = (32, 16)
        cfg['algorithm']['source_encoder'].update(
            hidden_dims=list(SOURCE_ENCODER_HIDDEN_DIMS),
            decouple_velocity_estimator=True,
            velocity_conv_channels=VELOCITY_CONV_CHANNELS,
            velocity_conv_dilations=list(VELOCITY_CONV_DILATIONS),
            velocity_hidden_dims=list(VELOCITY_HIDDEN_DIMS),
            actor_temporal_channels=ACTOR_TEMPORAL_CHANNELS,
            actor_temporal_dim=ACTOR_TEMPORAL_DIM,
        )
        cfg['algorithm']['target_encoder']['hidden_dims'] = [64, 32]
        cfg['algorithm'].update(num_learning_epochs=1, num_mini_batches=1, num_prototypes=16)

        def make_obs():
            vel = torch.randn(4, 3)
            return TensorDict({
                'actor': torch.randn(4, ACTOR_HISTORY_LENGTH, 47),
                'critic': torch.randn(4, 64),
                'target_encoder': torch.cat((torch.randn(4, 42), vel), -1),
                'velocity': vel,
            }, batch_size=[4])

        obs0 = make_obs()
        alg_fixed = HIM_PPO.construct_algorithm(obs0, SimpleNamespace(num_envs=4, num_actions=12), deepcopy(cfg), 'cpu')
        alg_ref = HIM_PPO.construct_algorithm(obs0, SimpleNamespace(num_envs=4, num_actions=12), deepcopy(cfg), 'cpu')
        alg_ref.load(deepcopy(alg_fixed.save()), load_cfg=None, strict=True)
        torch.testing.assert_close(alg_fixed.source_encoder.mlp[0].weight, alg_ref.source_encoder.mlp[0].weight)

        obs = obs0
        with torch.no_grad():
            for dones_step in (
                torch.tensor([True, False, True, False]),
                torch.tensor([False, True, False, False]),
            ):
                alg_fixed.act(obs)
                next_obs = make_obs()
                alg_fixed.process_env_step(next_obs, torch.ones(4), dones_step, {})
                obs = next_obs
            alg_fixed.compute_returns(obs)
        batch = next(alg_fixed.storage.mini_batch_generator(1, 1))
        # Ensure source_encoder normalizer is identical across both instances before comparison.
        alg_ref.load(deepcopy(alg_fixed.save()), load_cfg=None, strict=True)

        valid = ~batch.dones.to(torch.bool).squeeze(-1)
        n_valid = int(valid.sum().item())
        self.assertEqual(n_valid, 5)
        ref_batch = RolloutStorage.Batch(
            observations=TensorDict({'actor': batch.observations['actor'][valid].clone()}, batch_size=[n_valid]),
            actions=batch.actions[valid].clone(),
            values=batch.values[valid].clone(),
            advantages=batch.advantages[valid].clone(),
            returns=batch.returns[valid].clone(),
            old_actions_log_prob=batch.old_actions_log_prob[valid].clone(),
            old_distribution_params=tuple(p[valid].clone() for p in batch.old_distribution_params),
            dones=torch.zeros(n_valid, 1, dtype=batch.dones.dtype),
        )
        ref_batch.next_target_observations = batch.next_target_observations[valid].clone()
        ref_batch.velocity_targets = batch.velocity_targets[valid].clone()

        initial_params = [p.detach().clone() for p in alg_fixed.source_encoder.parameters()]
        est_fixed, swap_fixed = alg_fixed._update_encoders(batch)
        est_ref, swap_ref = alg_ref._update_encoders(ref_batch)

        torch.testing.assert_close(est_fixed, est_ref, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(swap_fixed, swap_ref, rtol=1e-6, atol=1e-6)
        self.assertTrue(any(
            (p.detach() - p0).abs().max() > 0
            for p, p0 in zip(alg_fixed.source_encoder.parameters(), initial_params)
        ))
        # Adam normalizes near-zero (1e-8) float32 GEMM rounding diffs by eps=1e-8; verify raw gradients
        # match to <= 1e-6 and post-Adam weights agree tightly (< 5% of lr=1e-3).
        for p_f, p_r in zip(alg_fixed._encoder_parameters, alg_ref._encoder_parameters):
            if p_f.grad is not None or p_r.grad is not None:
                torch.testing.assert_close(p_f.grad, p_r.grad, rtol=1e-6, atol=1e-6)
            torch.testing.assert_close(p_f, p_r, rtol=1e-4, atol=5e-5)

        before_terminal = [p.detach().clone() for p in alg_fixed._encoder_parameters]
        term_batch = deepcopy(batch)
        term_batch.dones.fill_(True)
        est_zero, swap_zero = alg_fixed._update_encoders(term_batch)
        self.assertEqual(float(est_zero), 0.0)
        self.assertEqual(float(swap_zero), 0.0)
        for p_after, p_before in zip(alg_fixed._encoder_parameters, before_terminal):
            self.assertTrue(torch.equal(p_after, p_before))

    def test_swap_loss_sums_across_prototypes_before_batch_mean(self):
        cfg=asdict(unitree_go2_him_runner_cfg())
        cfg['num_steps_per_env']=2
        for k in ('actor','critic'):
            cfg[k]['hidden_dims']=(16,)
        for k in ('source_encoder','target_encoder'):
            cfg['algorithm'][k]['hidden_dims']=(16,)
        cfg['algorithm'].update(num_learning_epochs=1,num_mini_batches=1,num_prototypes=16)
        def make_obs():
            v=torch.randn(4,3)
            return TensorDict({'actor':torch.randn(4,5,47),'critic':torch.randn(4,64),
                               'target_encoder':torch.cat((torch.randn(4,42),v),-1),'velocity':v},batch_size=[4])
        obs=make_obs()
        alg=HIM_PPO.construct_algorithm(obs,SimpleNamespace(num_envs=4,num_actions=12),cfg,'cpu')
        # Zero weights -> zero logits -> exact uniform log_softmax = -ln(K) and Sinkhorn uniform q = 1/K,
        # so exact prototype sum H(q,p) equals +ln(K) regardless of K (not ln(K)/K).
        with torch.no_grad():
            for p in (*alg.source_encoder.parameters(),*alg.target_encoder.parameters()):
                p.zero_()
            alg.prototypes.zero_()
            alg.act(obs)
            next_obs=make_obs()
            alg.process_env_step(next_obs,torch.ones(4),torch.zeros(4,dtype=torch.bool),{})
            alg.act(next_obs)
            alg.process_env_step(make_obs(),torch.ones(4),torch.zeros(4,dtype=torch.bool),{})
            alg.compute_returns(next_obs)
        batch=next(alg.storage.mini_batch_generator(1,1))
        _,swap_loss=alg._update_encoders(batch)
        torch.testing.assert_close(swap_loss,torch.tensor(math.log(16)),rtol=1e-4,atol=1e-4)

    def test_iteration_kl_scope_updates_once_and_clamps_min_learning_rate(self):
        cfg=asdict(unitree_go2_him_runner_cfg())
        cfg['num_steps_per_env']=4
        for k in ('actor','critic'):
            cfg[k]['hidden_dims']=(16,)
        for k in ('source_encoder','target_encoder'):
            cfg['algorithm'][k]['hidden_dims']=(16,)
        cfg['algorithm'].update(
            num_learning_epochs=3,num_mini_batches=2,learning_rate=1e-3,
            min_learning_rate=8e-4,max_learning_rate=1.5e-3,desired_kl=0.01,
            kl_adapt_scope='iteration',schedule='adaptive',
        )
        def make_obs():
            v=torch.randn(4,3)
            return TensorDict({'actor':torch.randn(4,5,47),'critic':torch.randn(4,64),
                               'target_encoder':torch.cat((torch.randn(4,42),v),-1),'velocity':v},batch_size=[4])
        obs=make_obs()
        alg=HIM_PPO.construct_algorithm(obs,SimpleNamespace(num_envs=4,num_actions=12),cfg,'cpu')
        seen_lrs=[]
        orig_update_encoders=alg._update_encoders
        def spy(batch):
            seen_lrs.append(alg.learning_rate)
            return orig_update_encoders(batch)
        alg._update_encoders=spy
        for step in range(4):
            alg.act(obs)
            alg.transition.distribution_params=tuple(p + 5.0 for p in alg.transition.distribution_params)
            next_obs=make_obs()
            alg.process_env_step(next_obs,torch.ones(4),torch.zeros(4,dtype=torch.bool),{})
            obs=next_obs
        alg.compute_returns(obs)
        alg.update()
        self.assertEqual(len(seen_lrs), 6)
        self.assertTrue(all(lr == 1e-3 for lr in seen_lrs))
        self.assertEqual(alg.learning_rate, 8e-4)
        self.assertEqual(alg.ppo_optimizer.param_groups[0]['lr'], 8e-4)


class AccuracyCapacityTests(unittest.TestCase):
    def row(self,n,m,t):
        return summarize_capacity(n,m,[t]*CAPACITY_UPDATES,[[90,33000,81920]]*24)

    def test_v16_decoupled_high_speed_cap_preserves_v14_and_round_trip(self):
        legacy_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='legacy'))
        v14_cfg = HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v14')
        v14_snap = configuration_snapshot(v14_cfg)
        v16_cfg = HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v16')
        v16_snap = configuration_snapshot(v16_cfg)

        # v16 preserves v14's exact (0.625, 0.50) scan, base_height, foot_clearance, deadzones, and posture/termination.
        scan_v16 = next(s for s in v16_cfg.scene.sensors if s.name == 'him_base_height_scan')
        self.assertEqual(scan_v16.pattern.size, (0.625, 0.50))
        self.assertEqual(scan_v16.pattern.resolution, 0.0625)
        self.assertEqual(v16_cfg.rewards['track_linear_velocity'].params, v14_cfg.rewards['track_linear_velocity'].params)
        self.assertEqual(v16_cfg.rewards['terrain_progress'].params, v14_cfg.rewards['terrain_progress'].params)
        self.assertEqual(v16_cfg.rewards['base_height_l2'].params, v14_cfg.rewards['base_height_l2'].params)
        self.assertEqual(v16_cfg.rewards['foot_clearance'].params, v14_cfg.rewards['foot_clearance'].params)
        self.assertEqual(v16_cfg.rewards['stand_still'].params['min_episode_time'], 1.6)
        self.assertEqual(v16_cfg.rewards['foot_slip'].weight, -0.08)
        self.assertEqual(v16_cfg.rewards['is_terminated'].weight, -225.0)
        self.assertNotIn('nonfoot_terrain_touch', v16_cfg.rewards)

        # Only high-speed r2 cap lift parameters differ from v14.
        self.assertEqual(v16_cfg.rewards['track_angular_velocity'].params['gate_ramp_speed'], 0.70)
        self.assertEqual(v16_cfg.rewards['track_angular_velocity'].params['gate_full_speed'], 1.15)
        self.assertEqual(v16_cfg.rewards['planar_stall_penalty'].params['target_speed_cap'], 1.10)
        self.assertEqual(v16_cfg.rewards['planar_stall_penalty'].params['target_speed_frac'], 0.62)

        # Round-trip v16 -> v14 -> legacy restores byte-equivalent snapshots.
        apply_him_reward_profile(v16_cfg, 'paper_stable_rest_laplace_v16')
        self.assertEqual(v16_snap, configuration_snapshot(v16_cfg))
        apply_him_reward_profile(v16_cfg, 'paper_stable_rest_laplace_v14')
        self.assertNotIn('gate_ramp_speed', v16_cfg.rewards['track_angular_velocity'].params)
        self.assertEqual(v14_snap, configuration_snapshot(v16_cfg))
        apply_him_reward_profile(v16_cfg, 'legacy')
        self.assertEqual(legacy_snap, configuration_snapshot(v16_cfg))

    def test_v17_precision_grounded_heading_lock_preserves_v14_scan_and_posture(self):
        legacy_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='legacy'))
        v14_cfg = HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v14')
        v14_snap = configuration_snapshot(v14_cfg)
        v16_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v16'))
        v17_cfg = HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v17')
        v17_snap = configuration_snapshot(v17_cfg)

        # Preserves v14's 99-ray scan, step boost, posture gate, foot slip, termination, and zero calf touch.
        scan_v17 = next(s for s in v17_cfg.scene.sensors if s.name == 'him_base_height_scan')
        self.assertEqual(scan_v17.pattern.size, (0.625, 0.50))
        self.assertEqual(scan_v17.pattern.resolution, 0.0625)
        self.assertEqual(v17_cfg.rewards['base_height_l2'].params, v14_cfg.rewards['base_height_l2'].params)
        self.assertEqual(v17_cfg.rewards['base_height_l2'].params['step_quantile'], 0.90)
        self.assertEqual(v17_cfg.rewards['base_height_l2'].params['step_max_boost'], 0.105)
        self.assertNotIn('step_boost_gain', v17_cfg.rewards['base_height_l2'].params)
        self.assertEqual(v17_cfg.rewards['foot_clearance'].params, v14_cfg.rewards['foot_clearance'].params)
        self.assertEqual(v17_cfg.rewards['stand_still'].params['min_episode_time'], 1.6)
        self.assertEqual(v17_cfg.rewards['foot_slip'].weight, -0.08)
        self.assertEqual(v17_cfg.rewards['action_rate_l2'].weight, -0.012)
        self.assertEqual(v17_cfg.rewards['smoothness_l2'].weight, -0.006)
        self.assertEqual(v17_cfg.rewards['is_terminated'].weight, -225.0)
        self.assertNotIn('nonfoot_terrain_touch', v17_cfg.rewards)

        # Preserves v16's decoupled high-speed ramp & cap lifts.
        self.assertEqual(v17_cfg.rewards['track_angular_velocity'].params['gate_ramp_speed'], 0.70)
        self.assertEqual(v17_cfg.rewards['track_angular_velocity'].params['gate_full_speed'], 1.15)
        self.assertEqual(v17_cfg.rewards['planar_stall_penalty'].params['target_speed_cap'], 1.10)
        self.assertEqual(v17_cfg.rewards['planar_stall_penalty'].params['target_speed_frac'], 0.62)

        # Applies v17 tightened turnaround/yaw deadzones, sharper precision kernel, and vertical damping.
        self.assertEqual(v17_cfg.rewards['track_linear_velocity'].weight, 2.95)
        self.assertEqual(v17_cfg.rewards['track_linear_velocity'].params['fine_std'], 0.14)
        self.assertEqual(v17_cfg.rewards['track_linear_velocity'].params['mid_std'], 0.42)
        self.assertEqual(v17_cfg.rewards['track_linear_velocity'].params['coarse_std'], 1.15)
        self.assertEqual(v17_cfg.rewards['track_linear_velocity'].params['fine_weight'], 0.46)
        self.assertEqual(v17_cfg.rewards['track_linear_velocity'].params['mid_weight'], 0.34)
        self.assertEqual(v17_cfg.rewards['track_linear_velocity'].params['zero_yaw_rate_deadzone'], 0.28)
        self.assertEqual(v17_cfg.rewards['track_linear_velocity'].params['heading_deadzone'], 0.35)
        self.assertEqual(v17_cfg.rewards['track_angular_velocity'].weight, 1.22)
        self.assertEqual(v17_cfg.rewards['track_angular_velocity'].params['std'], 0.24)
        self.assertEqual(v17_cfg.rewards['track_angular_velocity'].params['heading_deadzone'], 0.35)
        self.assertEqual(v17_cfg.rewards['terrain_progress'].weight, 0.54)
        self.assertEqual(v17_cfg.rewards['terrain_progress'].params['zero_yaw_rate_deadzone'], 0.28)
        self.assertEqual(v17_cfg.rewards['terrain_progress'].params['heading_deadzone'], 0.35)
        self.assertEqual(v17_cfg.rewards['planar_stall_penalty'].weight, -0.58)
        self.assertEqual(v17_cfg.rewards['planar_stall_penalty'].params['heading_deadzone'], 0.35)
        self.assertEqual(v17_cfg.rewards['vertical_velocity_l2'].weight, -0.60)

        # Round-trip v17 -> v16 -> v14 -> legacy restores byte-equivalent snapshots.
        apply_him_reward_profile(v17_cfg, 'paper_stable_rest_laplace_v17')
        self.assertEqual(v17_snap, configuration_snapshot(v17_cfg))
        apply_him_reward_profile(v17_cfg, 'paper_stable_rest_laplace_v16')
        self.assertEqual(v16_snap, configuration_snapshot(v17_cfg))
        apply_him_reward_profile(v17_cfg, 'paper_stable_rest_laplace_v14')
        self.assertEqual(v14_snap, configuration_snapshot(v17_cfg))
        apply_him_reward_profile(v17_cfg, 'legacy')
        self.assertEqual(legacy_snap, configuration_snapshot(v17_cfg))

    def test_v18_grounded_support_penalty_and_vertical_revert(self):
        legacy_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='legacy'))
        v14_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v14'))
        v17_cfg = HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v17')
        v17_snap = configuration_snapshot(v17_cfg)
        v18_cfg = HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v18')
        v18_snap = configuration_snapshot(v18_cfg)

        # Inherits v17 tracking/deadzones/99-ray scan/posture gate while reverting vertical_velocity_l2.
        self.assertEqual(v18_cfg.rewards['track_linear_velocity'].params, v17_cfg.rewards['track_linear_velocity'].params)
        self.assertEqual(v18_cfg.rewards['track_angular_velocity'].params, v17_cfg.rewards['track_angular_velocity'].params)
        self.assertEqual(v18_cfg.rewards['stand_still'].params['min_episode_time'], 1.6)
        self.assertEqual(v18_cfg.rewards['vertical_velocity_l2'].weight, -0.25)
        self.assertIn('grounded_support', v18_cfg.rewards)
        self.assertEqual(v18_cfg.rewards['grounded_support'].weight, -0.55)
        self.assertEqual(v18_cfg.rewards['grounded_support'].params['single_foot_weight'], 0.35)
        self.assertEqual(v18_cfg.rewards['grounded_support'].params['non_diagonal_pair_weight'], 0.15)

        # Phase-free grounded_support_penalty contracts across orderings and invalid inputs.
        commands = torch.tensor([
            [0.0, 0.0, 0.0],   # standing -> gated to 0 even if airborne
            [1.0, 0.0, 0.0],   # 0-foot flight -> 1.0
            [1.0, 0.0, 0.0],   # 1-foot hop -> 0.35
            [1.0, 0.0, 0.0],   # diagonal FR+RL trot -> 0.0
            [1.0, 0.0, 0.0],   # diagonal FL+RR trot -> 0.0
            [1.0, 0.0, 0.0],   # non-diagonal FR+FL bound -> 0.15
            [1.0, 0.0, 0.0],   # non-diagonal FR+RR pace -> 0.15
            [1.0, 0.0, 0.0],   # 3-foot support -> 0.0
            [1.0, 0.0, 0.0],   # 4-foot support -> 0.0
        ])
        expected = torch.tensor([0.0, 1.0, 0.35, 0.0, 0.0, 0.15, 0.15, 0.0, 0.0])
        base_contacts = torch.tensor([
            [0, 0, 0, 0],  # stand
            [0, 0, 0, 0],  # flight
            [1, 0, 0, 0],  # FR only
            [1, 0, 0, 1],  # FR+RL diag
            [0, 1, 1, 0],  # FL+RR diag
            [1, 1, 0, 0],  # FR+FL bound
            [1, 0, 1, 0],  # FR+RR pace
            [1, 1, 1, 0],  # 3-foot
            [1, 1, 1, 1],  # 4-foot
        ])
        names_std = ('robot/FR_foot_collision', 'robot/FL_foot_collision', 'robot/RR_foot_collision', 'robot/RL_foot_collision')
        for perm, names in (
            ([0, 1, 2, 3], names_std),
            ([1, 0, 3, 2], ('robot/FL_foot_collision', 'robot/FR_foot_collision', 'robot/RL_foot_collision', 'robot/RR_foot_collision')),
            ([2, 0, 3, 1], ('robot/RR_foot_collision', 'robot/FR_foot_collision', 'robot/RL_foot_collision', 'robot/FL_foot_collision')),
        ):
            env = SimpleNamespace(
                command_manager=SimpleNamespace(get_command=lambda _: commands),
                scene={
                    'feet_ground_contact': SimpleNamespace(
                        primary_names=names,
                        data=SimpleNamespace(found=base_contacts[:, perm], current_contact_time=None),
                    ),
                },
            )
            torch.testing.assert_close(rewards.grounded_support_penalty(env), expected)

        for bad_kw in ({'single_foot_weight': -0.1}, {'non_diagonal_pair_weight': -0.1}, {'command_threshold': -0.1}):
            env = SimpleNamespace(
                command_manager=SimpleNamespace(get_command=lambda _: commands[:1]),
                scene={'feet_ground_contact': SimpleNamespace(primary_names=names_std, data=SimpleNamespace(found=base_contacts[:1], current_contact_time=None))},
            )
            with self.assertRaises(ValueError):
                rewards.grounded_support_penalty(env, **bad_kw)
        bad_shape_env = SimpleNamespace(
            command_manager=SimpleNamespace(get_command=lambda _: commands[:1]),
            scene={'feet_ground_contact': SimpleNamespace(primary_names=names_std[:3], data=SimpleNamespace(found=base_contacts[:1, :3], current_contact_time=None))},
        )
        with self.assertRaises(ValueError):
            rewards.grounded_support_penalty(bad_shape_env)

        # Round-trip v18 -> v17 -> v14 -> legacy removes grounded_support cleanly.
        apply_him_reward_profile(v18_cfg, 'paper_stable_rest_laplace_v18')
        self.assertEqual(v18_snap, configuration_snapshot(v18_cfg))
        apply_him_reward_profile(v18_cfg, 'paper_stable_rest_laplace_v17')
        self.assertNotIn('grounded_support', v18_cfg.rewards)
        self.assertEqual(v17_snap, configuration_snapshot(v18_cfg))
        apply_him_reward_profile(v18_cfg, 'paper_stable_rest_laplace_v14')
        self.assertEqual(v14_snap, configuration_snapshot(v18_cfg))
        apply_him_reward_profile(v18_cfg, 'legacy')
        self.assertEqual(legacy_snap, configuration_snapshot(v18_cfg))

    def test_v19_step_protected_torso_relaxation_and_reverse_turnaround_closure(self):
        from mjlab.managers.reward_manager import RewardTermCfg
        from mjlab.managers.scene_entity_config import SceneEntityCfg

        legacy_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='legacy'))
        v14_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v14'))
        v17_cfg = HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v17')
        v17_snap = configuration_snapshot(v17_cfg)
        v18_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v18'))
        v19_cfg = HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v19')
        v19_snap = configuration_snapshot(v19_cfg)

        # Profile config contracts: drops v18 grounded_support, keeps v17 tracking/scan/posture base,
        # relaxes stair torso constraints & lateral roll damping, and closes 180-deg U-turn escape.
        self.assertNotIn('grounded_support', v19_cfg.rewards)
        self.assertEqual(v19_cfg.rewards['track_linear_velocity'].params['min_heading_gate'], 0.0)
        self.assertEqual(v19_cfg.rewards['planar_stall_penalty'].params['reverse_penalty_gain'], 0.60)
        self.assertEqual(v19_cfg.rewards['vertical_velocity_l2'].func, rewards.step_protected_vertical_velocity_l2)
        self.assertEqual(v19_cfg.rewards['vertical_velocity_l2'].weight, -0.25)
        self.assertEqual(v19_cfg.rewards['vertical_velocity_l2'].params['step_upward_scale'], 0.15)
        self.assertEqual(v19_cfg.rewards['vertical_velocity_l2'].params['step_boost_gain'], 1.35)
        self.assertEqual(v19_cfg.rewards['vertical_velocity_l2'].params['roughness_roll_scale'], 0.095)
        self.assertEqual(v19_cfg.rewards['base_height_l2'].params['roughness_roll_scale'], 0.095)
        self.assertEqual(v19_cfg.rewards['base_height_l2'].params['step_boost_gain'], 1.35)
        self.assertEqual(v19_cfg.rewards['base_height_l2'].params['step_upper_scale'], 0.15)
        self.assertEqual(v19_cfg.rewards['base_height_l2'].params['step_lower_scale'], 1.40)
        self.assertEqual(v19_cfg.rewards['base_height_l2'].params['step_scale_ref'], 0.020)
        self.assertEqual(v19_cfg.rewards['body_orientation_l2'].params['roughness_roll_scale'], 0.095)
        self.assertEqual(v19_cfg.rewards['foot_clearance'].params['roughness_roll_scale'], 0.095)
        self.assertEqual(v19_cfg.rewards['foot_clearance'].params['step_boost_gain'], 1.35)

        # Synthetic geometry tests for base_step_protected_height_l2 & step_protected_vertical_velocity_l2 (99-ray grid).
        xs_1d = torch.linspace(-0.3125, 0.3125, 11)
        ys_1d = torch.linspace(-0.25, 0.25, 9)
        xs = xs_1d.repeat(len(ys_1d))
        ys = ys_1d.repeat_interleave(len(xs_1d))
        quat_flat = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])

        def make_geom_env(hits, pos, lin_vel_b):
            robot = SimpleNamespace(data=SimpleNamespace(
                root_link_pos_w=pos,
                root_link_quat_w=quat_flat,
                root_link_lin_vel_b=lin_vel_b,
            ))
            sensor = SimpleNamespace(data=SimpleNamespace(hit_pos_w=hits))
            return SimpleNamespace(scene={'robot': robot, 'him_base_height_scan': sensor})

        # 1) On flat ground (step_boost == 0), both terms equal their symmetric baselines identically.
        flat_hits = torch.stack((xs, ys, torch.zeros_like(xs)), dim=-1).unsqueeze(0).expand(2, -1, -1)
        pos_flat = torch.tensor([[0.0, 0.0, 0.35], [0.0, 0.0, 0.25]])  # dh = +0.05, -0.05
        vel_flat = torch.tensor([[0.0, 0.0, 0.40], [0.0, 0.0, -0.40]])
        flat_env = make_geom_env(flat_hits, pos_flat, vel_flat)
        torch.testing.assert_close(
            rewards.base_step_protected_height_l2(
                flat_env, 0.30, 'him_base_height_scan',
                step_upper_scale=0.15, step_lower_scale=1.40, step_scale_ref=0.020,
            ),
            torch.tensor([0.0025, 0.0025]),
        )
        torch.testing.assert_close(
            rewards.step_protected_vertical_velocity_l2(flat_env),
            torch.tensor([0.16, 0.16]),
        )

        # 2) On a discrete step riser (step_boost >= 0.020), upper heave is relaxed 0.15x and lower sag reinforced 1.40x.
        riser_z = torch.where(xs > 0.15, torch.full_like(xs, 0.18), torch.zeros_like(xs))
        step_hits = torch.stack((xs, ys, riser_z), dim=-1).unsqueeze(0).expand(2, -1, -1)
        step_env_probe = make_geom_env(step_hits, torch.tensor([[0.0, 0.0, 0.35], [0.0, 0.0, 0.35]]), vel_flat)
        center_w, normal_w, step_boost = rewards._step_protected_terrain_frame(
            step_env_probe, 'him_base_height_scan',
            max_pitch_slope=0.80, max_roll_slope=0.58, roughness_roll_scale=0.095,
            step_deadzone=0.016, step_boost_gain=1.35, step_max_boost=0.105,
            step_quantile=0.90, use_true_plane_protrusion=True,
        )
        self.assertGreaterEqual(float(step_boost[0]), 0.020)
        delta_z = 0.04
        target_p = center_w + (0.30 + step_boost)[:, None] * normal_w
        pos_step = torch.stack((target_p[0] + delta_z * normal_w[0], target_p[1] - delta_z * normal_w[1]), dim=0)
        step_env = make_geom_env(step_hits, pos_step, vel_flat)
        torch.testing.assert_close(
            rewards.base_step_protected_height_l2(
                step_env, 0.30, 'him_base_height_scan',
                max_pitch_slope=0.80, max_roll_slope=0.58, roughness_roll_scale=0.095,
                step_deadzone=0.016, step_boost_gain=1.35, step_max_boost=0.105,
                step_quantile=0.90, use_true_plane_protrusion=True,
                step_upper_scale=0.15, step_lower_scale=1.40, step_scale_ref=0.020,
            ),
            torch.tensor([0.15 * (delta_z ** 2), 1.40 * (delta_z ** 2)]),
            atol=1e-5, rtol=1e-5,
        )
        torch.testing.assert_close(
            rewards.step_protected_vertical_velocity_l2(step_env),
            torch.tensor([0.15 * 0.16, 1.0 * 0.16]),
            atol=1e-5, rtol=1e-5,
        )

        # Invalid step scaling params raise ValueError.
        for bad_kw in ({'step_upper_scale': -0.1}, {'step_lower_scale': -0.1}, {'step_scale_ref': 0.0}):
            with self.assertRaises(ValueError):
                rewards.base_step_protected_height_l2(flat_env, 0.30, 'him_base_height_scan', **bad_kw)
        for bad_kw in ({'step_upward_scale': -0.1}, {'step_upward_scale': 1.2}, {'step_scale_ref': 0.0}):
            with self.assertRaises(ValueError):
                rewards.step_protected_vertical_velocity_l2(flat_env, **bad_kw)

        # 3) planar_stall_penalty with reverse_penalty_gain=0.60: same for forward/stall, strictly higher on 180-deg reverse escape.
        cmds = torch.zeros(3, 3)
        vels = torch.zeros(3, 3)
        stall_env = SimpleNamespace(
            command_manager=SimpleNamespace(get_command=lambda _: cmds),
            scene={'robot': SimpleNamespace(data=SimpleNamespace(
                root_link_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 3),
                root_link_lin_vel_b=vels,
            ))},
        )
        stall_term = rewards.planar_stall_penalty(
            RewardTermCfg(func=rewards.planar_stall_penalty, weight=-0.58,
                          params={'asset_cfg': SceneEntityCfg('robot')}),
            stall_env,
        )
        stall_term(stall_env, 'twist')  # init anchor yaw=0
        cmds[:] = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        vels[:] = torch.tensor([[0.62, 0.0, 0.0], [0.0, 0.0, 0.0], [-0.62, 0.0, 0.0]])  # v_gate = min(1.10, 0.62) = 0.62
        stall_base = stall_term(stall_env, 'twist', target_speed_cap=1.10, target_speed_frac=0.62, reverse_penalty_gain=0.0)
        stall_rev = stall_term(stall_env, 'twist', target_speed_cap=1.10, target_speed_frac=0.62, reverse_penalty_gain=0.60)
        torch.testing.assert_close(stall_base, torch.tensor([0.0, 1.0, 1.0]))
        torch.testing.assert_close(stall_rev, torch.tensor([0.0, 1.0, 1.60]))
        with self.assertRaises(ValueError):
            stall_term(stall_env, 'twist', reverse_penalty_gain=-0.1)

        # 4) Round-trip v19 -> v18 -> v14 -> legacy -> v19 matches identically.
        apply_him_reward_profile(v19_cfg, 'paper_stable_rest_laplace_v18')
        self.assertEqual(v18_snap, configuration_snapshot(v19_cfg))
        apply_him_reward_profile(v19_cfg, 'paper_stable_rest_laplace_v17')
        self.assertEqual(v17_snap, configuration_snapshot(v19_cfg))
        apply_him_reward_profile(v19_cfg, 'paper_stable_rest_laplace_v14')
        self.assertEqual(v14_snap, configuration_snapshot(v19_cfg))
        apply_him_reward_profile(v19_cfg, 'legacy')
        self.assertEqual(legacy_snap, configuration_snapshot(v19_cfg))
        apply_him_reward_profile(v19_cfg, 'paper_stable_rest_laplace_v19')
        self.assertEqual(v19_snap, configuration_snapshot(v19_cfg))

    def test_v20_clean_diagonal_trot_and_actor_recent6_pool3_reflex(self):
        import yaml
        from src.benchmarks.blind_loco.policy import load_policy
        from src.tasks.velocity.rl.himactor import _temporal_pool_branch

        legacy_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='legacy'))
        v14_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v14'))
        v17_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v17'))
        v19_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v19'))
        v20_cfg = HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v20')
        v20_snap = configuration_snapshot(v20_cfg)

        # 1) Reward contracts for v20: clean v17 diagonal-trot base + -0.25 vz + v19 U-turn closure.
        self.assertNotIn('grounded_support', v20_cfg.rewards)
        self.assertEqual(v20_cfg.rewards['vertical_velocity_l2'].func, rewards.vertical_velocity_l2)
        self.assertEqual(v20_cfg.rewards['vertical_velocity_l2'].weight, -0.25)
        self.assertEqual(v20_cfg.rewards['track_linear_velocity'].params['min_heading_gate'], 0.0)
        self.assertEqual(v20_cfg.rewards['planar_stall_penalty'].params['reverse_penalty_gain'], 0.60)
        self.assertEqual(v20_cfg.rewards['base_height_l2'].params['roughness_roll_scale'], 0.065)
        self.assertEqual(v20_cfg.rewards['base_height_l2'].params.get('step_boost_gain', 1.0), 1.0)
        self.assertNotIn('step_upper_scale', v20_cfg.rewards['base_height_l2'].params)
        self.assertNotIn('step_lower_scale', v20_cfg.rewards['base_height_l2'].params)
        self.assertEqual(v20_cfg.rewards['body_orientation_l2'].params['roughness_roll_scale'], 0.065)

        # Exact round-trip v20 -> v19 -> v20 -> v17 -> v14 -> legacy -> v20.
        apply_him_reward_profile(v20_cfg, 'paper_stable_rest_laplace_v19')
        self.assertEqual(v19_snap, configuration_snapshot(v20_cfg))
        apply_him_reward_profile(v20_cfg, 'paper_stable_rest_laplace_v20')
        self.assertEqual(v20_snap, configuration_snapshot(v20_cfg))
        apply_him_reward_profile(v20_cfg, 'paper_stable_rest_laplace_v17')
        self.assertEqual(v17_snap, configuration_snapshot(v20_cfg))
        apply_him_reward_profile(v20_cfg, 'paper_stable_rest_laplace_v14')
        self.assertEqual(v14_snap, configuration_snapshot(v20_cfg))
        apply_him_reward_profile(v20_cfg, 'legacy')
        self.assertEqual(legacy_snap, configuration_snapshot(v20_cfg))
        apply_him_reward_profile(v20_cfg, 'paper_stable_rest_laplace_v20')
        self.assertEqual(v20_snap, configuration_snapshot(v20_cfg))

        # 2) recent6_pool3 reflex branch: unblurred 6-frame kinematics, grad split, export & pool6 compat.
        with self.assertRaises(ValueError):
            HIMEncoder(
                input_dim=47, history_length=ACTOR_HISTORY_LENGTH,
                actor_temporal_channels=16, actor_temporal_dim=8,
                actor_temporal_mode='bad_mode',
            )

        torch.manual_seed(615)
        pool6_enc = HIMEncoder(
            input_dim=47, history_length=ACTOR_HISTORY_LENGTH,
            hidden_dims=SOURCE_ENCODER_HIDDEN_DIMS, predict_velocity=True,
            decouple_velocity_estimator=True, velocity_conv_channels=VELOCITY_CONV_CHANNELS,
            velocity_conv_dilations=VELOCITY_CONV_DILATIONS, velocity_hidden_dims=VELOCITY_HIDDEN_DIMS,
            actor_temporal_channels=64, actor_temporal_dim=32,
        )
        self.assertEqual(pool6_enc.actor_temporal_mode, 'pool6')
        obs_base = TensorDict({
            'actor': torch.randn(3, ACTOR_HISTORY_LENGTH, 47),
            'critic': torch.randn(3, 64),
            'target_encoder': torch.cat((torch.randn(3, 42), torch.randn(3, 3)), -1),
            'velocity': torch.randn(3, 3),
        }, batch_size=[3])

        cfg_pool6 = asdict(unitree_go2_him_runner_cfg())
        cfg_pool6['num_steps_per_env'] = 2
        for k in ('actor', 'critic'):
            cfg_pool6[k]['hidden_dims'] = (32, 16)
        cfg_pool6['algorithm']['source_encoder'].update(
            hidden_dims=list(SOURCE_ENCODER_HIDDEN_DIMS),
            decouple_velocity_estimator=True,
            velocity_conv_channels=VELOCITY_CONV_CHANNELS,
            velocity_conv_dilations=list(VELOCITY_CONV_DILATIONS),
            velocity_hidden_dims=list(VELOCITY_HIDDEN_DIMS),
            actor_temporal_channels=64,
            actor_temporal_dim=32,
        )
        cfg_pool6['algorithm']['target_encoder']['hidden_dims'] = [64, 32]
        cfg_pool6['algorithm'].update(num_learning_epochs=1, num_mini_batches=1, num_prototypes=16)
        alg_pool6 = HIM_PPO.construct_algorithm(obs_base, SimpleNamespace(num_envs=3, num_actions=12), cfg_pool6, 'cpu')
        self.assertEqual(alg_pool6.actor.temporal_mlp[0].in_features, 6 * 47)
        self.assertEqual(alg_pool6.actor.policy_input_dim, 47 + 3 + 16 + 32)
        with self.assertRaises(ValueError):
            _temporal_pool_branch(
                obs_base['actor'], alg_pool6.actor.obs_normalizer, ACTOR_HISTORY_LENGTH, 47,
                alg_pool6.actor.temporal_mlp, mode='bad_mode',
            )

        cfg = asdict(unitree_go2_him_runner_cfg())
        cfg['num_steps_per_env'] = 2
        for k in ('actor', 'critic'):
            cfg[k]['hidden_dims'] = (32, 16)
        cfg['algorithm']['source_encoder'].update(
            hidden_dims=list(SOURCE_ENCODER_HIDDEN_DIMS),
            decouple_velocity_estimator=True,
            velocity_conv_channels=VELOCITY_CONV_CHANNELS,
            velocity_conv_dilations=list(VELOCITY_CONV_DILATIONS),
            velocity_hidden_dims=list(VELOCITY_HIDDEN_DIMS),
            actor_temporal_channels=256,
            actor_temporal_dim=128,
            actor_temporal_mode='recent6_pool3',
        )
        cfg['algorithm']['target_encoder']['hidden_dims'] = [64, 32]
        cfg['algorithm'].update(num_learning_epochs=1, num_mini_batches=1, num_prototypes=16)
        alg = HIM_PPO.construct_algorithm(obs_base, SimpleNamespace(num_envs=3, num_actions=12), cfg, 'cpu')
        self.assertEqual(alg.source_encoder.actor_temporal_mode, 'recent6_pool3')
        self.assertEqual(alg.actor.actor_temporal_mode, 'recent6_pool3')
        self.assertEqual(alg.actor.temporal_mlp[0].in_features, 9 * 47)
        self.assertEqual(alg.actor.policy_input_dim, 47 + 3 + 16 + 128)

        # Unblurred t-3 / t-4 response even with identical 6-frame mean, while source_encoder & TCN stay fixed.
        hist_a = obs_base['actor'].clone()
        hist_b = hist_a.clone()
        hist_b[:, -4, :] += 2.5   # t-3
        hist_b[:, -5, :] -= 2.5   # t-4 (net delta in mean(t-5..t) is zero!)
        with torch.inference_mode():
            _, temp_a = alg.actor._compute_temporal_features(hist_a)
            _, temp_b = alg.actor._compute_temporal_features(hist_b)
        self.assertGreater((temp_a - temp_b).abs().max().item(), 1e-2)

        # Gradient isolation between PPO temporal_mlp and auxiliary source_encoder.
        alg.ppo_optimizer.zero_grad()
        alg.encoder_optimizer.zero_grad()
        loss_ppo = alg.actor(obs_base).square().mean()
        loss_ppo.backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().max() > 0 for p in alg.actor.temporal_mlp.parameters()))
        for p in alg.source_encoder.parameters():
            self.assertIsNone(p.grad)
        alg.ppo_optimizer.zero_grad()

        vel_pred, lat_src = alg.source_encoder.encode(obs_base['actor'])
        aux_loss = torch.nn.functional.mse_loss(vel_pred, obs_base['velocity']) + (lat_src @ alg.prototypes.T).sum()
        aux_loss.backward()
        for p in alg.actor.temporal_mlp.parameters():
            self.assertIsNone(p.grad)
        alg.encoder_optimizer.zero_grad()

        # Strict load_policy() & TorchScript export parity for both legacy pool6 (no mode key) and recent6_pool3.
        with TemporaryDirectory() as name:
            run_dir = Path(name)
            (run_dir / 'params').mkdir(parents=True)
            agent_yaml = asdict(unitree_go2_him_runner_cfg())
            agent_yaml['actor']['hidden_dims'] = [32, 16]
            agent_yaml['algorithm']['source_encoder']['hidden_dims'] = list(SOURCE_ENCODER_HIDDEN_DIMS)
            agent_yaml['algorithm']['source_encoder']['decouple_velocity_estimator'] = True
            agent_yaml['algorithm']['source_encoder']['velocity_conv_channels'] = VELOCITY_CONV_CHANNELS
            agent_yaml['algorithm']['source_encoder']['velocity_conv_dilations'] = list(VELOCITY_CONV_DILATIONS)
            agent_yaml['algorithm']['source_encoder']['velocity_hidden_dims'] = list(VELOCITY_HIDDEN_DIMS)
            agent_yaml['algorithm']['source_encoder']['actor_temporal_channels'] = 256
            agent_yaml['algorithm']['source_encoder']['actor_temporal_dim'] = 128
            agent_yaml['algorithm']['source_encoder']['actor_temporal_mode'] = 'recent6_pool3'
            (run_dir / 'params/agent.yaml').write_text(yaml.safe_dump(agent_yaml))
            ckpt_path = run_dir / 'model_0.pt'
            torch.save(alg.save(), ckpt_path)
            loaded_actor, hist_len, _ = load_policy(ckpt_path, 'cpu')
            self.assertEqual(hist_len, ACTOR_HISTORY_LENGTH)
            self.assertEqual(loaded_actor.actor_temporal_mode, 'recent6_pool3')
            self.assertEqual(loaded_actor.policy_input_dim, 47 + 3 + 16 + 128)
            test_hist = torch.randn(2, ACTOR_HISTORY_LENGTH, 47)
            with torch.inference_mode():
                expected_act = loaded_actor(TensorDict({'actor': test_hist}, batch_size=[2]))
                traced = torch.jit.trace(loaded_actor.as_onnx().eval(), (test_hist,))
                exported_act = traced(test_hist)
            torch.testing.assert_close(exported_act, expected_act, rtol=1e-5, atol=1e-5)

            # Backward-compatible load_policy() when agent.yaml omits actor_temporal_mode (pool6).
            agent_yaml['algorithm']['source_encoder'].pop('actor_temporal_mode')
            agent_yaml['algorithm']['source_encoder']['actor_temporal_channels'] = 64
            agent_yaml['algorithm']['source_encoder']['actor_temporal_dim'] = 32
            (run_dir / 'params/agent.yaml').write_text(yaml.safe_dump(agent_yaml))
            ckpt_pool6 = run_dir / 'model_pool6.pt'
            torch.save(alg_pool6.save(), ckpt_pool6)
            loaded_old, _, _ = load_policy(ckpt_pool6, 'cpu')
            self.assertEqual(loaded_old.actor_temporal_mode, 'pool6')
            self.assertEqual(loaded_old.temporal_mlp[0].in_features, 6 * 47)

    def test_push_planar_only_and_episode_length_contract(self):
        from dataclasses import replace

        default_cfg = HIMloco_Go2_LPACRL_env_cfg()
        self.assertEqual(tuple(default_cfg.events['push_robot'].interval_range_s), (5.0, 6.0))
        self.assertEqual(
            set(default_cfg.events['push_robot'].params['velocity_range']),
            {'x', 'y', 'z', 'roll', 'pitch', 'yaw'},
        )
        self.assertEqual(default_cfg.episode_length_s, 20.0)

        planar_cfg = replace(
            default_cfg,
            episode_length_s=EPISODE_LENGTH_S,
            push_interval_s=PUSH_INTERVAL_S,
            push_planar_only=PUSH_PLANAR_ONLY,
        )
        self.assertEqual(planar_cfg.episode_length_s, EPISODE_LENGTH_S)
        self.assertEqual(tuple(planar_cfg.events['push_robot'].interval_range_s), PUSH_INTERVAL_S)
        self.assertEqual(set(planar_cfg.events['push_robot'].params['velocity_range']), {'x', 'y'})
        planar_cfg.validate_task_geometry()
        custom_interval_cfg = replace(default_cfg, push_interval_s=(8.0, 12.0), push_planar_only=True)
        self.assertEqual(tuple(custom_interval_cfg.events['push_robot'].interval_range_s), (8.0, 12.0))
        self.assertEqual(set(custom_interval_cfg.events['push_robot'].params['velocity_range']), {'x', 'y'})

        short_cfg = replace(
            default_cfg,
            episode_length_s=10.0,
            push_interval_s=PUSH_INTERVAL_S,
            push_planar_only=PUSH_PLANAR_ONLY,
        )
        self.assertEqual(short_cfg.episode_length_s, 10.0)
        short_cfg.validate_task_geometry()

        for bad_interval in ((0.0, 5.0), (10.0, 5.0), (5.0,), (float('nan'), 8.0), (True, 8.0)):
            with self.assertRaises(ValueError):
                replace(default_cfg, push_interval_s=bad_interval)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            replace(default_cfg, push_planar_only='yes')  # type: ignore[arg-type]

    def test_v21_clean_diagonal_trot_and_round_trip(self):
        legacy_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='legacy'))
        v14_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v14'))
        v17_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v17'))
        v19_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v19'))
        v20_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v20'))
        v21_cfg = HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v21')
        v21_snap = configuration_snapshot(v21_cfg)

        self.assertNotIn('grounded_support', v21_cfg.rewards)
        self.assertEqual(v21_cfg.rewards['vertical_velocity_l2'].func, rewards.vertical_velocity_l2)
        self.assertEqual(v21_cfg.rewards['vertical_velocity_l2'].weight, -0.25)
        self.assertEqual(v21_cfg.rewards['track_linear_velocity'].params['min_heading_gate'], 0.10)
        self.assertEqual(v21_cfg.rewards['planar_stall_penalty'].params.get('reverse_penalty_gain', 0.0), 0.0)
        self.assertEqual(v21_cfg.rewards['base_height_l2'].params['roughness_roll_scale'], 0.065)
        self.assertEqual(v21_cfg.rewards['base_height_l2'].params.get('step_boost_gain', 1.0), 1.0)
        self.assertNotIn('step_upper_scale', v21_cfg.rewards['base_height_l2'].params)
        self.assertNotIn('step_lower_scale', v21_cfg.rewards['base_height_l2'].params)
        self.assertEqual(v21_cfg.rewards['body_orientation_l2'].params['roughness_roll_scale'], 0.065)

        for target_profile, expected_snap in (
            ('paper_stable_rest_laplace_v20', v20_snap),
            ('paper_stable_rest_laplace_v19', v19_snap),
            ('paper_stable_rest_laplace_v17', v17_snap),
            ('paper_stable_rest_laplace_v14', v14_snap),
            ('legacy', legacy_snap),
            ('paper_stable_rest_laplace_v21', v21_snap),
        ):
            apply_him_reward_profile(v21_cfg, target_profile)
            self.assertEqual(expected_snap, configuration_snapshot(v21_cfg))

    def test_v22_linear_hinge_and_heading_drift_barrier_and_round_trip(self):
        # 1) linear_weight=0 preserves multiscale kernel identically; >0 adds bounded constant slope.
        cmds = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.5, 0.0, 0.0]])
        env = SimpleNamespace(
            command_manager=SimpleNamespace(get_command=lambda _: cmds),
            scene={'robot': SimpleNamespace(data=SimpleNamespace(
                root_link_lin_vel_b=torch.zeros_like(cmds),
                root_link_ang_vel_b=torch.zeros_like(cmds),
            ))},
        )
        base = rewards.track_planar_velocity_multiscale(
            env, fine_std=0.16, mid_std=0.48, coarse_std=1.20,
            fine_weight=0.40, mid_weight=0.26, command_name='twist',
        )
        same = rewards.track_planar_velocity_multiscale(
            env, fine_std=0.16, mid_std=0.48, coarse_std=1.20,
            fine_weight=0.40, mid_weight=0.26, linear_weight=0.0, linear_max_err=2.60, command_name='twist',
        )
        torch.testing.assert_close(same, base)

        hinge = rewards.track_planar_velocity_multiscale(
            env, fine_std=0.16, mid_std=0.48, coarse_std=1.20,
            fine_weight=0.40, mid_weight=0.26, linear_weight=0.34, linear_max_err=2.60, command_name='twist',
        )
        self.assertTrue(torch.isclose(hinge[0], torch.tensor(1.0)))
        self.assertTrue(bool((hinge >= 0.0).all() and (hinge <= 1.0).all()))
        self.assertGreater(float(hinge[0]), float(hinge[1]))
        self.assertGreater(float(hinge[1]), float(hinge[2]))
        self.assertGreater(float(hinge[2]), float(hinge[3]))
        # Between e=1.0 and e=2.0, the linear hinge contributes linear_weight * (1.0 / 2.60) ~ 0.1308 delta.
        self.assertGreater(float(hinge[1] - hinge[2]), float(base[1] - base[2]) + 0.04)

        for bad_kw in (
            {'linear_weight': -0.1},
            {'fine_weight': 0.50, 'mid_weight': 0.30, 'linear_weight': 0.25},
            {'linear_weight': 0.34, 'linear_max_err': 0.0},
            {'linear_weight': 0.34, 'linear_max_err': float('nan')},
        ):
            with self.assertRaises(ValueError):
                rewards.track_planar_velocity_multiscale(
                    env, fine_std=0.16, mid_std=0.48, coarse_std=1.20, command_name='twist',
                    **({'fine_weight': 0.40, 'mid_weight': 0.26} | bad_kw),
                )

        # 2) Pure C^1 heading_drift_penalty: 0 at rest / turning / within deadzone (even moving backward),
        # quadratic beyond heading_deadzone, capped at max_excess**2, and resets cleanly.
        from mjlab.managers.reward_manager import RewardTermCfg
        from mjlab.managers.scene_entity_config import SceneEntityCfg
        cmds_h = torch.zeros(5, 3)
        quats_h = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 5)
        vels_h = torch.zeros(5, 3)
        h_env = SimpleNamespace(
            command_manager=SimpleNamespace(get_command=lambda _: cmds_h),
            scene={'robot': SimpleNamespace(data=SimpleNamespace(
                root_link_quat_w=quats_h,
                root_link_lin_vel_b=vels_h,
            ))},
        )
        h_term = rewards.heading_drift_penalty(
            RewardTermCfg(func=rewards.heading_drift_penalty, weight=-1.20,
                          params={'asset_cfg': SceneEntityCfg('robot')}),
            h_env,
        )
        h_term(h_env, 'twist')  # init anchor yaw=0 for all 5 envs
        # Env0: standing; Env1: active yaw turn despite 90-deg heading change; Env2: straight cmd within 0.40 deadzone + backward vel;
        # Env3: straight cmd at 0.75 rad -> ((0.75-0.40)/0.70)^2 = 0.25; Env4: 180-deg U-turn (pi) -> capped at max_excess^2 = 4.0.
        cmds_h[:] = torch.tensor([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.5],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ])
        vels_h[2, 0] = -0.80  # backward oscillation with zero heading drift incurs ZERO penalty
        for idx, yaw in enumerate((1.2, 1.5, 0.35, 0.75, math.pi)):
            quats_h[idx] = torch.tensor([math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)])
        out_h = h_term(h_env, 'twist', command_threshold=0.10, yaw_cmd_threshold=0.05,
                       heading_deadzone=0.40, heading_scale=0.70, max_excess=2.0)
        torch.testing.assert_close(out_h, torch.tensor([0.0, 0.0, 0.0, 0.25, 4.0]), atol=1e-5, rtol=1e-5)

        h_term.reset(torch.tensor([3]))
        out_after_reset = h_term(h_env, 'twist', command_threshold=0.10, yaw_cmd_threshold=0.05,
                                 heading_deadzone=0.40, heading_scale=0.70, max_excess=2.0)
        self.assertAlmostEqual(float(out_after_reset[3]), 0.0, places=6)
        self.assertAlmostEqual(float(out_after_reset[4]), 4.0, places=5)

        with self.assertRaises(ValueError):
            h_term(h_env, 'twist', heading_scale=0.0)
        with self.assertRaises(ValueError):
            h_term(h_env, 'twist', heading_deadzone=-0.1)
        with self.assertRaises(ValueError):
            h_term(h_env, 'twist', max_excess=0.0)

        # 3) Profile parameter checks and lossless round-trip across v22 <-> v21 <-> v17 <-> v14 <-> legacy.
        legacy_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='legacy'))
        v14_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v14'))
        v17_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v17'))
        v21_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v21'))
        v22_cfg = HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v22')
        v22_snap = configuration_snapshot(v22_cfg)

        self.assertNotIn('grounded_support', v22_cfg.rewards)
        self.assertNotIn('nonfoot_terrain_touch', v22_cfg.rewards)
        self.assertEqual(v22_cfg.rewards['track_linear_velocity'].weight, 3.40)
        self.assertEqual(v22_cfg.rewards['track_linear_velocity'].params['linear_weight'], 0.34)
        self.assertEqual(v22_cfg.rewards['track_linear_velocity'].params['linear_max_err'], 2.60)
        self.assertEqual(v22_cfg.rewards['track_linear_velocity'].params['min_heading_gate'], 0.10)
        self.assertEqual(v22_cfg.rewards['track_angular_velocity'].weight, 1.28)
        self.assertEqual(v22_cfg.rewards['track_angular_velocity'].params['gate_full_speed'], 0.70)
        self.assertEqual(v22_cfg.rewards['planar_stall_penalty'].params['min_cmd_speed'], 0.15)
        self.assertEqual(v22_cfg.rewards['planar_stall_penalty'].params['full_cmd_speed'], 0.50)
        self.assertEqual(v22_cfg.rewards['planar_stall_penalty'].params['reverse_penalty_gain'], 0.0)
        self.assertEqual(v22_cfg.rewards['heading_drift_penalty'].func, rewards.heading_drift_penalty)
        self.assertEqual(v22_cfg.rewards['heading_drift_penalty'].weight, -1.20)
        self.assertEqual(v22_cfg.rewards['vertical_velocity_l2'].weight, -0.25)
        self.assertEqual(v22_cfg.rewards['is_terminated'].weight, -240.0)

        for target_profile, expected_snap in (
            ('paper_stable_rest_laplace_v21', v21_snap),
            ('paper_stable_rest_laplace_v17', v17_snap),
            ('paper_stable_rest_laplace_v14', v14_snap),
            ('legacy', legacy_snap),
            ('paper_stable_rest_laplace_v22', v22_snap),
        ):
            apply_him_reward_profile(v22_cfg, target_profile)
            self.assertEqual(expected_snap, configuration_snapshot(v22_cfg))

    def test_paper_stable_rest_laplace_v23_profile_and_round_trip(self):
        legacy_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='legacy'))
        v14_cfg = HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v14')
        v14_snap = configuration_snapshot(v14_cfg)
        v21_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v21'))
        v22_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v22'))
        v23_cfg = HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v23')
        v23_snap = configuration_snapshot(v23_cfg)

        for absent in ('heading_drift_penalty', 'grounded_support', 'nonfoot_terrain_touch'):
            self.assertNotIn(absent, v23_cfg.rewards)
        lin = v23_cfg.rewards['track_linear_velocity']
        self.assertEqual(lin.weight, 2.95)
        self.assertNotIn('linear_weight', lin.params)
        self.assertEqual(lin.params['fine_std'], 0.15)
        self.assertEqual(lin.params['mid_std'], 0.44)
        self.assertEqual(lin.params['coarse_std'], 1.20)
        self.assertEqual(lin.params['fine_weight'], 0.45)
        self.assertEqual(lin.params['mid_weight'], 0.35)

        ang = v23_cfg.rewards['track_angular_velocity']
        self.assertEqual(ang.weight, 1.24)
        self.assertEqual(ang.params['std'], 0.24)
        self.assertEqual(ang.params['gate_full_speed'], 0.70)
        self.assertEqual(v23_cfg.rewards['terrain_progress'].weight, 0.54)
        self.assertEqual(v23_cfg.rewards['vertical_velocity_l2'].func, rewards.vertical_velocity_l2)
        self.assertEqual(v23_cfg.rewards['vertical_velocity_l2'].weight, -0.25)
        self.assertEqual(v23_cfg.rewards['base_height_l2'].params['step_boost_gain'], 1.15)
        self.assertEqual(v23_cfg.rewards['base_height_l2'].params['step_max_boost'], 0.115)
        self.assertEqual(v23_cfg.rewards['base_height_l2'].params['step_upper_scale'], 0.25)
        self.assertEqual(v23_cfg.rewards['base_height_l2'].params['step_lower_scale'], 1.50)
        self.assertEqual(v23_cfg.rewards['base_height_l2'].params['step_scale_ref'], 0.020)
        self.assertEqual(v23_cfg.rewards['foot_clearance'].params['step_clearance_gain'], 0.90)
        self.assertEqual(v23_cfg.rewards['foot_clearance'].params['step_boost_gain'], 1.15)
        self.assertEqual(v23_cfg.rewards['foot_clearance'].params['step_max_boost'], 0.115)
        self.assertEqual(v23_cfg.rewards['is_terminated'].weight, -230.0)

        # Verify v=0 stall reward at e=0.85 m/s (stairs_A speed) is strictly lower than v14.
        cmds_s = torch.tensor([[0.85, 0.0, 0.0]])
        env_s = SimpleNamespace(
            command_manager=SimpleNamespace(get_command=lambda _: cmds_s),
            scene={'robot': SimpleNamespace(data=SimpleNamespace(
                root_link_lin_vel_b=torch.zeros_like(cmds_s),
                root_link_ang_vel_b=torch.zeros_like(cmds_s),
            ))},
        )
        p14 = v14_cfg.rewards['track_linear_velocity'].params
        p23 = lin.params
        r14 = v14_cfg.rewards['track_linear_velocity'].weight * float(
            rewards.track_planar_velocity_multiscale(
                env_s, fine_std=p14['fine_std'], mid_std=p14['mid_std'], coarse_std=p14['coarse_std'],
                fine_weight=p14['fine_weight'], mid_weight=p14['mid_weight'], command_name='twist',
            )[0]
        )
        r23 = lin.weight * float(
            rewards.track_planar_velocity_multiscale(
                env_s, fine_std=p23['fine_std'], mid_std=p23['mid_std'], coarse_std=p23['coarse_std'],
                fine_weight=p23['fine_weight'], mid_weight=p23['mid_weight'], command_name='twist',
            )[0]
        )
        self.assertLess(r23, 0.505)
        self.assertGreater(r14, 0.525)
        self.assertLess(r23, r14)

        for target_profile, expected_snap in (
            ('paper_stable_rest_laplace_v22', v22_snap),
            ('paper_stable_rest_laplace_v21', v21_snap),
            ('paper_stable_rest_laplace_v14', v14_snap),
            ('legacy', legacy_snap),
            ('paper_stable_rest_laplace_v23', v23_snap),
        ):
            apply_him_reward_profile(v23_cfg, target_profile)
            self.assertEqual(expected_snap, configuration_snapshot(v23_cfg))

    def test_uturn_suppression_gate_zero_distortion_and_180_closure(self):
        from mjlab.managers.reward_manager import RewardTermCfg
        from mjlab.managers.scene_entity_config import SceneEntityCfg

        cmds = torch.tensor([
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.5],
            [0.0, 0.0, 0.0],
        ])
        quats = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 8)
        vels = torch.tensor([[0.60, 0.0, 0.0]] * 8)
        ang_vels = torch.tensor([[0.0, 0.0, 0.0]] * 8)
        ang_vels[6, 2] = 0.50
        env = SimpleNamespace(
            command_manager=SimpleNamespace(get_command=lambda _: cmds),
            scene={'robot': SimpleNamespace(data=SimpleNamespace(
                root_link_quat_w=quats,
                root_link_lin_vel_b=vels,
                root_link_ang_vel_b=ang_vels,
            ))},
        )
        lin_term = rewards.track_planar_velocity_heading_coupled(
            RewardTermCfg(func=rewards.track_planar_velocity_heading_coupled, weight=2.95,
                          params={'asset_cfg': SceneEntityCfg('robot')}),
            env,
        )
        yaw_term = rewards.track_yaw_velocity_anchor_gated(
            RewardTermCfg(func=rewards.track_yaw_velocity_anchor_gated, weight=1.26,
                          params={'asset_cfg': SceneEntityCfg('robot')}),
            env,
        )
        stall_term = rewards.planar_stall_penalty(
            RewardTermCfg(func=rewards.planar_stall_penalty, weight=-0.58,
                          params={'asset_cfg': SceneEntityCfg('robot')}),
            env,
        )
        # Initialize launch anchor at yaw=0.
        cmds_init = torch.zeros_like(cmds)
        env_init = SimpleNamespace(
            command_manager=SimpleNamespace(get_command=lambda _: cmds_init),
            scene=env.scene,
        )
        lin_term(env_init, fine_std=0.14, coarse_std=1.15, fine_weight=0.46, command_name='twist',
                 mid_std=0.42, mid_weight=0.34)
        yaw_term(env_init, std=0.26, command_name='twist')
        stall_term(env_init, 'twist')

        yaws = (0.0, 0.50, 1.25, 1.50, 1.75, math.pi, math.pi, math.pi)
        for i, yaw in enumerate(yaws):
            quats[i] = torch.tensor([math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)])
        vels[4, 0] = 1.0  # body-frame +1.0 sprint after >100-deg / 180-deg U-turn (downhill pit escape)
        vels[5, 0] = 1.0

        lin_base = lin_term(
            env, fine_std=0.14, coarse_std=1.15, fine_weight=0.46, command_name='twist',
            mid_std=0.42, mid_weight=0.34, zero_yaw_rate_deadzone=0.28, heading_deadzone=0.35,
            min_heading_gate=0.10,
        )
        lin_gated = lin_term(
            env, fine_std=0.14, coarse_std=1.15, fine_weight=0.46, command_name='twist',
            mid_std=0.42, mid_weight=0.34, zero_yaw_rate_deadzone=0.28, heading_deadzone=0.35,
            min_heading_gate=0.10, uturn_start_rad=1.25, uturn_full_rad=1.75,
        )
        yaw_base = yaw_term(
            env, std=0.26, command_name='twist', gate_ramp_speed=0.70, gate_full_speed=0.70,
            gate_speed_frac=0.75, stall_yaw_floor=0.25, heading_deadzone=0.35,
        )
        yaw_gated = yaw_term(
            env, std=0.26, command_name='twist', gate_ramp_speed=0.70, gate_full_speed=0.70,
            gate_speed_frac=0.75, stall_yaw_floor=0.25, heading_deadzone=0.35,
            uturn_start_rad=1.25, uturn_full_rad=1.75,
        )

        # Bit-for-bit identical for |delta_psi| <= 1.25, combined turns, and standing.
        for idx in (0, 1, 2, 6, 7):
            self.assertTrue(torch.equal(lin_gated[idx], lin_base[idx]))
            self.assertTrue(torch.equal(yaw_gated[idx], yaw_base[idx]))
        # Midpoint smoothstep t=0.5 -> exactly 0.5x.
        torch.testing.assert_close(lin_gated[3], 0.5 * lin_base[3], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(yaw_gated[3], 0.5 * yaw_base[3], atol=1e-6, rtol=1e-6)
        # Complete 180-deg arbitrage suppression (0.0 for both lin & yaw).
        for idx in (4, 5):
            self.assertEqual(float(lin_gated[idx]), 0.0)
            self.assertEqual(float(yaw_gated[idx]), 0.0)

        stall_val = -0.58 * float(stall_term(env, 'twist', target_speed_cap=1.05, target_speed_frac=0.62,
                                             heading_deadzone=0.35)[5])
        net_uturn = 2.95 * float(lin_gated[5]) + 1.26 * float(yaw_gated[5]) + stall_val
        self.assertAlmostEqual(net_uturn, -0.58, places=6)
        self.assertLess(net_uturn, 0.0)

        for bad_kw in (
            {'uturn_start_rad': 1.25, 'uturn_full_rad': None},
            {'uturn_start_rad': None, 'uturn_full_rad': 1.75},
            {'uturn_start_rad': 0.0, 'uturn_full_rad': 1.75},
            {'uturn_start_rad': 1.8, 'uturn_full_rad': 1.75},
            {'uturn_start_rad': 1.25, 'uturn_full_rad': 3.5},
        ):
            with self.assertRaises(ValueError):
                lin_term(env, fine_std=0.14, coarse_std=1.15, fine_weight=0.46, command_name='twist', **bad_kw)
            with self.assertRaises(ValueError):
                yaw_term(env, std=0.26, command_name='twist', **bad_kw)

    def test_paper_stable_rest_laplace_v24_profile_and_round_trip(self):
        legacy_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='legacy'))
        v14_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v14'))
        v21_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v21'))
        v23_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v23'))
        v24_cfg = HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v24')
        v24_snap = configuration_snapshot(v24_cfg)

        for absent in ('heading_drift_penalty', 'grounded_support', 'nonfoot_terrain_touch'):
            self.assertNotIn(absent, v24_cfg.rewards)
        lin = v24_cfg.rewards['track_linear_velocity']
        self.assertEqual(lin.weight, 2.95)
        self.assertEqual(lin.params['fine_std'], 0.14)
        self.assertEqual(lin.params['mid_std'], 0.42)
        self.assertEqual(lin.params['coarse_std'], 1.15)
        self.assertEqual(lin.params['uturn_start_rad'], 1.25)
        self.assertEqual(lin.params['uturn_full_rad'], 1.75)

        ang = v24_cfg.rewards['track_angular_velocity']
        self.assertEqual(ang.weight, 1.26)
        self.assertEqual(ang.params['std'], 0.26)
        self.assertEqual(ang.params['gate_ramp_speed'], 0.70)
        self.assertEqual(ang.params['gate_full_speed'], 0.70)
        self.assertEqual(ang.params['uturn_start_rad'], 1.25)
        self.assertEqual(ang.params['uturn_full_rad'], 1.75)

        self.assertEqual(v24_cfg.rewards['planar_stall_penalty'].params['target_speed_cap'], 1.05)
        self.assertEqual(v24_cfg.rewards['planar_stall_penalty'].params['target_speed_frac'], 0.62)
        self.assertEqual(v24_cfg.rewards['planar_stall_penalty'].params.get('reverse_penalty_gain', 0.0), 0.0)
        self.assertEqual(v24_cfg.rewards['vertical_velocity_l2'].func, rewards.vertical_velocity_l2)
        self.assertEqual(v24_cfg.rewards['vertical_velocity_l2'].weight, -0.25)
        self.assertNotIn('step_upper_scale', v24_cfg.rewards['base_height_l2'].params)
        self.assertNotIn('step_lower_scale', v24_cfg.rewards['base_height_l2'].params)
        self.assertEqual(v24_cfg.rewards['base_height_l2'].params.get('step_boost_gain', 1.0), 1.0)
        self.assertEqual(v24_cfg.rewards['foot_clearance'].weight, -0.115)
        self.assertEqual(v24_cfg.rewards['foot_clearance'].params['target_height'], 0.105)
        self.assertEqual(v24_cfg.rewards['foot_clearance'].params['step_clearance_gain'], 0.90)
        self.assertEqual(v24_cfg.rewards['is_terminated'].weight, -230.0)

        for target_profile, expected_snap in (
            ('paper_stable_rest_laplace_v23', v23_snap),
            ('paper_stable_rest_laplace_v21', v21_snap),
            ('paper_stable_rest_laplace_v14', v14_snap),
            ('legacy', legacy_snap),
            ('paper_stable_rest_laplace_v24', v24_snap),
        ):
            apply_him_reward_profile(v24_cfg, target_profile)
            self.assertEqual(expected_snap, configuration_snapshot(v24_cfg))

    def test_paper_stable_rest_laplace_v25_profile_and_round_trip(self):
        legacy_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='legacy'))
        v14_cfg = HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v14')
        v14_snap = configuration_snapshot(v14_cfg)
        v21_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v21'))
        v24_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v24'))
        v25_cfg = HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v25')
        v25_snap = configuration_snapshot(v25_cfg)

        for absent in ('heading_drift_penalty', 'grounded_support', 'nonfoot_terrain_touch'):
            self.assertNotIn(absent, v25_cfg.rewards)
        lin = v25_cfg.rewards['track_linear_velocity']
        self.assertEqual(lin.weight, 2.85)
        self.assertEqual(lin.params['fine_std'], 0.16)
        self.assertEqual(lin.params['mid_std'], 0.45)
        self.assertEqual(lin.params['coarse_std'], 1.18)
        self.assertEqual(lin.params['fine_weight'], 0.44)
        self.assertEqual(lin.params['mid_weight'], 0.35)
        self.assertEqual(lin.params['zero_yaw_rate_deadzone'], 0.35)
        self.assertEqual(lin.params['heading_deadzone'], 0.45)
        self.assertEqual(lin.params['uturn_start_rad'], 1.25)
        self.assertEqual(lin.params['uturn_full_rad'], 1.75)

        ang = v25_cfg.rewards['track_angular_velocity']
        self.assertEqual(ang.weight, 1.22)
        self.assertEqual(ang.params['std'], 0.25)
        self.assertEqual(ang.params['gate_ramp_speed'], 0.70)
        self.assertEqual(ang.params['gate_full_speed'], 0.70)
        self.assertEqual(ang.params['stall_yaw_floor'], 0.15)
        self.assertEqual(ang.params['heading_deadzone'], 0.45)
        self.assertEqual(ang.params['uturn_start_rad'], 1.25)
        self.assertEqual(ang.params['uturn_full_rad'], 1.75)

        prog = v25_cfg.rewards['terrain_progress']
        self.assertEqual(prog.weight, 0.54)
        self.assertEqual(prog.params['zero_yaw_rate_deadzone'], 0.35)
        self.assertEqual(prog.params['heading_deadzone'], 0.45)

        psp = v25_cfg.rewards['planar_stall_penalty']
        self.assertEqual(psp.weight, -0.75)
        self.assertEqual(psp.params['target_speed_cap'], 0.75)
        self.assertEqual(psp.params['target_speed_frac'], 0.60)
        self.assertEqual(psp.params['heading_deadzone'], 0.45)
        self.assertEqual(psp.params.get('reverse_penalty_gain', 0.0), 0.0)

        # Preserve v14 calm symmetric height/clearance/termination.
        self.assertEqual(v25_cfg.rewards['vertical_velocity_l2'].func, rewards.vertical_velocity_l2)
        self.assertEqual(v25_cfg.rewards['vertical_velocity_l2'].weight, -0.25)
        self.assertEqual(
            configuration_snapshot(v25_cfg.rewards['base_height_l2']),
            configuration_snapshot(v14_cfg.rewards['base_height_l2']),
        )
        self.assertEqual(v25_cfg.rewards['foot_clearance'].weight, -0.11)
        self.assertEqual(v25_cfg.rewards['foot_clearance'].params['target_height'], 0.102)
        self.assertEqual(v25_cfg.rewards['foot_clearance'].params['step_clearance_gain'], 0.80)
        self.assertEqual(v25_cfg.rewards['is_terminated'].weight, -225.0)

        # Verify both v=0 stairs freeze trap and 180-deg U-turn are strictly negative net reward on cmd=(0.85, 0, 0).
        from types import SimpleNamespace
        from mjlab.managers import SceneEntityCfg
        from mjlab.managers.reward_manager import RewardTermCfg
        cmds = torch.tensor([
            [0.85, 0.0, 0.0],   # 0: v=0 stationary freeze
            [0.85, 0.0, 0.0],   # 1: 180-deg U-turn sprint
            [0.85, 0.0, 0.0],   # 2: healthy forward gait (0.85, 0, 0)
        ])
        quats = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 3)
        vels = torch.tensor([
            [0.0, 0.0, 0.0],
            [0.85, 0.0, 0.0],
            [0.85, 0.0, 0.0],
        ])
        ang_vels = torch.zeros((3, 3))
        env = SimpleNamespace(
            command_manager=SimpleNamespace(get_command=lambda _: cmds),
            scene={'robot': SimpleNamespace(data=SimpleNamespace(
                root_link_quat_w=quats,
                root_link_lin_vel_b=vels,
                root_link_ang_vel_b=ang_vels,
            ))},
        )
        cmds_init = torch.zeros_like(cmds)
        env_init = SimpleNamespace(command_manager=SimpleNamespace(get_command=lambda _: cmds_init), scene=env.scene)
        lin_t = rewards.track_planar_velocity_heading_coupled(
            RewardTermCfg(func=rewards.track_planar_velocity_heading_coupled, weight=lin.weight, params=lin.params), env_init)
        yaw_t = rewards.track_yaw_velocity_anchor_gated(
            RewardTermCfg(func=rewards.track_yaw_velocity_anchor_gated, weight=ang.weight, params=ang.params), env_init)
        stall_t = rewards.planar_stall_penalty(
            RewardTermCfg(func=rewards.planar_stall_penalty, weight=psp.weight, params=psp.params), env_init)
        lin_kw = {k: v for k, v in lin.params.items()}
        yaw_kw = {k: v for k, v in ang.params.items()}
        psp_kw = {k: v for k, v in psp.params.items()}
        lin_t(env_init, **lin_kw)
        yaw_t(env_init, **yaw_kw)
        stall_t(env_init, **psp_kw)
        quats[1] = torch.tensor([0.0, 0.0, 0.0, 1.0])  # 180-deg U-turn after launch anchor=0
        r_lin = lin.weight * lin_t(env, **lin_kw)
        r_yaw = ang.weight * yaw_t(env, **yaw_kw)
        r_stall = psp.weight * stall_t(env, **psp_kw)
        net = r_lin + r_yaw + r_stall
        self.assertLess(float(net[0]), -0.05)   # v=0 freeze strictly negative (-0.119)
        self.assertAlmostEqual(float(net[1]), -0.75, places=6)  # 180-deg U-turn purely -0.75
        self.assertEqual(float(r_stall[2]), 0.0)  # zero tax on healthy moving gait

        for target_profile, expected_snap in (
            ('paper_stable_rest_laplace_v24', v24_snap),
            ('paper_stable_rest_laplace_v21', v21_snap),
            ('paper_stable_rest_laplace_v14', v14_snap),
            ('legacy', legacy_snap),
            ('paper_stable_rest_laplace_v25', v25_snap),
        ):
            apply_him_reward_profile(v25_cfg, target_profile)
            self.assertEqual(expected_snap, configuration_snapshot(v25_cfg))

    def test_paper_stable_rest_laplace_v26_profile_and_round_trip(self):
        legacy_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='legacy'))
        v14_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v14'))
        v24_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v24'))
        v25_cfg = HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v25')
        v25_snap = configuration_snapshot(v25_cfg)
        v26_cfg = HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v26')
        v26_snap = configuration_snapshot(v26_cfg)

        psp = v26_cfg.rewards['planar_stall_penalty']
        self.assertEqual(psp.weight, -0.75)
        self.assertEqual(psp.params['target_speed_cap'], 1.30)
        self.assertEqual(psp.params['target_speed_frac'], 0.65)
        self.assertEqual(
            configuration_snapshot(v26_cfg.rewards['track_linear_velocity']),
            configuration_snapshot(v25_cfg.rewards['track_linear_velocity']),
        )
        self.assertEqual(
            configuration_snapshot(v26_cfg.rewards['track_angular_velocity']),
            configuration_snapshot(v25_cfg.rewards['track_angular_velocity']),
        )
        self.assertEqual(
            configuration_snapshot(v26_cfg.rewards['base_height_l2']),
            configuration_snapshot(v25_cfg.rewards['base_height_l2']),
        )
        self.assertEqual(
            configuration_snapshot(v26_cfg.rewards['foot_clearance']),
            configuration_snapshot(v25_cfg.rewards['foot_clearance']),
        )
        for target_profile, expected_snap in (
            ('paper_stable_rest_laplace_v25', v25_snap),
            ('paper_stable_rest_laplace_v24', v24_snap),
            ('paper_stable_rest_laplace_v14', v14_snap),
            ('legacy', legacy_snap),
            ('paper_stable_rest_laplace_v26', v26_snap),
        ):
            apply_him_reward_profile(v26_cfg, target_profile)
            self.assertEqual(expected_snap, configuration_snapshot(v26_cfg))

    def test_paper_stable_rest_laplace_v27_profile_and_round_trip(self):
        legacy_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='legacy'))
        v14_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v14'))
        v24_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v24'))
        v25_cfg = HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v25')
        v25_snap = configuration_snapshot(v25_cfg)
        v26_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v26'))
        v27_cfg = HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v27')
        v27_snap = configuration_snapshot(v27_cfg)

        lin = v27_cfg.rewards['track_linear_velocity']
        ang = v27_cfg.rewards['track_angular_velocity']
        prog = v27_cfg.rewards['terrain_progress']
        psp = v27_cfg.rewards['planar_stall_penalty']
        fc = v27_cfg.rewards['foot_clearance']
        self.assertEqual(lin.weight, 3.05)
        self.assertEqual(lin.params['fine_std'], 0.16)
        self.assertEqual(lin.params['mid_std'], 0.45)
        self.assertEqual(lin.params['coarse_std'], 1.30)
        self.assertEqual(lin.params['fine_weight'], 0.42)
        self.assertEqual(lin.params['mid_weight'], 0.34)
        self.assertEqual(lin.params['yaw_err_deadzone'], 0.10)
        self.assertEqual(ang.weight, 1.38)
        self.assertEqual(ang.params['std'], 0.20)
        self.assertEqual(ang.params['gate_full_speed'], 0.70)
        self.assertEqual(prog.weight, 0.62)
        self.assertEqual(prog.params['yaw_err_deadzone'], 0.10)
        self.assertEqual(psp.weight, -0.88)
        self.assertEqual(psp.params['target_speed_cap'], 1.10)
        self.assertEqual(psp.params['target_speed_frac'], 0.62)
        self.assertEqual(fc.weight, -0.11)
        self.assertEqual(fc.params['target_height'], 0.102)
        self.assertEqual(fc.params['step_clearance_gain'], 0.88)
        self.assertEqual(v27_cfg.rewards['is_terminated'].weight, -235.0)
        self.assertEqual(
            configuration_snapshot(v27_cfg.rewards['base_height_l2']),
            configuration_snapshot(v25_cfg.rewards['base_height_l2']),
        )

        # Verify v=0 freeze trap and 180-deg U-turn are strictly negative net reward on cmd=(0.85, 0, 0).
        from types import SimpleNamespace
        from mjlab.managers.reward_manager import RewardTermCfg
        cmds = torch.tensor([
            [0.85, 0.0, 0.0],
            [0.85, 0.0, 0.0],
            [0.85, 0.0, 0.0],
        ])
        quats = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 3)
        vels = torch.tensor([
            [0.0, 0.0, 0.0],
            [0.85, 0.0, 0.0],
            [0.85, 0.0, 0.0],
        ])
        ang_vels = torch.zeros((3, 3))
        env = SimpleNamespace(
            command_manager=SimpleNamespace(get_command=lambda _: cmds),
            scene={'robot': SimpleNamespace(data=SimpleNamespace(
                root_link_quat_w=quats,
                root_link_lin_vel_b=vels,
                root_link_ang_vel_b=ang_vels,
            ))},
        )
        cmds_init = torch.zeros_like(cmds)
        env_init = SimpleNamespace(command_manager=SimpleNamespace(get_command=lambda _: cmds_init), scene=env.scene)
        lin_t = rewards.track_planar_velocity_heading_coupled(
            RewardTermCfg(func=rewards.track_planar_velocity_heading_coupled, weight=lin.weight, params=lin.params), env_init)
        yaw_t = rewards.track_yaw_velocity_anchor_gated(
            RewardTermCfg(func=rewards.track_yaw_velocity_anchor_gated, weight=ang.weight, params=ang.params), env_init)
        stall_t = rewards.planar_stall_penalty(
            RewardTermCfg(func=rewards.planar_stall_penalty, weight=psp.weight, params=psp.params), env_init)
        lin_kw = {k: v for k, v in lin.params.items()}
        yaw_kw = {k: v for k, v in ang.params.items()}
        psp_kw = {k: v for k, v in psp.params.items()}
        lin_t(env_init, **lin_kw)
        yaw_t(env_init, **yaw_kw)
        stall_t(env_init, **psp_kw)
        quats[1] = torch.tensor([0.0, 0.0, 0.0, 1.0])
        r_lin = lin.weight * lin_t(env, **lin_kw)
        r_yaw = ang.weight * yaw_t(env, **yaw_kw)
        r_stall = psp.weight * stall_t(env, **psp_kw)
        net = r_lin + r_yaw + r_stall
        self.assertLess(float(net[0]), -0.05)   # v=0 freeze strictly negative (-0.0672)
        self.assertAlmostEqual(float(net[1]), -0.88, places=6)
        self.assertEqual(float(r_stall[2]), 0.0)

        for target_profile, expected_snap in (
            ('paper_stable_rest_laplace_v26', v26_snap),
            ('paper_stable_rest_laplace_v25', v25_snap),
            ('paper_stable_rest_laplace_v24', v24_snap),
            ('paper_stable_rest_laplace_v14', v14_snap),
            ('legacy', legacy_snap),
            ('paper_stable_rest_laplace_v27', v27_snap),
        ):
            apply_him_reward_profile(v27_cfg, target_profile)
            self.assertEqual(expected_snap, configuration_snapshot(v27_cfg))

    def test_paper_stable_rest_laplace_v28_profile_and_round_trip(self):
        legacy_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='legacy'))
        v14_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v14'))
        v24_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v24'))
        v25_cfg = HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v25')
        v25_snap = configuration_snapshot(v25_cfg)
        v26_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v26'))
        v27_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v27'))
        v28_cfg = HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v28')
        v28_snap = configuration_snapshot(v28_cfg)

        lin = v28_cfg.rewards['track_linear_velocity']
        ang = v28_cfg.rewards['track_angular_velocity']
        prog = v28_cfg.rewards['terrain_progress']
        psp = v28_cfg.rewards['planar_stall_penalty']
        fc = v28_cfg.rewards['foot_clearance']
        self.assertEqual(lin.weight, 2.85)
        self.assertEqual(lin.params['fine_std'], 0.16)
        self.assertEqual(lin.params['mid_std'], 0.45)
        self.assertEqual(lin.params['coarse_std'], 1.15)
        self.assertEqual(lin.params['fine_weight'], 0.46)
        self.assertEqual(lin.params['mid_weight'], 0.35)
        self.assertEqual(lin.params['yaw_err_deadzone'], 0.16)
        self.assertEqual(lin.params['zero_yaw_rate_deadzone'], 0.35)
        self.assertEqual(lin.params['heading_deadzone'], 0.45)
        self.assertEqual(lin.params['uturn_start_rad'], 1.25)
        self.assertEqual(lin.params['uturn_full_rad'], 1.75)
        self.assertEqual(ang.weight, 1.28)
        self.assertEqual(ang.params['std'], 0.22)
        self.assertEqual(ang.params['gate_ramp_speed'], 0.70)
        self.assertEqual(ang.params['gate_full_speed'], 0.70)
        self.assertEqual(ang.params['stall_yaw_floor'], 0.15)
        self.assertEqual(ang.params['heading_deadzone'], 0.45)
        self.assertEqual(ang.params['uturn_start_rad'], 1.25)
        self.assertEqual(ang.params['uturn_full_rad'], 1.75)
        self.assertEqual(prog.weight, 0.56)
        self.assertEqual(prog.params['yaw_err_deadzone'], 0.16)
        self.assertEqual(prog.params['zero_yaw_rate_deadzone'], 0.35)
        self.assertEqual(prog.params['heading_deadzone'], 0.45)
        self.assertEqual(psp.weight, -0.80)
        self.assertEqual(psp.params['target_speed_cap'], 0.85)
        self.assertEqual(psp.params['target_speed_frac'], 0.60)
        self.assertEqual(psp.params['heading_deadzone'], 0.45)
        self.assertEqual(fc.weight, -0.11)
        self.assertEqual(fc.params['target_height'], 0.102)
        self.assertEqual(fc.params['step_clearance_gain'], 0.84)
        self.assertEqual(v28_cfg.rewards['is_terminated'].weight, -225.0)
        self.assertEqual(v28_cfg.rewards['vertical_velocity_l2'].weight, -0.25)
        self.assertEqual(v28_cfg.rewards['stand_still'].params['min_episode_time'], 1.6)
        self.assertEqual(
            configuration_snapshot(v28_cfg.rewards['base_height_l2']),
            configuration_snapshot(v25_cfg.rewards['base_height_l2']),
        )

        # Verify v=0 freeze trap (< -0.10) and 180-deg U-turn (-0.80) on cmd=(0.85, 0, 0).
        from types import SimpleNamespace
        from mjlab.managers.reward_manager import RewardTermCfg
        cmds = torch.tensor([
            [0.85, 0.0, 0.0],
            [0.85, 0.0, 0.0],
            [0.85, 0.0, 0.0],
        ])
        quats = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 3)
        vels = torch.tensor([
            [0.0, 0.0, 0.0],
            [0.85, 0.0, 0.0],
            [0.85, 0.0, 0.0],
        ])
        ang_vels = torch.zeros((3, 3))
        env = SimpleNamespace(
            command_manager=SimpleNamespace(get_command=lambda _: cmds),
            scene={'robot': SimpleNamespace(data=SimpleNamespace(
                root_link_quat_w=quats,
                root_link_lin_vel_b=vels,
                root_link_ang_vel_b=ang_vels,
            ))},
        )
        cmds_init = torch.zeros_like(cmds)
        env_init = SimpleNamespace(command_manager=SimpleNamespace(get_command=lambda _: cmds_init), scene=env.scene)
        lin_t = rewards.track_planar_velocity_heading_coupled(
            RewardTermCfg(func=rewards.track_planar_velocity_heading_coupled, weight=lin.weight, params=lin.params), env_init)
        yaw_t = rewards.track_yaw_velocity_anchor_gated(
            RewardTermCfg(func=rewards.track_yaw_velocity_anchor_gated, weight=ang.weight, params=ang.params), env_init)
        stall_t = rewards.planar_stall_penalty(
            RewardTermCfg(func=rewards.planar_stall_penalty, weight=psp.weight, params=psp.params), env_init)
        lin_kw = {k: v for k, v in lin.params.items()}
        yaw_kw = {k: v for k, v in ang.params.items()}
        psp_kw = {k: v for k, v in psp.params.items()}
        lin_t(env_init, **lin_kw)
        yaw_t(env_init, **yaw_kw)
        stall_t(env_init, **psp_kw)
        quats[1] = torch.tensor([0.0, 0.0, 0.0, 1.0])
        r_lin = lin.weight * lin_t(env, **lin_kw)
        r_yaw = ang.weight * yaw_t(env, **yaw_kw)
        r_stall = psp.weight * stall_t(env, **psp_kw)
        net = r_lin + r_yaw + r_stall
        self.assertLess(float(net[0]), -0.10)
        self.assertAlmostEqual(float(net[1]), -0.80, places=6)
        self.assertEqual(float(r_stall[2]), 0.0)

        for target_profile, expected_snap in (
            ('paper_stable_rest_laplace_v27', v27_snap),
            ('paper_stable_rest_laplace_v26', v26_snap),
            ('paper_stable_rest_laplace_v25', v25_snap),
            ('paper_stable_rest_laplace_v24', v24_snap),
            ('paper_stable_rest_laplace_v14', v14_snap),
            ('legacy', legacy_snap),
            ('paper_stable_rest_laplace_v28', v28_snap),
        ):
            apply_him_reward_profile(v28_cfg, target_profile)
            self.assertEqual(expected_snap, configuration_snapshot(v28_cfg))

    def test_v29_reward_profile_and_round_trip(self):
        legacy_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='legacy'))
        v14_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v14'))
        v24_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v24'))
        v25_cfg = HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v25')
        v25_snap = configuration_snapshot(v25_cfg)
        v26_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v26'))
        v27_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v27'))
        v28_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v28'))
        v29_cfg = HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v29')
        v29_snap = configuration_snapshot(v29_cfg)

        knee_sensors = [s for s in v29_cfg.scene.sensors or () if s.name == 'knee_height_scan']
        self.assertEqual(len(knee_sensors), 1)
        ks = knee_sensors[0]
        self.assertEqual(tuple((f.type, f.name) for f in ks.frame), (('body', 'FR_calf'), ('body', 'FL_calf'), ('body', 'RR_calf'), ('body', 'RL_calf')))
        self.assertEqual(ks.include_geom_groups, (0,))
        self.assertEqual(ks.reduction, 'min')
        self.assertEqual(ks.pattern.rings[0].radius, 0.10)
        self.assertEqual(ks.pattern.rings[0].num_samples, 6)

        lin = v29_cfg.rewards['track_linear_velocity']
        ang = v29_cfg.rewards['track_angular_velocity']
        prog = v29_cfg.rewards['terrain_progress']
        psp = v29_cfg.rewards['planar_stall_penalty']
        l2norm = v29_cfg.rewards['planar_vel_error_l2norm']
        fg = v29_cfg.rewards['foot_gait']
        kc = v29_cfg.rewards['knee_terrain_clearance']
        self.assertEqual(lin.weight, 2.85)
        self.assertEqual(lin.params['yaw_err_deadzone'], 0.20)
        self.assertEqual(lin.params['yaw_cmd_rate_gain'], 0.10)
        self.assertEqual(ang.weight, 1.26)
        self.assertEqual(ang.params['std'], 0.23)
        self.assertEqual(prog.weight, 0.54)
        self.assertEqual(prog.params['yaw_err_deadzone'], 0.20)
        self.assertEqual(prog.params['yaw_cmd_rate_gain'], 0.10)
        self.assertEqual(psp.weight, -0.50)
        self.assertEqual(psp.params['target_speed_cap'], 0.85)
        self.assertEqual(psp.params['target_speed_frac'], 0.60)
        self.assertEqual(l2norm.weight, -0.45)
        self.assertEqual(l2norm.params['max_error'], 2.5)
        self.assertEqual(fg.weight, 0.30)
        self.assertEqual(fg.params['period'], 0.6)
        self.assertEqual(fg.params['threshold'], 0.54)
        self.assertEqual(kc.weight, -16.0)
        self.assertEqual(kc.params['min_clearance'], 0.105)
        self.assertEqual(
            configuration_snapshot(v29_cfg.rewards['base_height_l2']),
            configuration_snapshot(v25_cfg.rewards['base_height_l2']),
        )

        # Numerical invariants for feet_gait_diagonal_trot (including sensor permutation invariance).
        from types import SimpleNamespace
        from mjlab.managers.reward_manager import RewardTermCfg

        def make_gait_env(contacts, *, step=5, cmd=(0.85, 0.0, 0.0), primary_names=('robot/FR_foot_collision', 'robot/FL_foot_collision', 'robot/RR_foot_collision', 'robot/RL_foot_collision')):
            cmds = torch.tensor([cmd], dtype=torch.float32)
            return SimpleNamespace(
                step_dt=0.02,
                episode_length_buf=torch.tensor([step], dtype=torch.long),
                command_manager=SimpleNamespace(get_command=lambda _: cmds),
                scene={'feet_ground_contact': SimpleNamespace(
                    primary_names=primary_names,
                    data=SimpleNamespace(found=torch.tensor([contacts], dtype=torch.float32), current_contact_time=None),
                )},
            )

        # At t=0.10s (step=5): phase=0.1667 -> (FR, RL) stance, (FL, RR) swing.
        self.assertAlmostEqual(float(rewards.feet_gait_diagonal_trot(make_gait_env([1, 0, 0, 1]), period=0.6, threshold=0.54)), 1.0, places=6)
        self.assertAlmostEqual(float(rewards.feet_gait_diagonal_trot(make_gait_env([0, 1, 1, 0]), period=0.6, threshold=0.54)), -1.0, places=6)
        self.assertAlmostEqual(float(rewards.feet_gait_diagonal_trot(make_gait_env([1, 1, 0, 0]), period=0.6, threshold=0.54)), 0.0, places=6)
        self.assertAlmostEqual(float(rewards.feet_gait_diagonal_trot(make_gait_env([1, 1, 1, 1], cmd=(0.0, 0.0, 0.0)))), 0.0, places=6)
        # Reordered foot sensor: [RL, FR, RR, FL] -> crisp diag [1, 1, 0, 0].
        perm = ('robot/RL_foot_collision', 'robot/FR_foot_collision', 'robot/RR_foot_collision', 'robot/FL_foot_collision')
        self.assertAlmostEqual(float(rewards.feet_gait_diagonal_trot(make_gait_env([1, 1, 0, 0], primary_names=perm), period=0.6, threshold=0.54)), 1.0, places=6)
        # 4-foot-freeze across 30 discrete 0.02s ticks hits 3/30 overlap ticks (0.10 discrete, 0.08 continuous).
        avg_freeze = sum(float(rewards.feet_gait_diagonal_trot(make_gait_env([1, 1, 1, 1], step=s), period=0.6, threshold=0.54)) for s in range(30)) / 30.0
        self.assertAlmostEqual(avg_freeze, 0.10, places=6)

        # Numerical invariants for knee_terrain_clearance_penalty.
        def make_knee_env(heights, cmd=(0.85, 0.0, 0.0)):
            cmds = torch.tensor([cmd], dtype=torch.float32)
            return SimpleNamespace(
                command_manager=SimpleNamespace(get_command=lambda _: cmds),
                scene={'knee_height_scan': SimpleNamespace(data=SimpleNamespace(heights=torch.tensor([heights], dtype=torch.float32)))},
            )

        self.assertEqual(float(rewards.knee_terrain_clearance_penalty(make_knee_env([0.154, 0.154, 0.154, 0.154]))), 0.0)
        self.assertEqual(float(rewards.knee_terrain_clearance_penalty(make_knee_env([0.122, 0.122, 0.122, 0.122]))), 0.0)
        self.assertAlmostEqual(float(rewards.knee_terrain_clearance_penalty(make_knee_env([0.15, 0.15, 0.025, 0.025]))), 0.0128, places=6)
        self.assertEqual(float(rewards.knee_terrain_clearance_penalty(make_knee_env([0.01, 0.01, 0.01, 0.01], cmd=(0.0, 0.0, 0.0)))), 0.0)

        # Numerical invariants for planar_vel_error_l2norm & combined v29 v=0 / 180-deg U-turn deterrents.
        cmds = torch.tensor([
            [0.85, 0.0, 0.0],
            [1.40, 0.0, 0.0],
            [0.85, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ])
        quats = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 4)
        vels = torch.tensor([
            [0.0, 0.0, 0.0],
            [1.40, 0.0, 0.0],
            [0.85, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ])
        ang_vels = torch.zeros((4, 3))
        env = SimpleNamespace(
            command_manager=SimpleNamespace(get_command=lambda _: cmds),
            scene={'robot': SimpleNamespace(data=SimpleNamespace(
                root_link_quat_w=quats,
                root_link_lin_vel_b=vels,
                root_link_ang_vel_b=ang_vels,
            ))},
        )
        cmds_init = torch.zeros_like(cmds)
        env_init = SimpleNamespace(command_manager=SimpleNamespace(get_command=lambda _: cmds_init), scene=env.scene)
        lin_t = rewards.track_planar_velocity_heading_coupled(
            RewardTermCfg(func=rewards.track_planar_velocity_heading_coupled, weight=lin.weight, params=lin.params), env_init)
        yaw_t = rewards.track_yaw_velocity_anchor_gated(
            RewardTermCfg(func=rewards.track_yaw_velocity_anchor_gated, weight=ang.weight, params=ang.params), env_init)
        stall_t = rewards.planar_stall_penalty(
            RewardTermCfg(func=rewards.planar_stall_penalty, weight=psp.weight, params=psp.params), env_init)
        l2norm_t = rewards.planar_vel_error_l2norm(
            RewardTermCfg(func=rewards.planar_vel_error_l2norm, weight=l2norm.weight, params=l2norm.params), env_init)
        lin_kw = dict(lin.params)
        yaw_kw = dict(ang.params)
        psp_kw = dict(psp.params)
        l2norm_kw = dict(l2norm.params)
        lin_t(env_init, **lin_kw)
        yaw_t(env_init, **yaw_kw)
        stall_t(env_init, **psp_kw)
        l2norm_t(env_init, **l2norm_kw)
        quats[1] = torch.tensor([0.0, 0.0, 0.0, 1.0])  # 180-deg U-turn -> v_world=(-1.40,0) vs cmd=(1.40,0) -> clamped 2.5
        err_norm = l2norm_t(env, **l2norm_kw)
        self.assertAlmostEqual(float(err_norm[0]), 0.85, places=6)
        self.assertAlmostEqual(float(err_norm[1]), 2.5, places=6)
        self.assertAlmostEqual(float(err_norm[2]), 0.0, places=6)
        self.assertAlmostEqual(float(err_norm[3]), 0.0, places=6)
        net = (
            lin.weight * lin_t(env, **lin_kw)
            + ang.weight * yaw_t(env, **yaw_kw)
            + psp.weight * stall_t(env, **psp_kw)
            + l2norm.weight * err_norm
        )
        self.assertLess(float(net[0]) + 0.30 * avg_freeze, -0.10)  # v=0 freeze strictly < -0.10 even with avg 4-foot foot_gait
        self.assertLess(float(net[1]), -1.50)  # 180-deg U-turn on cmd=1.40 (< -1.625)

        for target_profile, expected_snap in (
            ('paper_stable_rest_laplace_v28', v28_snap),
            ('paper_stable_rest_laplace_v27', v27_snap),
            ('paper_stable_rest_laplace_v26', v26_snap),
            ('paper_stable_rest_laplace_v25', v25_snap),
            ('paper_stable_rest_laplace_v24', v24_snap),
            ('paper_stable_rest_laplace_v14', v14_snap),
            ('legacy', legacy_snap),
            ('paper_stable_rest_laplace_v29', v29_snap),
        ):
            apply_him_reward_profile(v29_cfg, target_profile)
            self.assertEqual(expected_snap, configuration_snapshot(v29_cfg))
            if target_profile != 'paper_stable_rest_laplace_v29':
                self.assertFalse(any(s.name == 'knee_height_scan' for s in v29_cfg.scene.sensors or ()))

    def test_laplace_v30_unchoked_launch_tight_knee_and_round_trip(self):
        from types import SimpleNamespace
        from mjlab.managers.reward_manager import RewardTermCfg

        legacy_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='legacy'))
        v14_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v14'))
        v25_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v25'))
        v29_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v29'))
        v30_cfg = HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v30')
        v30_snap = configuration_snapshot(v30_cfg)

        self.assertNotIn('foot_gait', v30_cfg.rewards)
        knee_sensors = [s for s in v30_cfg.scene.sensors or () if s.name == 'knee_height_scan']
        self.assertEqual(len(knee_sensors), 1)
        ks = knee_sensors[0]
        self.assertEqual(tuple((f.type, f.name) for f in ks.frame), (('body', 'FR_calf'), ('body', 'FL_calf'), ('body', 'RR_calf'), ('body', 'RL_calf')))
        self.assertEqual(ks.include_geom_groups, (0,))
        self.assertEqual(ks.reduction, 'min')
        self.assertEqual(ks.pattern.rings[0].radius, 0.05)
        self.assertEqual(ks.pattern.rings[0].num_samples, 4)

        lin = v30_cfg.rewards['track_linear_velocity']
        ang = v30_cfg.rewards['track_angular_velocity']
        prog = v30_cfg.rewards['terrain_progress']
        psp = v30_cfg.rewards['planar_stall_penalty']
        l2norm = v30_cfg.rewards['planar_vel_error_l2norm']
        l1yaw = v30_cfg.rewards['yaw_vel_error_l1norm']
        kc = v30_cfg.rewards['knee_terrain_clearance']
        self.assertEqual(lin.weight, 2.85)
        self.assertEqual(lin.params['fine_std'], 0.16)
        self.assertEqual(lin.params['mid_std'], 0.45)
        self.assertEqual(lin.params['coarse_std'], 1.20)
        self.assertEqual(lin.params['fine_weight'], 0.44)
        self.assertEqual(lin.params['mid_weight'], 0.35)
        self.assertEqual(lin.params['yaw_err_deadzone'], 0.22)
        self.assertEqual(lin.params['zero_yaw_rate_deadzone'], 0.40)
        self.assertEqual(lin.params['yaw_cmd_rate_gain'], 0.25)
        self.assertEqual(lin.params['min_yaw_gate'], 0.35)
        self.assertEqual(lin.params['uturn_start_rad'], 1.25)
        self.assertEqual(lin.params['uturn_full_rad'], 1.75)
        self.assertEqual(ang.weight, 1.32)
        self.assertEqual(ang.params['std'], 0.22)
        self.assertEqual(ang.params['gate_ramp_speed'], 0.70)
        self.assertEqual(ang.params['gate_full_speed'], 0.70)
        self.assertEqual(ang.params['stall_yaw_floor'], 0.25)
        self.assertEqual(prog.weight, 0.54)
        self.assertEqual(prog.params['yaw_cmd_rate_gain'], 0.25)
        self.assertEqual(prog.params['min_yaw_gate'], 0.35)
        self.assertEqual(psp.weight, -0.75)
        self.assertEqual(psp.params['target_speed_cap'], 0.80)
        self.assertEqual(psp.params['target_speed_frac'], 0.60)
        self.assertEqual(l2norm.weight, -0.65)
        self.assertEqual(l1yaw.weight, -0.18)
        self.assertEqual(l1yaw.params['max_error'], 2.5)
        self.assertEqual(kc.weight, -12.0)
        self.assertEqual(kc.params['min_clearance'], 0.065)
        self.assertEqual(v30_cfg.rewards['foot_clearance'].params['step_clearance_gain'], 0.86)
        self.assertEqual(v30_cfg.rewards['action_rate_l2'].weight, -0.010)
        self.assertEqual(v30_cfg.rewards['is_terminated'].weight, -245.0)
        self.assertEqual(
            configuration_snapshot(v30_cfg.rewards['base_height_l2']),
            configuration_snapshot(v14_snap['rewards']['base_height_l2']),
        )

        # yaw_vel_error_l1norm contract: exact L1, clamping at max_error, zero on all-zero command, invalid rejection.
        yaw_cmds = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 1.5], [0.0, 0.0, -2.0], [0.5, 0.0, 0.0]])
        yaw_acts = torch.tensor([[0.0, 0.0, 0.4], [0.0, 0.0, 0.9], [0.0, 0.0, 2.0], [0.0, 0.0, 0.25]])
        yaw_env = SimpleNamespace(
            command_manager=SimpleNamespace(get_command=lambda _: yaw_cmds),
            scene={'robot': SimpleNamespace(data=SimpleNamespace(root_link_ang_vel_b=yaw_acts))},
        )
        torch.testing.assert_close(
            rewards.yaw_vel_error_l1norm(yaw_env, max_error=2.5),
            torch.tensor([0.0, 0.6, 2.5, 0.25]),
            atol=1e-6,
            rtol=0.0,
        )
        for bad in (0.0, -1.0, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                rewards.yaw_vel_error_l1norm(yaw_env, max_error=bad)

        # Tight knee_terrain_clearance_penalty (min_clearance=0.065m): zero above 6.5 cm, active at 3.0 cm.
        def make_knee_env(heights, cmd=(0.85, 0.0, 0.0)):
            c = torch.tensor([cmd], dtype=torch.float32)
            return SimpleNamespace(
                command_manager=SimpleNamespace(get_command=lambda _: c),
                scene={'knee_height_scan': SimpleNamespace(data=SimpleNamespace(heights=torch.tensor([heights], dtype=torch.float32)))},
            )

        self.assertEqual(float(rewards.knee_terrain_clearance_penalty(make_knee_env([0.070, 0.070, 0.070, 0.070]), min_clearance=0.065)), 0.0)
        self.assertGreater(float(rewards.knee_terrain_clearance_penalty(make_knee_env([0.070, 0.070, 0.070, 0.030]), min_clearance=0.065)), 0.001)

        # Stall, 180-deg U-turn, and combined_r2 spin-up invariants.
        cmds = torch.tensor([
            [0.85, 0.0, 0.0],
            [1.40, 0.0, 0.0],
            [1.80, 0.0, 1.95],
            [0.0, 0.0, 0.0],
        ])
        quats = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 4)
        vels = torch.tensor([
            [0.0, 0.0, 0.0],
            [1.40, 0.0, 0.0],
            [0.30, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ])
        ang_vels = torch.zeros((4, 3))
        env = SimpleNamespace(
            command_manager=SimpleNamespace(get_command=lambda _: cmds),
            scene={'robot': SimpleNamespace(data=SimpleNamespace(
                root_link_quat_w=quats,
                root_link_lin_vel_b=vels,
                root_link_ang_vel_b=ang_vels,
            ))},
        )
        cmds_init = torch.zeros_like(cmds)
        env_init = SimpleNamespace(command_manager=SimpleNamespace(get_command=lambda _: cmds_init), scene=env.scene)
        lin_t = rewards.track_planar_velocity_heading_coupled(
            RewardTermCfg(func=rewards.track_planar_velocity_heading_coupled, weight=lin.weight, params=lin.params), env_init)
        yaw_t = rewards.track_yaw_velocity_anchor_gated(
            RewardTermCfg(func=rewards.track_yaw_velocity_anchor_gated, weight=ang.weight, params=ang.params), env_init)
        stall_t = rewards.planar_stall_penalty(
            RewardTermCfg(func=rewards.planar_stall_penalty, weight=psp.weight, params=psp.params), env_init)
        l2norm_t = rewards.planar_vel_error_l2norm(
            RewardTermCfg(func=rewards.planar_vel_error_l2norm, weight=l2norm.weight, params=l2norm.params), env_init)
        lin_t(env_init, **dict(lin.params))
        yaw_t(env_init, **dict(ang.params))
        stall_t(env_init, **dict(psp.params))
        l2norm_t(env_init, **dict(l2norm.params))
        quats[1] = torch.tensor([0.0, 0.0, 0.0, 1.0])

        lin_raw = lin_t(env, **dict(lin.params))
        base_ms = rewards.track_planar_velocity_multiscale(
            env, fine_std=lin.params['fine_std'], coarse_std=lin.params['coarse_std'],
            fine_weight=lin.params['fine_weight'], mid_std=lin.params['mid_std'],
            mid_weight=lin.params['mid_weight'], command_name='twist',
        )
        g_yaw_comb = float(lin_raw[2] / base_ms[2])
        self.assertGreaterEqual(g_yaw_comb, 0.35)

        net = (
            lin.weight * lin_raw
            + ang.weight * yaw_t(env, **dict(ang.params))
            + psp.weight * stall_t(env, **dict(psp.params))
            + l2norm.weight * l2norm_t(env, **dict(l2norm.params))
            + l1yaw.weight * rewards.yaw_vel_error_l1norm(env, **dict(l1yaw.params))
        )
        self.assertLess(float(net[0]), -0.40)
        self.assertLess(float(net[1]), -1.70)

        for target_profile, expected_snap in (
            ('paper_stable_rest_laplace_v29', v29_snap),
            ('paper_stable_rest_laplace_v25', v25_snap),
            ('paper_stable_rest_laplace_v14', v14_snap),
            ('legacy', legacy_snap),
            ('paper_stable_rest_laplace_v30', v30_snap),
        ):
            apply_him_reward_profile(v30_cfg, target_profile)
            self.assertEqual(expected_snap, configuration_snapshot(v30_cfg))
            if target_profile not in ('paper_stable_rest_laplace_v29', 'paper_stable_rest_laplace_v30'):
                self.assertFalse(any(s.name == 'knee_height_scan' for s in v30_cfg.scene.sensors or ()))
            if target_profile != 'paper_stable_rest_laplace_v30':
                self.assertNotIn('yaw_vel_error_l1norm', v30_cfg.rewards)

    def test_laplace_v31_unclocked_diagonal_trot_rear_knee_and_round_trip(self):
        from types import SimpleNamespace
        from mjlab.managers.reward_manager import RewardTermCfg

        legacy_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='legacy'))
        v14_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v14'))
        v25_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v25'))
        v29_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v29'))
        v30_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v30'))
        v31_cfg = HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v31')
        v31_snap = configuration_snapshot(v31_cfg)

        knee_sensors = [s for s in v31_cfg.scene.sensors or () if s.name == 'knee_height_scan']
        self.assertEqual(len(knee_sensors), 1)
        ks = knee_sensors[0]
        self.assertEqual(tuple((f.type, f.name) for f in ks.frame), (('body', 'FR_calf'), ('body', 'FL_calf'), ('body', 'RR_calf'), ('body', 'RL_calf')))
        self.assertEqual(ks.include_geom_groups, (0,))
        self.assertEqual(ks.reduction, 'min')
        self.assertEqual(ks.pattern.rings[0].radius, 0.05)
        self.assertEqual(ks.pattern.rings[0].num_samples, 4)

        lin = v31_cfg.rewards['track_linear_velocity']
        ang = v31_cfg.rewards['track_angular_velocity']
        prog = v31_cfg.rewards['terrain_progress']
        psp = v31_cfg.rewards['planar_stall_penalty']
        l2norm = v31_cfg.rewards['planar_vel_error_l2norm']
        l1yaw = v31_cfg.rewards['yaw_vel_error_l1norm']
        fg = v31_cfg.rewards['foot_gait']
        kc = v31_cfg.rewards['knee_terrain_clearance']
        self.assertEqual(lin.weight, 2.85)
        self.assertEqual(lin.params['fine_std'], 0.16)
        self.assertEqual(lin.params['mid_std'], 0.45)
        self.assertEqual(lin.params['coarse_std'], 1.18)
        self.assertEqual(lin.params['fine_weight'], 0.44)
        self.assertEqual(lin.params['mid_weight'], 0.35)
        self.assertEqual(lin.params['yaw_err_deadzone'], 0.18)
        self.assertEqual(lin.params['zero_yaw_rate_deadzone'], 0.35)
        self.assertEqual(lin.params['yaw_cmd_rate_gain'], 0.12)
        self.assertEqual(lin.params['min_yaw_gate'], 0.20)
        self.assertEqual(ang.weight, 1.30)
        self.assertEqual(ang.params['std'], 0.22)
        self.assertEqual(ang.params['stall_yaw_floor'], 0.20)
        self.assertEqual(prog.weight, 0.54)
        self.assertEqual(prog.params['yaw_err_deadzone'], 0.18)
        self.assertEqual(prog.params['yaw_cmd_rate_gain'], 0.12)
        self.assertEqual(prog.params['min_yaw_gate'], 0.20)
        self.assertEqual(psp.weight, -0.70)
        self.assertEqual(psp.params['target_speed_cap'], 0.78)
        self.assertEqual(psp.params['target_speed_frac'], 0.60)
        self.assertEqual(l2norm.weight, -0.45)
        self.assertEqual(l1yaw.weight, -0.22)
        self.assertEqual(fg.func, rewards.feet_diagonal_trot_unclocked)
        self.assertEqual(fg.weight, 0.26)
        self.assertEqual(fg.params['diag_reward'], 1.0)
        self.assertEqual(fg.params['non_diag_pair_penalty'], -0.80)
        self.assertEqual(fg.params['flight_penalty'], -0.50)
        self.assertEqual(fg.params['all4_penalty'], -0.20)
        self.assertEqual(fg.params['symmetry_penalty_scale'], 20.0)
        self.assertEqual(fg.params['symmetry_deadzone'], 0.03)
        self.assertEqual(fg.params['ema_alpha'], 0.02)
        self.assertEqual(kc.weight, -18.0)
        self.assertEqual(kc.params['min_clearance'], 0.065)
        self.assertEqual(kc.params['front_min_clearance'], 0.065)
        self.assertEqual(kc.params['rear_min_clearance'], 0.088)
        self.assertEqual(v31_cfg.rewards['foot_clearance'].params['step_clearance_gain'], 0.82)
        self.assertEqual(v31_cfg.rewards['action_rate_l2'].weight, -0.012)
        self.assertEqual(v31_cfg.rewards['is_terminated'].weight, -230.0)

        # Unclocked diagonal trot contract: diagonal pair +1, 1/3-foot 0, non-diag pair -0.8, flight -0.5, all4 -0.2,
        # EMA asymmetry deterrence on persistent single-diagonal bias, zero & frozen EMA on stand command, clean reset.
        gait_cmds = torch.tensor([
            [0.8, 0.0, 0.0],
            [0.8, 0.0, 0.0],
            [0.8, 0.0, 0.0],
            [0.8, 0.0, 0.0],
            [0.8, 0.0, 0.0],
            [0.8, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ])
        found = torch.tensor([
            [1, 0, 0, 1],  # diagonal (FR, RL)
            [1, 0, 0, 0],  # 1-foot transition -> 0.0
            [1, 1, 1, 0],  # 3-foot transition -> 0.0
            [1, 1, 0, 0],  # bound pair (FR, FL) -> -0.80
            [0, 0, 0, 0],  # flight -> -0.50
            [1, 1, 1, 1],  # all4 -> -0.20
            [1, 1, 1, 1],  # standing -> masked 0.0 & EMA frozen
        ], dtype=torch.int32)
        sensor = SimpleNamespace(
            primary_names=['FR_foot_collision', 'FL_foot_collision', 'RR_foot_collision', 'RL_foot_collision'],
            data=SimpleNamespace(found=found, current_contact_time=None),
        )
        gait_env = SimpleNamespace(
            num_envs=7,
            device=torch.device('cpu'),
            command_manager=SimpleNamespace(get_command=lambda _: gait_cmds),
            scene={'feet_ground_contact': sensor},
        )
        gait_term = rewards.feet_diagonal_trot_unclocked(
            RewardTermCfg(func=rewards.feet_diagonal_trot_unclocked, weight=fg.weight, params=fg.params),
            gait_env,
        )
        out = gait_term(gait_env, **dict(fg.params))
        torch.testing.assert_close(out, torch.tensor([1.0, 0.0, 0.0, -0.80, -0.50, -0.20, 0.0]), atol=1e-5, rtol=0.0)
        torch.testing.assert_close(gait_term.contact_ema[6], torch.full((4,), 0.5), atol=1e-6, rtol=0.0)

        for _ in range(100):
            out_rep = gait_term(gait_env, **dict(fg.params))
        self.assertLess(float(out_rep[0]), 0.55)
        self.assertEqual(float(out_rep[6]), 0.0)
        torch.testing.assert_close(gait_term.contact_ema[6], torch.full((4,), 0.5), atol=1e-6, rtol=0.0)
        gait_term.reset(torch.tensor([0]))
        torch.testing.assert_close(gait_term.contact_ema[0], torch.full((4,), 0.5), atol=1e-6, rtol=0.0)

        # Asymmetric front/rear knee clearance contract: front=0.065m, rear=0.088m.
        def make_knee_env(heights):
            return SimpleNamespace(
                command_manager=SimpleNamespace(get_command=lambda _: torch.tensor([[0.85, 0.0, 0.0]])),
                scene={'knee_height_scan': SimpleNamespace(data=SimpleNamespace(heights=torch.tensor([heights], dtype=torch.float32)))},
            )

        self.assertEqual(
            float(rewards.knee_terrain_clearance_penalty(make_knee_env([0.066, 0.066, 0.090, 0.090]), min_clearance=0.065, front_min_clearance=0.065, rear_min_clearance=0.088)),
            0.0,
        )
        self.assertAlmostEqual(
            float(rewards.knee_terrain_clearance_penalty(make_knee_env([0.066, 0.066, 0.068, 0.090]), min_clearance=0.065, front_min_clearance=0.065, rear_min_clearance=0.088)),
            0.0004,
            places=6,
        )
        self.assertAlmostEqual(
            float(rewards.knee_terrain_clearance_penalty(make_knee_env([0.045, 0.066, 0.090, 0.090]), min_clearance=0.065, front_min_clearance=0.065, rear_min_clearance=0.088)),
            0.0004,
            places=6,
        )

        for target_profile, expected_snap in (
            ('paper_stable_rest_laplace_v30', v30_snap),
            ('paper_stable_rest_laplace_v29', v29_snap),
            ('paper_stable_rest_laplace_v25', v25_snap),
            ('paper_stable_rest_laplace_v14', v14_snap),
            ('legacy', legacy_snap),
            ('paper_stable_rest_laplace_v31', v31_snap),
        ):
            apply_him_reward_profile(v31_cfg, target_profile)
            self.assertEqual(expected_snap, configuration_snapshot(v31_cfg))

    def test_laplace_v32_speed_faded_trot_linear_knee_height_and_round_trip(self):
        from types import SimpleNamespace
        from mjlab.managers.reward_manager import RewardTermCfg

        legacy_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='legacy'))
        v14_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v14'))
        v25_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v25'))
        v29_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v29'))
        v30_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v30'))
        v31_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v31'))
        v32_cfg = HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v32')
        v32_snap = configuration_snapshot(v32_cfg)

        self.assertEqual(v32_cfg.rewards['track_linear_velocity'].weight, 3.05)
        self.assertEqual(v32_cfg.rewards['track_angular_velocity'].weight, 1.30)
        self.assertEqual(v32_cfg.rewards['terrain_progress'].weight, 0.60)
        self.assertEqual(v32_cfg.rewards['planar_vel_error_l2norm'].weight, -0.55)
        self.assertEqual(v32_cfg.rewards['yaw_vel_error_l1norm'].weight, -0.22)
        psp = v32_cfg.rewards['planar_stall_penalty']
        self.assertEqual(psp.weight, -0.78)
        self.assertEqual(psp.params['target_speed_cap'], 0.95)
        self.assertEqual(psp.params['target_speed_frac'], 0.62)
        fg = v32_cfg.rewards['foot_gait']
        self.assertEqual(fg.func, rewards.feet_diagonal_trot_unclocked)
        self.assertEqual(fg.weight, 0.14)
        self.assertEqual(fg.params['diag_reward'], 0.85)
        self.assertEqual(fg.params['non_diag_pair_penalty'], -0.85)
        self.assertEqual(fg.params['flight_penalty'], -0.35)
        self.assertEqual(fg.params['flight_speed_fade_start'], 0.80)
        self.assertEqual(fg.params['flight_speed_fade_end'], 1.40)
        self.assertEqual(fg.params['all4_penalty'], -0.15)
        kc = v32_cfg.rewards['knee_terrain_clearance']
        self.assertEqual(kc.weight, -22.0)
        self.assertEqual(kc.params['min_clearance'], 0.065)
        self.assertEqual(kc.params['front_min_clearance'], 0.065)
        self.assertEqual(kc.params['rear_min_clearance'], 0.092)
        self.assertEqual(kc.params['linear_weight'], 0.15)
        self.assertEqual(v32_cfg.rewards['base_height_l2'].weight, -2.5)
        self.assertEqual(v32_cfg.rewards['base_height_l2'].params['target_height'], 0.312)
        self.assertEqual(v32_cfg.rewards['foot_clearance'].weight, -0.12)
        self.assertEqual(v32_cfg.rewards['foot_clearance'].params['target_height'], 0.104)
        self.assertEqual(v32_cfg.rewards['foot_clearance'].params['step_clearance_gain'], 0.85)

        # Speed-faded flight penalty contract:
        # at v=0.6 (<=0.80) -> flight_scale=1.0 -> -0.35
        # at v=1.1 (midpoint of [0.80,1.40]) -> flight_scale=0.5 -> -0.175
        # at v=1.5 (>=1.40) -> flight_scale=0.0 -> 0.0
        # while non_diag stays -0.85, diag stays +0.85, standing stays 0.0
        gait_cmds = torch.tensor([
            [0.6, 0.0, 0.0],   # flight full penalty (-0.35)
            [1.1, 0.0, 0.0],   # flight half penalty (-0.175)
            [1.5, 0.0, 0.0],   # flight zero penalty (0.0)
            [1.5, 0.0, 0.0],   # non-diag bound (-0.85 even at 1.5 m/s)
            [1.5, 0.0, 0.0],   # diag (+0.85 at 1.5 m/s)
            [0.0, 0.0, 0.0],   # standing (0.0)
        ])
        found = torch.tensor([
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [1, 1, 0, 0],
            [1, 0, 0, 1],
            [0, 0, 0, 0],
        ], dtype=torch.int32)
        sensor = SimpleNamespace(
            primary_names=['FR_foot_collision', 'FL_foot_collision', 'RR_foot_collision', 'RL_foot_collision'],
            data=SimpleNamespace(found=found, current_contact_time=None),
        )
        gait_env = SimpleNamespace(
            num_envs=6,
            device=torch.device('cpu'),
            command_manager=SimpleNamespace(get_command=lambda _: gait_cmds),
            scene={'feet_ground_contact': sensor},
        )
        gait_term = rewards.feet_diagonal_trot_unclocked(
            RewardTermCfg(func=rewards.feet_diagonal_trot_unclocked, weight=fg.weight, params=fg.params),
            gait_env,
        )
        out = gait_term(gait_env, **dict(fg.params))
        torch.testing.assert_close(out, torch.tensor([-0.35, -0.175, 0.0, -0.85, 0.85, 0.0]), atol=1e-5, rtol=0.0)

        with self.assertRaises(ValueError):
            gait_term(gait_env, **dict(fg.params, flight_speed_fade_end=None))
        with self.assertRaises(ValueError):
            gait_term(gait_env, **dict(fg.params, flight_speed_fade_start=1.4, flight_speed_fade_end=1.2))

        # Knee clearance with linear wedge (0.03m rear shortfall -> 0.03^2 + 0.15*0.03 = 0.0009 + 0.0045 = 0.0054)
        def make_knee_env(heights):
            return SimpleNamespace(
                command_manager=SimpleNamespace(get_command=lambda _: torch.tensor([[0.85, 0.0, 0.0]])),
                scene={'knee_height_scan': SimpleNamespace(data=SimpleNamespace(heights=torch.tensor([heights], dtype=torch.float32)))},
            )

        self.assertEqual(
            float(rewards.knee_terrain_clearance_penalty(make_knee_env([0.066, 0.066, 0.093, 0.093]), **dict(kc.params))),
            0.0,
        )
        self.assertAlmostEqual(
            float(rewards.knee_terrain_clearance_penalty(make_knee_env([0.066, 0.066, 0.062, 0.093]), **dict(kc.params))),
            0.0054,
            places=6,
        )
        with self.assertRaises(ValueError):
            rewards.knee_terrain_clearance_penalty(make_knee_env([0.066, 0.066, 0.093, 0.093]), linear_weight=-0.1)

        for target_profile, expected_snap in (
            ('paper_stable_rest_laplace_v31', v31_snap),
            ('paper_stable_rest_laplace_v30', v30_snap),
            ('paper_stable_rest_laplace_v29', v29_snap),
            ('paper_stable_rest_laplace_v25', v25_snap),
            ('paper_stable_rest_laplace_v14', v14_snap),
            ('legacy', legacy_snap),
            ('paper_stable_rest_laplace_v32', v32_snap),
        ):
            apply_him_reward_profile(v32_cfg, target_profile)
            self.assertEqual(expected_snap, configuration_snapshot(v32_cfg))

    def test_laplace_v33_floored_flight_fade_rear_only_knee_wedge_and_round_trip(self):
        from types import SimpleNamespace
        from mjlab.managers.reward_manager import RewardTermCfg

        legacy_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='legacy'))
        v14_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v14'))
        v25_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v25'))
        v29_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v29'))
        v30_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v30'))
        v31_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v31'))
        v32_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v32'))
        v33_cfg = HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v33')
        v33_snap = configuration_snapshot(v33_cfg)

        self.assertEqual(v33_cfg.rewards['track_linear_velocity'].weight, 3.00)
        ang = v33_cfg.rewards['track_angular_velocity']
        self.assertEqual(ang.weight, 1.38)
        self.assertEqual(ang.params['std'], 0.22)
        self.assertEqual(ang.params['stall_yaw_floor'], 0.16)
        self.assertEqual(v33_cfg.rewards['terrain_progress'].weight, 0.58)
        self.assertEqual(v33_cfg.rewards['planar_vel_error_l2norm'].weight, -0.50)
        self.assertEqual(v33_cfg.rewards['yaw_vel_error_l1norm'].weight, -0.25)
        psp = v33_cfg.rewards['planar_stall_penalty']
        self.assertEqual(psp.weight, -0.82)
        self.assertEqual(psp.params['target_speed_cap'], 0.95)
        self.assertEqual(psp.params['target_speed_frac'], 0.62)
        fg = v33_cfg.rewards['foot_gait']
        self.assertEqual(fg.func, rewards.feet_diagonal_trot_unclocked)
        self.assertEqual(fg.weight, 0.21)
        self.assertEqual(fg.params['diag_reward'], 1.0)
        self.assertEqual(fg.params['non_diag_pair_penalty'], -0.80)
        self.assertEqual(fg.params['flight_penalty'], -0.42)
        self.assertEqual(fg.params['flight_speed_fade_start'], 1.00)
        self.assertEqual(fg.params['flight_speed_fade_end'], 1.85)
        self.assertEqual(fg.params['flight_speed_fade_min'], 0.35)
        self.assertEqual(fg.params['all4_penalty'], -0.45)
        kc = v33_cfg.rewards['knee_terrain_clearance']
        self.assertEqual(kc.weight, -18.0)
        self.assertEqual(kc.params['min_clearance'], 0.058)
        self.assertEqual(kc.params['front_min_clearance'], 0.058)
        self.assertEqual(kc.params['rear_min_clearance'], 0.080)
        self.assertEqual(kc.params['linear_weight'], 0.0)
        self.assertEqual(kc.params['front_linear_weight'], 0.0)
        self.assertEqual(kc.params['rear_linear_weight'], 0.05)
        self.assertEqual(v33_cfg.rewards['base_height_l2'].weight, -2.2)
        self.assertEqual(v33_cfg.rewards['base_height_l2'].params['target_height'], 0.308)
        self.assertEqual(v33_cfg.rewards['foot_clearance'].weight, -0.11)
        self.assertEqual(v33_cfg.rewards['foot_clearance'].params['target_height'], 0.102)
        self.assertEqual(v33_cfg.rewards['foot_clearance'].params['step_clearance_gain'], 0.82)

        # Floored speed-faded flight penalty & deepened all4 penalty:
        # at cmd=0.5 (<=1.00) -> flight_scale=1.0 -> -0.42
        # at cmd=1.425 (midpoint of [1.00, 1.85]) -> flight_scale=0.675 -> -0.2835
        # at cmd=2.0 (>=1.85) -> flight_scale=0.35 -> -0.147
        # at all4=[1,1,1,1] -> -0.45
        gait_cmds = torch.tensor([
            [0.5, 0.0, 0.0],
            [1.425, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.85, 0.0, 0.0],
        ])
        found = torch.tensor([
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [1, 1, 1, 1],
        ], dtype=torch.int32)
        sensor = SimpleNamespace(
            primary_names=['FR_foot_collision', 'FL_foot_collision', 'RR_foot_collision', 'RL_foot_collision'],
            data=SimpleNamespace(found=found, current_contact_time=None),
        )
        gait_env = SimpleNamespace(
            num_envs=4,
            device=torch.device('cpu'),
            command_manager=SimpleNamespace(get_command=lambda _: gait_cmds),
            scene={'feet_ground_contact': sensor},
        )
        gait_term = rewards.feet_diagonal_trot_unclocked(
            RewardTermCfg(func=rewards.feet_diagonal_trot_unclocked, weight=fg.weight, params=fg.params),
            gait_env,
        )
        out = gait_term(gait_env, **dict(fg.params))
        torch.testing.assert_close(out, torch.tensor([-0.42, -0.2835, -0.147, -0.45]), atol=1e-5, rtol=0.0)
        for bad_min in (-0.1, 1.1):
            with self.assertRaises(ValueError):
                gait_term(gait_env, **dict(fg.params, flight_speed_fade_min=bad_min))

        # Front/rear split linear knee wedge:
        def make_knee_env(heights):
            return SimpleNamespace(
                command_manager=SimpleNamespace(get_command=lambda _: torch.tensor([[0.85, 0.0, 0.0]])),
                scene={'knee_height_scan': SimpleNamespace(data=SimpleNamespace(heights=torch.tensor([heights], dtype=torch.float32)))},
            )

        self.assertEqual(
            float(rewards.knee_terrain_clearance_penalty(make_knee_env([0.059, 0.059, 0.081, 0.081]), **dict(kc.params))),
            0.0,
        )
        # Front shortfall 0.02m (0.058 - 0.038): pure quadratic 0.02^2 = 0.0004
        self.assertAlmostEqual(
            float(rewards.knee_terrain_clearance_penalty(make_knee_env([0.038, 0.059, 0.081, 0.081]), **dict(kc.params))),
            0.0004,
            places=6,
        )
        # Rear shortfall 0.03m (0.080 - 0.050): 0.03^2 + 0.05*0.03 = 0.0009 + 0.0015 = 0.0024
        self.assertAlmostEqual(
            float(rewards.knee_terrain_clearance_penalty(make_knee_env([0.059, 0.059, 0.050, 0.081]), **dict(kc.params))),
            0.0024,
            places=6,
        )
        with self.assertRaises(ValueError):
            rewards.knee_terrain_clearance_penalty(make_knee_env([0.059, 0.059, 0.081, 0.081]), front_linear_weight=-0.1)
        with self.assertRaises(ValueError):
            rewards.knee_terrain_clearance_penalty(make_knee_env([0.059, 0.059, 0.081, 0.081]), rear_linear_weight=-0.1)

        for target_profile, expected_snap in (
            ('paper_stable_rest_laplace_v32', v32_snap),
            ('paper_stable_rest_laplace_v31', v31_snap),
            ('paper_stable_rest_laplace_v30', v30_snap),
            ('paper_stable_rest_laplace_v29', v29_snap),
            ('paper_stable_rest_laplace_v25', v25_snap),
            ('paper_stable_rest_laplace_v14', v14_snap),
            ('legacy', legacy_snap),
            ('paper_stable_rest_laplace_v33', v33_snap),
        ):
            apply_him_reward_profile(v33_cfg, target_profile)
            self.assertEqual(expected_snap, configuration_snapshot(v33_cfg))

    def test_v34_unstacked_split_knee_and_round_trip(self):
        from types import SimpleNamespace
        from mjlab.managers.reward_manager import RewardTermCfg

        legacy_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='legacy'))
        v14_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v14'))
        v25_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v25'))
        v29_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v29'))
        v30_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v30'))
        v31_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v31'))
        v32_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v32'))
        v33_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v33'))
        v34_cfg = HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v34')
        v34_snap = configuration_snapshot(v34_cfg)

        self.assertEqual(v34_cfg.rewards['track_linear_velocity'].weight, 3.00)
        ang = v34_cfg.rewards['track_angular_velocity']
        self.assertEqual(ang.weight, 1.35)
        self.assertEqual(ang.params['std'], 0.22)
        self.assertEqual(ang.params['stall_yaw_floor'], 0.16)
        self.assertEqual(v34_cfg.rewards['terrain_progress'].weight, 0.58)
        self.assertEqual(v34_cfg.rewards['planar_vel_error_l2norm'].weight, -0.30)
        self.assertEqual(v34_cfg.rewards['yaw_vel_error_l1norm'].weight, -0.18)
        psp = v34_cfg.rewards['planar_stall_penalty']
        self.assertEqual(psp.weight, -0.68)
        self.assertEqual(psp.params['target_speed_cap'], 0.90)
        self.assertEqual(psp.params['target_speed_frac'], 0.60)
        fg = v34_cfg.rewards['foot_gait']
        self.assertEqual(fg.func, rewards.feet_diagonal_trot_unclocked)
        self.assertEqual(fg.weight, 0.16)
        self.assertEqual(fg.params['diag_reward'], 1.0)
        self.assertEqual(fg.params['non_diag_pair_penalty'], -0.75)
        self.assertEqual(fg.params['flight_penalty'], -0.35)
        self.assertEqual(fg.params['flight_speed_fade_start'], 1.00)
        self.assertEqual(fg.params['flight_speed_fade_end'], 1.80)
        self.assertEqual(fg.params['flight_speed_fade_min'], 0.25)
        self.assertEqual(fg.params['all4_penalty'], -0.25)
        kc = v34_cfg.rewards['knee_terrain_clearance']
        self.assertEqual(kc.weight, -18.0)
        self.assertEqual(kc.params['min_clearance'], 0.058)
        self.assertEqual(kc.params['front_min_clearance'], 0.058)
        self.assertEqual(kc.params['rear_min_clearance'], 0.082)
        self.assertEqual(kc.params['linear_weight'], 0.0)
        self.assertEqual(kc.params['front_linear_weight'], 0.0)
        self.assertEqual(kc.params['rear_linear_weight'], 0.05)
        self.assertEqual(v34_cfg.rewards['base_height_l2'].weight, -2.2)
        self.assertEqual(v34_cfg.rewards['base_height_l2'].params['target_height'], 0.308)
        self.assertEqual(v34_cfg.rewards['foot_clearance'].weight, -0.11)
        self.assertEqual(v34_cfg.rewards['foot_clearance'].params['target_height'], 0.102)
        self.assertEqual(v34_cfg.rewards['foot_clearance'].params['step_clearance_gain'], 0.82)

        # Floored speed-faded flight penalty & moderate all4 penalty:
        # at cmd=0.5 (<=1.00) -> -0.35
        # at cmd=1.40 (midpoint of [1.00, 1.80]) -> flight_scale=0.625 -> -0.21875
        # at cmd=2.0 (>=1.80) -> flight_scale=0.25 -> -0.0875
        # at all4=[1,1,1,1] -> -0.25
        gait_cmds = torch.tensor([
            [0.5, 0.0, 0.0],
            [1.40, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.85, 0.0, 0.0],
        ])
        found = torch.tensor([
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [1, 1, 1, 1],
        ], dtype=torch.int32)
        sensor = SimpleNamespace(
            primary_names=['FR_foot_collision', 'FL_foot_collision', 'RR_foot_collision', 'RL_foot_collision'],
            data=SimpleNamespace(found=found, current_contact_time=None),
        )
        gait_env = SimpleNamespace(
            num_envs=4,
            device=torch.device('cpu'),
            command_manager=SimpleNamespace(get_command=lambda _: gait_cmds),
            scene={'feet_ground_contact': sensor},
        )
        gait_term = rewards.feet_diagonal_trot_unclocked(
            RewardTermCfg(func=rewards.feet_diagonal_trot_unclocked, weight=fg.weight, params=fg.params),
            gait_env,
        )
        out = gait_term(gait_env, **dict(fg.params))
        torch.testing.assert_close(out, torch.tensor([-0.35, -0.21875, -0.0875, -0.25]), atol=1e-5, rtol=0.0)

        # Verify v=0 statue-freeze net reward on cmd=(0.85, 0, 0) with all4 contact is strictly < 0:
        cmd_stall = torch.tensor([[0.85, 0.0, 0.0]])
        robot_stall = SimpleNamespace(data=SimpleNamespace(
            root_link_lin_vel_b=torch.zeros(1, 3),
            root_link_ang_vel_b=torch.zeros(1, 3),
            root_link_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        ))
        stall_sensor = SimpleNamespace(
            primary_names=['FR_foot_collision', 'FL_foot_collision', 'RR_foot_collision', 'RL_foot_collision'],
            data=SimpleNamespace(found=torch.ones(1, 4, dtype=torch.int32), current_contact_time=None),
        )
        stall_env = SimpleNamespace(
            num_envs=1,
            device=torch.device('cpu'),
            command_manager=SimpleNamespace(get_command=lambda _: cmd_stall),
            scene={'robot': robot_stall, 'feet_ground_contact': stall_sensor},
        )
        tl = v34_cfg.rewards['track_linear_velocity']
        ta = v34_cfg.rewards['track_angular_velocity']
        tp = v34_cfg.rewards['terrain_progress']
        pl2 = v34_cfg.rewards['planar_vel_error_l2norm']
        yl1 = v34_cfg.rewards['yaw_vel_error_l1norm']
        r_lin = tl.weight * float(tl.func(RewardTermCfg(func=tl.func, weight=tl.weight, params=tl.params), stall_env)(stall_env, **tl.params)[0])
        r_ang = ta.weight * float(ta.func(RewardTermCfg(func=ta.func, weight=ta.weight, params=ta.params), stall_env)(stall_env, **ta.params)[0])
        r_prog = tp.weight * float(tp.func(RewardTermCfg(func=tp.func, weight=tp.weight, params=tp.params), stall_env)(stall_env, **tp.params)[0])
        r_pl2 = pl2.weight * float(pl2.func(RewardTermCfg(func=pl2.func, weight=pl2.weight, params=pl2.params), stall_env)(stall_env, **pl2.params)[0])
        r_yl1 = yl1.weight * float(yl1.func(stall_env, **yl1.params)[0])
        r_psp = psp.weight * float(psp.func(RewardTermCfg(func=psp.func, weight=psp.weight, params=psp.params), stall_env)(stall_env, **psp.params)[0])
        r_fg = fg.weight * float(out[3])
        net_stall = r_lin + r_ang + r_prog + r_pl2 + r_yl1 + r_psp + r_fg
        self.assertLess(net_stall, -0.15)

        def make_knee_env(heights):
            return SimpleNamespace(
                command_manager=SimpleNamespace(get_command=lambda _: torch.tensor([[0.85, 0.0, 0.0]])),
                scene={'knee_height_scan': SimpleNamespace(data=SimpleNamespace(heights=torch.tensor([heights], dtype=torch.float32)))},
            )

        self.assertEqual(
            float(rewards.knee_terrain_clearance_penalty(make_knee_env([0.059, 0.059, 0.083, 0.083]), **dict(kc.params))),
            0.0,
        )
        self.assertAlmostEqual(
            float(rewards.knee_terrain_clearance_penalty(make_knee_env([0.059, 0.059, 0.052, 0.083]), **dict(kc.params))),
            0.0024,
            places=6,
        )

        for target_profile, expected_snap in (
            ('paper_stable_rest_laplace_v33', v33_snap),
            ('paper_stable_rest_laplace_v32', v32_snap),
            ('paper_stable_rest_laplace_v31', v31_snap),
            ('paper_stable_rest_laplace_v30', v30_snap),
            ('paper_stable_rest_laplace_v29', v29_snap),
            ('paper_stable_rest_laplace_v25', v25_snap),
            ('paper_stable_rest_laplace_v14', v14_snap),
            ('legacy', legacy_snap),
            ('paper_stable_rest_laplace_v34', v34_snap),
        ):
            apply_him_reward_profile(v34_cfg, target_profile)
            self.assertEqual(expected_snap, configuration_snapshot(v34_cfg))

    def test_v35_virtual_batch_split_knee_and_round_trip(self):
        from types import SimpleNamespace
        from mjlab.managers.reward_manager import RewardTermCfg

        legacy_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='legacy'))
        v31_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v31'))
        v33_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v33'))
        v34_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v34'))
        v35_cfg = HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v35')
        v35_snap = configuration_snapshot(v35_cfg)

        self.assertEqual(v35_cfg.rewards['track_linear_velocity'].weight, 2.95)
        ang = v35_cfg.rewards['track_angular_velocity']
        self.assertEqual(ang.weight, 1.35)
        self.assertEqual(ang.params['std'], 0.22)
        self.assertEqual(ang.params['stall_yaw_floor'], 0.18)
        self.assertEqual(v35_cfg.rewards['terrain_progress'].weight, 0.56)
        self.assertEqual(v35_cfg.rewards['planar_vel_error_l2norm'].weight, -0.35)
        self.assertEqual(v35_cfg.rewards['yaw_vel_error_l1norm'].weight, -0.20)
        psp = v35_cfg.rewards['planar_stall_penalty']
        self.assertEqual(psp.weight, -0.72)
        self.assertEqual(psp.params['target_speed_cap'], 0.85)
        self.assertEqual(psp.params['target_speed_frac'], 0.60)
        fg = v35_cfg.rewards['foot_gait']
        self.assertEqual(fg.func, rewards.feet_diagonal_trot_unclocked)
        self.assertEqual(fg.weight, 0.20)
        self.assertEqual(fg.params['diag_reward'], 1.0)
        self.assertEqual(fg.params['non_diag_pair_penalty'], -0.78)
        self.assertEqual(fg.params['flight_penalty'], -0.38)
        self.assertEqual(fg.params['flight_speed_fade_start'], 1.00)
        self.assertEqual(fg.params['flight_speed_fade_end'], 1.80)
        self.assertEqual(fg.params['flight_speed_fade_min'], 0.28)
        self.assertEqual(fg.params['all4_penalty'], -0.30)
        kc = v35_cfg.rewards['knee_terrain_clearance']
        self.assertEqual(kc.weight, -18.0)
        self.assertEqual(kc.params['min_clearance'], 0.058)
        self.assertEqual(kc.params['front_min_clearance'], 0.058)
        self.assertEqual(kc.params['rear_min_clearance'], 0.082)
        self.assertEqual(kc.params['linear_weight'], 0.0)
        self.assertEqual(kc.params['front_linear_weight'], 0.0)
        self.assertEqual(kc.params['rear_linear_weight'], 0.05)
        self.assertEqual(v35_cfg.rewards['base_height_l2'].weight, -2.2)
        self.assertEqual(v35_cfg.rewards['base_height_l2'].params['target_height'], 0.308)
        self.assertEqual(v35_cfg.rewards['foot_clearance'].weight, -0.11)
        self.assertEqual(v35_cfg.rewards['foot_clearance'].params['target_height'], 0.102)
        self.assertEqual(v35_cfg.rewards['foot_clearance'].params['step_clearance_gain'], 0.82)

        gait_cmds = torch.tensor([
            [0.5, 0.0, 0.0],
            [1.40, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.85, 0.0, 0.0],
        ])
        found = torch.tensor([
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [1, 1, 1, 1],
        ], dtype=torch.int32)
        sensor = SimpleNamespace(
            primary_names=['FR_foot_collision', 'FL_foot_collision', 'RR_foot_collision', 'RL_foot_collision'],
            data=SimpleNamespace(found=found, current_contact_time=None),
        )
        gait_env = SimpleNamespace(
            num_envs=4,
            device=torch.device('cpu'),
            command_manager=SimpleNamespace(get_command=lambda _: gait_cmds),
            scene={'feet_ground_contact': sensor},
        )
        gait_term = rewards.feet_diagonal_trot_unclocked(
            RewardTermCfg(func=rewards.feet_diagonal_trot_unclocked, weight=fg.weight, params=fg.params),
            gait_env,
        )
        out = gait_term(gait_env, **dict(fg.params))
        torch.testing.assert_close(out, torch.tensor([-0.38, -0.2432, -0.1064, -0.30]), atol=1e-5, rtol=0.0)

        for target_profile, expected_snap in (
            ('paper_stable_rest_laplace_v34', v34_snap),
            ('paper_stable_rest_laplace_v33', v33_snap),
            ('paper_stable_rest_laplace_v31', v31_snap),
            ('legacy', legacy_snap),
            ('paper_stable_rest_laplace_v35', v35_snap),
        ):
            apply_him_reward_profile(v35_cfg, target_profile)
            self.assertEqual(expected_snap, configuration_snapshot(v35_cfg))

    def test_v36_capped_swing_and_virtual_batch_round_trip(self):
        legacy_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='legacy'))
        paper_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_aligned'))
        v35_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v35'))
        v36_cfg = HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v36')
        v36_snap = configuration_snapshot(v36_cfg)

        self.assertEqual(v36_cfg.rewards['excess_swing_time'].params['max_violation'], 3.0)
        self.assertEqual(v36_cfg.rewards['track_linear_velocity'].weight, 3.05)
        self.assertEqual(v36_cfg.rewards['track_angular_velocity'].weight, 1.35)
        self.assertEqual(v36_cfg.rewards['terrain_progress'].weight, 0.58)
        self.assertEqual(v36_cfg.rewards['planar_vel_error_l2norm'].weight, -0.48)
        self.assertEqual(v36_cfg.rewards['yaw_vel_error_l1norm'].weight, -0.22)
        psp = v36_cfg.rewards['planar_stall_penalty']
        self.assertEqual(psp.weight, -0.75)
        self.assertEqual(psp.params['target_speed_cap'], 0.88)
        self.assertEqual(psp.params['target_speed_frac'], 0.60)
        fg = v36_cfg.rewards['foot_gait']
        self.assertEqual(fg.weight, 0.22)
        self.assertEqual(fg.params['non_diag_pair_penalty'], -0.80)
        self.assertEqual(fg.params['flight_penalty'], -0.40)
        self.assertEqual(fg.params['flight_speed_fade_start'], 1.00)
        self.assertEqual(fg.params['flight_speed_fade_end'], 1.85)
        self.assertEqual(fg.params['flight_speed_fade_min'], 0.30)
        self.assertEqual(fg.params['all4_penalty'], -0.30)
        kc = v36_cfg.rewards['knee_terrain_clearance']
        self.assertEqual(kc.params['front_min_clearance'], 0.058)
        self.assertEqual(kc.params['front_linear_weight'], 0.0)
        self.assertEqual(kc.params['rear_min_clearance'], 0.084)
        self.assertEqual(kc.params['rear_linear_weight'], 0.03)
        self.assertEqual(v36_cfg.rewards['base_height_l2'].weight, -2.0)
        self.assertEqual(v36_cfg.rewards['base_height_l2'].params['target_height'], 0.305)

        for target_profile, expected_snap in (
            ('paper_stable_rest_laplace_v35', v35_snap),
            ('paper_aligned', paper_snap),
            ('legacy', legacy_snap),
            ('paper_stable_rest_laplace_v36', v36_snap),
        ):
            apply_him_reward_profile(v36_cfg, target_profile)
            self.assertEqual(expected_snap, configuration_snapshot(v36_cfg))
            if target_profile == 'paper_stable_rest_laplace_v35':
                self.assertNotIn('max_violation', v36_cfg.rewards['excess_swing_time'].params)

    def test_v37_aux_state_and_7_0_reward_profile(self):
        from dataclasses import fields
        from mjlab.envs import ManagerBasedRlEnvCfg

        base_lp = HIMloco_Go2_LPACRL_env_cfg()
        self.assertIs(base_lp.enable_aux_terrain_state, False)
        self.assertNotIn('aux_state', base_lp.observations)
        self.assertNotIn('knee_height_scaled', base_lp.observations['critic'].terms)
        self.assertNotIn('terrain_plane_body', base_lp.observations['critic'].terms)

        base_values = {f.name: getattr(base_lp, f.name) for f in fields(ManagerBasedRlEnvCfg)}
        aux_lp = HIMLpAcrlGo2EnvCfg(enable_aux_terrain_state=True, **deepcopy(base_values))
        # Actor observation group stays 100% blind and untouched.
        self.assertEqual(
            configuration_snapshot(aux_lp.observations['actor']),
            configuration_snapshot(base_lp.observations['actor']),
        )
        # Check instance isolation on base_lp after creating aux_lp.
        self.assertNotIn('aux_state', base_lp.observations)
        self.assertIn('aux_state', aux_lp.observations)
        aux_grp = aux_lp.observations['aux_state']
        self.assertEqual(aux_grp.history_length, 0)
        self.assertIs(aux_grp.enable_corruption, False)
        self.assertIs(aux_grp.concatenate_terms, True)
        self.assertEqual(
            list(aux_grp.terms.keys()),
            ['foot_contact', 'foot_height_scaled', 'knee_height_scaled', 'terrain_plane_body'],
        )
        self.assertIn('knee_height_scaled', aux_lp.observations['critic'].terms)
        self.assertIn('terrain_plane_body', aux_lp.observations['critic'].terms)
        sensor_names = {s.name for s in aux_lp.scene.sensors}
        self.assertIn('him_base_height_scan', sensor_names)
        self.assertIn('knee_height_scan', sensor_names)

        # Reward profile v37 checks + round-trip back to v36 and legacy.
        v37_cfg = HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v37')
        v37_snap = configuration_snapshot(v37_cfg)
        self.assertEqual(v37_cfg.rewards['action_rate_l2'].weight, -0.008)
        self.assertEqual(v37_cfg.rewards['smoothness_l2'].weight, -0.0035)
        self.assertEqual(v37_cfg.rewards['joint_acc_l2'].weight, -1.5e-7)
        lin = v37_cfg.rewards['track_linear_velocity']
        self.assertEqual(lin.weight, 3.15)
        self.assertEqual(lin.params['fine_std'], 0.14)
        self.assertEqual(lin.params['mid_std'], 0.42)
        self.assertEqual(lin.params['coarse_std'], 1.15)
        self.assertEqual(lin.params['fine_weight'], 0.45)
        self.assertEqual(lin.params['mid_weight'], 0.35)
        self.assertEqual(lin.params['yaw_err_deadzone'], 0.12)
        self.assertEqual(lin.params['yaw_cmd_rate_gain'], 0.06)
        self.assertEqual(lin.params['min_yaw_gate'], 0.25)
        tp = v37_cfg.rewards['terrain_progress']
        self.assertEqual(tp.weight, 0.60)
        self.assertEqual(tp.params['yaw_err_deadzone'], 0.12)
        self.assertEqual(tp.params['yaw_cmd_rate_gain'], 0.06)
        self.assertEqual(tp.params['min_yaw_gate'], 0.25)
        self.assertEqual(v37_cfg.rewards['planar_vel_error_l2norm'].weight, -0.60)
        ang = v37_cfg.rewards['track_angular_velocity']
        self.assertEqual(ang.weight, 1.48)
        self.assertEqual(ang.params['std'], 0.19)
        self.assertEqual(ang.params['stall_yaw_floor'], 0.18)
        self.assertEqual(v37_cfg.rewards['yaw_vel_error_l1norm'].weight, -0.32)
        psp = v37_cfg.rewards['planar_stall_penalty']
        self.assertEqual(psp.weight, -0.78)
        self.assertEqual(psp.params['target_speed_cap'], 0.92)
        self.assertEqual(psp.params['target_speed_frac'], 0.60)
        kc = v37_cfg.rewards['knee_terrain_clearance']
        self.assertEqual(kc.weight, -20.0)
        self.assertEqual(kc.params['min_clearance'], 0.058)
        self.assertEqual(kc.params['front_min_clearance'], 0.058)
        self.assertEqual(kc.params['front_linear_weight'], 0.0)
        self.assertEqual(kc.params['rear_min_clearance'], 0.090)
        self.assertEqual(kc.params['rear_linear_weight'], 0.10)
        self.assertEqual(v37_cfg.rewards['base_height_l2'].weight, -2.2)
        self.assertEqual(v37_cfg.rewards['base_height_l2'].params['target_height'], 0.308)
        fc = v37_cfg.rewards['foot_clearance']
        self.assertEqual(fc.weight, -0.115)
        self.assertEqual(fc.params['target_height'], 0.103)
        self.assertEqual(fc.params['step_clearance_gain'], 0.85)
        fg = v37_cfg.rewards['foot_gait']
        self.assertEqual(fg.weight, 0.20)
        self.assertEqual(fg.params['non_diag_pair_penalty'], -0.80)
        self.assertEqual(fg.params['flight_penalty'], -0.38)
        self.assertEqual(fg.params['flight_speed_fade_min'], 0.28)
        self.assertEqual(fg.params['all4_penalty'], -0.35)
        self.assertEqual(v37_cfg.rewards['is_terminated'].weight, -240.0)
        self.assertEqual(v37_cfg.rewards['excess_swing_time'].params['max_violation'], 3.0)

        v36_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v36'))
        legacy_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='legacy'))
        for target_profile, expected_snap in (
            ('paper_stable_rest_laplace_v36', v36_snap),
            ('legacy', legacy_snap),
            ('paper_stable_rest_laplace_v37', v37_snap),
        ):
            apply_him_reward_profile(v37_cfg, target_profile)
            self.assertEqual(expected_snap, configuration_snapshot(v37_cfg))

    def test_paper_stable_rest_laplace_v38_reward_profile(self):
        v37_cfg = HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v37')
        v37_snap = configuration_snapshot(v37_cfg)
        v38_cfg = HIMloco_Go2_env_cfg(reward_profile='paper_stable_rest_laplace_v38')
        v38_snap = configuration_snapshot(v38_cfg)

        kc = v38_cfg.rewards['knee_terrain_clearance']
        self.assertEqual(kc.weight, -24.0)
        self.assertEqual(kc.params['min_clearance'], 0.062)
        self.assertEqual(kc.params['front_min_clearance'], 0.062)
        self.assertEqual(kc.params['front_linear_weight'], 0.02)
        self.assertEqual(kc.params['rear_min_clearance'], 0.095)
        self.assertEqual(kc.params['rear_linear_weight'], 0.15)
        self.assertEqual(v38_cfg.rewards['base_height_l2'].weight, -2.5)
        self.assertEqual(v38_cfg.rewards['base_height_l2'].params['target_height'], 0.312)
        fc = v38_cfg.rewards['foot_clearance']
        self.assertEqual(fc.weight, -0.12)
        self.assertEqual(fc.params['target_height'], 0.105)
        self.assertEqual(fc.params['step_clearance_gain'], 0.88)
        self.assertEqual(v38_cfg.rewards['is_terminated'].weight, -280.0)
        # Tracking, gait, stall, and damping remain identical to v37.
        for unmodified in (
            'track_linear_velocity', 'track_angular_velocity', 'terrain_progress',
            'planar_vel_error_l2norm', 'yaw_vel_error_l1norm', 'planar_stall_penalty',
            'foot_gait', 'action_rate_l2', 'smoothness_l2', 'joint_acc_l2', 'excess_swing_time',
        ):
            self.assertEqual(
                configuration_snapshot(v38_cfg.rewards[unmodified]),
                configuration_snapshot(v37_cfg.rewards[unmodified]),
            )

        legacy_snap = configuration_snapshot(HIMloco_Go2_env_cfg(reward_profile='legacy'))
        for target_profile, expected_snap in (
            ('paper_stable_rest_laplace_v37', v37_snap),
            ('legacy', legacy_snap),
            ('paper_stable_rest_laplace_v38', v38_snap),
        ):
            apply_him_reward_profile(v38_cfg, target_profile)
            self.assertEqual(expected_snap, configuration_snapshot(v38_cfg))

    def test_7_1_recipe_constants_and_selection(self):
        from src.tasks.velocity.mdp.lp_acrl import LearningProgressSampler, LpAcrlConfig, terrain_level_prior_weight

        self.assertEqual(VERSION, '7.1')
        self.assertEqual(REWARD_PROFILE, 'paper_stable_rest_laplace_v38')
        self.assertEqual(CAPACITY_CASES, ((4096, 8),))
        self.assertEqual(ROLLOUT_STEPS, 24)
        self.assertEqual(ROLLOUT_CHUNKS, 4)
        self.assertEqual(GRADIENT_ACCUMULATION_STEPS, 4)
        self.assertEqual(EPOCHS, 5)
        self.assertEqual(MINIBATCH_SAMPLES, 49152)
        self.assertEqual(FIRST_REVIEW, 1501)
        self.assertEqual(ACTOR_HISTORY_LENGTH, 24)
        self.assertIs(ENABLE_AUX_TERRAIN_STATE, True)
        self.assertEqual(FOOT_FRICTION_RANGE, (0.54, 0.72))
        self.assertEqual(EPISODE_LENGTH_S, 20.0)
        self.assertEqual(PUSH_INTERVAL_S, (8.0, 12.0))
        self.assertIs(PUSH_PLANAR_ONLY, True)
        self.assertEqual(TASK_PRIOR_PROFILE, 'benchmark_aligned_v7')
        self.assertEqual(LP_WINDOW_SIZE, 6)
        self.assertEqual(LP_TEMPERATURE, 0.20)
        self.assertEqual(LP_REFERENCE_MIX_RATIO, 0.12)
        self.assertEqual(LEARNING_RATE, 2.5e-4)
        self.assertEqual(ENCODER_LEARNING_RATE, 0.0005)
        self.assertEqual(MIN_LEARNING_RATE, 1.0e-4)
        self.assertEqual(MAX_LEARNING_RATE, 4.0e-4)
        self.assertEqual(DESIRED_KL, 0.0140)
        self.assertEqual(ENTROPY_COEF, 0.0016)
        self.assertEqual(SWAP_LOSS_COEF, 1.0)
        self.assertEqual(ESTIMATION_LOSS_COEF, 2.5)
        self.assertEqual(AUX_OBS_GROUP, 'aux_state')
        self.assertEqual(AUX_STATE_DIM, 16)
        self.assertEqual(AUX_HIDDEN_DIMS, (256, 128))
        self.assertEqual(AUX_LOSS_COEF, 2.0)
        self.assertEqual(RESUME_KL_GRACE_ITERS, 16)
        self.assertEqual(ACTOR_MIRROR_LOSS_COEF, 0.0)
        self.assertEqual(ACTOR_MIRROR_CHUNK_SIZE, 4096)
        self.assertIs(ACTOR_MIRROR_PHASE_NEGATE, False)
        self.assertEqual(ACTOR_MIRROR_WARMUP_ITERS, 0)
        self.assertEqual(SOURCE_ENCODER_HIDDEN_DIMS, (512, 256, 128))
        self.assertIs(SOURCE_ENCODER_DECOUPLE_VELOCITY, True)
        self.assertEqual(VELOCITY_CONV_CHANNELS, 128)
        self.assertEqual(VELOCITY_CONV_DILATIONS, (1, 2, 4))
        self.assertEqual(VELOCITY_HIDDEN_DIMS, (256, 128))
        self.assertEqual(ACTOR_TEMPORAL_CHANNELS, 128)
        self.assertEqual(ACTOR_TEMPORAL_DIM, 64)
        self.assertEqual(ACTOR_TEMPORAL_MODE, 'pool6')
        self.assertIs(ACTOR_TEMPORAL_LAYERNORM, True)
        self.assertEqual(len(COMMAND_REFERENCE), 21)
        self.assertTrue(math.isclose(math.fsum(COMMAND_REFERENCE), 1., rel_tol=0., abs_tol=1e-12))

        self.assertEqual(
            terrain_level_prior_weight('rough_slopes', 5, 'benchmark_aligned_v7'),
            3.4,
        )
        self.assertEqual(
            terrain_level_prior_weight('pyramid_stairs_inv', 4, 'benchmark_aligned_v7'),
            5.2,
        )
        lp_cfg=LpAcrlConfig(
            command_profile='tracking_v1_3_intent',
            terrain_profile='complete_v1',
            command_reference=COMMAND_REFERENCE,
            task_prior_profile='benchmark_aligned_v7',
            reference_mix_ratio=LP_REFERENCE_MIX_RATIO,
        )
        sampler=LearningProgressSampler(lp_cfg, seed=66)
        self.assertEqual(sampler.contract['version'], 8)
        indices=torch.tensor([task.command_index for task in sampler.tasks])
        mass=torch.zeros(21, dtype=torch.float64).scatter_add_(0, indices, sampler.probabilities)
        torch.testing.assert_close(mass, torch.tensor(COMMAND_REFERENCE, dtype=torch.float64), rtol=0, atol=1e-15)

        rows=[self.row(4096,8,18.0)]
        selected=select_capacity(rows)
        self.assertEqual((selected['num_envs'], selected['mini_batches']), (4096, 8))
        self.assertEqual(selected['num_envs']*ROLLOUT_STEPS*ROLLOUT_CHUNKS//selected['mini_batches'], MINIBATCH_SAMPLES)

    def test_no_missing_case_or_nonfinite_timing_or_memory_override(self):
        with self.assertRaises(ValueError):select_capacity([])
        for times in ([1.]*28,[math.nan]*29,[-1.]*29):
            with self.assertRaises(ValueError):summarize_capacity(4096,8,times,[[90,13000,16311]]*24)
        with self.assertRaises(ValueError):summarize_capacity(4096,8,[1.]*29,[[99,16200,16311]]*24)

    def test_fresh_and_resume_commands_and_real_cli_capture(self):
        template=[
            'python','-u','-m','scripts.train','Unitree-Go2-HIM-LP-ACRL',
            '--checkpoint-file','old.pt','--agent.resume','True',
            '--env.terminate-body-ground-contact','True',
            '--env.lp-acrl.terrain-representation','bank',
            '--env.lp-acrl.patch-size','128',
            '--env.lp-acrl.temperature','0.1',
            '--env.lp-acrl.use-epte-sp','True',
            '--env.lp-acrl.sampling','adaptive',
            '--env.lp-acrl.command-profile','tracking_v1_3_intent',
            '--env.lp-acrl.terrain-profile','complete_v1',
            '--env.lp-acrl.initial-state-profile','terrain_poses_v1',
            '--env.command-preparation-seconds','(0.5,1.5)',
            '--env.terrain-ray-bvh-leaf-size','32',
            '--agent.clip-actions','100.0',
            '--agent.logger','tensorboard',
            '--agent.algorithm.actor-mirror-loss-coef','0.0',
            '--enable-nan-guard','True',
            '--env.sim.nan-guard.buffer-size','200',
            '--env.sim.nan-guard.max-envs-to-dump','5',
        ]
        cmd=training_command(template,'/frozen/6.0','/output/train',num_envs=4096,mini_batches=8,
                             target=3001,tag='fresh')
        flags=flags_from_command(cmd)
        self.assertNotIn('--checkpoint-file',flags)
        self.assertEqual(flags['--agent.run-name'],'him_blind_7_1_decoupled_fresh_env4096_seed42')
        self.assertEqual(flags['--agent.resume'],'False')
        self.assertEqual(flags['--total-iterations'],'3001')
        self.assertEqual(flags['--agent.algorithm.rollout-chunks'],str(ROLLOUT_CHUNKS))
        self.assertEqual(flags['--agent.algorithm.gradient-accumulation-steps'],str(GRADIENT_ACCUMULATION_STEPS))
        self.assertEqual(flags['--env.actor-history-length'],str(ACTOR_HISTORY_LENGTH))
        self.assertEqual(flags['--env.enable-aux-terrain-state'],'True')
        self.assertEqual(flags['--env.episode-length-s'],str(EPISODE_LENGTH_S))
        self.assertEqual(flags['--env.push-interval-s'],'(8.0,12.0)')
        self.assertEqual(flags['--env.push-planar-only'],'True')
        self.assertEqual(flags['--env.lp-acrl.task-prior-profile'],TASK_PRIOR_PROFILE)
        self.assertEqual(flags['--env.lp-acrl.window-size'],str(LP_WINDOW_SIZE))
        self.assertEqual(flags['--env.lp-acrl.temperature'],str(LP_TEMPERATURE))
        self.assertEqual(flags['--env.lp-acrl.reference-mix-ratio'],str(LP_REFERENCE_MIX_RATIO))
        self.assertEqual(flags['--agent.algorithm.learning-rate'],str(LEARNING_RATE))
        self.assertEqual(flags['--agent.algorithm.encoder-learning-rate'],str(ENCODER_LEARNING_RATE))
        self.assertEqual(flags['--agent.algorithm.min-learning-rate'],str(MIN_LEARNING_RATE))
        self.assertEqual(flags['--agent.algorithm.max-learning-rate'],str(MAX_LEARNING_RATE))
        self.assertEqual(flags['--agent.algorithm.desired-kl'],str(DESIRED_KL))
        self.assertEqual(flags['--agent.algorithm.entropy-coef'],str(ENTROPY_COEF))
        self.assertEqual(flags['--agent.algorithm.temperature'],str(HIM_TEMPERATURE))
        self.assertEqual(flags['--agent.algorithm.swap-loss-coef'],str(SWAP_LOSS_COEF))
        self.assertEqual(flags['--agent.algorithm.estimation-loss-coef'],str(ESTIMATION_LOSS_COEF))
        self.assertEqual(flags['--agent.algorithm.aux-obs-group'],AUX_OBS_GROUP)
        self.assertEqual(flags['--agent.algorithm.aux-loss-coef'],str(AUX_LOSS_COEF))
        self.assertEqual(flags['--agent.algorithm.resume-kl-grace-iters'],str(RESUME_KL_GRACE_ITERS))
        self.assertEqual(flags['--agent.algorithm.actor-mirror-loss-coef'],str(ACTOR_MIRROR_LOSS_COEF))
        self.assertEqual(flags['--agent.algorithm.actor-mirror-chunk-size'],str(ACTOR_MIRROR_CHUNK_SIZE))
        self.assertEqual(flags['--agent.algorithm.actor-mirror-phase-negate'],str(ACTOR_MIRROR_PHASE_NEGATE))
        self.assertEqual(flags['--agent.algorithm.actor-mirror-warmup-iters'],str(ACTOR_MIRROR_WARMUP_ITERS))
        self.assertEqual(flags['--agent.algorithm.source-encoder.hidden-dims'],'(512,256,128)')
        self.assertEqual(flags['--agent.algorithm.source-encoder.decouple-velocity-estimator'],'True')
        self.assertEqual(flags['--agent.algorithm.source-encoder.velocity-conv-channels'],'128')
        self.assertEqual(flags['--agent.algorithm.source-encoder.velocity-conv-dilations'],'(1,2,4)')
        self.assertEqual(flags['--agent.algorithm.source-encoder.velocity-hidden-dims'],'(256,128)')
        self.assertEqual(flags['--agent.algorithm.source-encoder.aux-state-dim'],'16')
        self.assertEqual(flags['--agent.algorithm.source-encoder.aux-hidden-dims'],'(256,128)')
        self.assertEqual(flags['--agent.algorithm.source-encoder.actor-temporal-channels'],'128')
        self.assertEqual(flags['--agent.algorithm.source-encoder.actor-temporal-dim'],'64')
        self.assertEqual(flags['--agent.algorithm.source-encoder.actor-temporal-mode'],'pool6')
        self.assertEqual(flags['--agent.algorithm.source-encoder.actor-temporal-layernorm'],'True')
        self.assertEqual(flags['--agent.algorithm.kl-adapt-scope'],KL_ADAPT_SCOPE)

        from scripts.node224_ctl import default_recipe_flags
        node_flags = default_recipe_flags(
            repo_root=Path('/frozen/7.0'),
            version=VERSION,
            reward_profile=REWARD_PROFILE,
            num_envs=4096,
            mini_batches=8,
            total_iterations=3001,
            seed=42,
            run_name=flags['--agent.run-name'],
        )
        for key in (
            '--agent.algorithm.learning-rate',
            '--env.enable-aux-terrain-state',
            '--agent.algorithm.aux-obs-group',
            '--agent.algorithm.aux-loss-coef',
            '--agent.algorithm.resume-kl-grace-iters',
            '--agent.algorithm.source-encoder.aux-state-dim',
            '--agent.algorithm.source-encoder.aux-hidden-dims',
            '--agent.algorithm.source-encoder.actor-temporal-channels',
            '--agent.algorithm.source-encoder.actor-temporal-dim',
            '--agent.algorithm.source-encoder.actor-temporal-layernorm',
        ):
            self.assertEqual(node_flags[key], flags[key])

        args=capture_configuration(cmd)
        self.assertEqual(args.agent.algorithm.rollout_chunks, ROLLOUT_CHUNKS)
        self.assertEqual(args.agent.algorithm.gradient_accumulation_steps, GRADIENT_ACCUMULATION_STEPS)
        self.assertEqual(args.env.observations['actor'].history_length, ACTOR_HISTORY_LENGTH)
        self.assertIs(args.env.enable_aux_terrain_state, True)
        self.assertIn('aux_state', args.env.observations)
        self.assertEqual(args.env.lp_acrl.temperature, LP_TEMPERATURE)
        self.assertEqual(args.env.lp_acrl.reference_mix_ratio, LP_REFERENCE_MIX_RATIO)
        self.assertEqual(tuple(args.env.events['foot_friction'].params['ranges']), FOOT_FRICTION_RANGE)
        self.assertEqual(args.env.episode_length_s, EPISODE_LENGTH_S)
        self.assertEqual(args.env.episode_length_s, 20.0)
        self.assertEqual(tuple(args.env.events['push_robot'].interval_range_s), PUSH_INTERVAL_S)
        self.assertEqual(set(args.env.events['push_robot'].params['velocity_range']), {'x', 'y'})
        self.assertEqual(tuple(args.agent.algorithm.source_encoder.hidden_dims), SOURCE_ENCODER_HIDDEN_DIMS)
        self.assertIs(args.agent.algorithm.source_encoder.decouple_velocity_estimator, True)
        self.assertEqual(args.agent.algorithm.source_encoder.velocity_conv_channels, VELOCITY_CONV_CHANNELS)
        self.assertEqual(tuple(args.agent.algorithm.source_encoder.velocity_conv_dilations), VELOCITY_CONV_DILATIONS)
        self.assertEqual(tuple(args.agent.algorithm.source_encoder.velocity_hidden_dims), VELOCITY_HIDDEN_DIMS)
        self.assertEqual(args.agent.algorithm.source_encoder.aux_state_dim, AUX_STATE_DIM)
        self.assertEqual(tuple(args.agent.algorithm.source_encoder.aux_hidden_dims), AUX_HIDDEN_DIMS)
        self.assertEqual(args.agent.algorithm.source_encoder.actor_temporal_channels, ACTOR_TEMPORAL_CHANNELS)
        self.assertEqual(args.agent.algorithm.source_encoder.actor_temporal_dim, ACTOR_TEMPORAL_DIM)
        self.assertEqual(args.agent.algorithm.source_encoder.actor_temporal_mode, ACTOR_TEMPORAL_MODE)
        self.assertIs(args.agent.algorithm.source_encoder.actor_temporal_layernorm, True)
        self.assertEqual(args.agent.algorithm.aux_obs_group, AUX_OBS_GROUP)
        self.assertEqual(args.agent.algorithm.aux_loss_coef, AUX_LOSS_COEF)
        self.assertEqual(args.agent.algorithm.resume_kl_grace_iters, RESUME_KL_GRACE_ITERS)
        self.assertEqual(args.agent.algorithm.kl_adapt_scope, KL_ADAPT_SCOPE)
        self.assertEqual(args.agent.algorithm.learning_rate, LEARNING_RATE)
        self.assertEqual(args.agent.algorithm.min_learning_rate, MIN_LEARNING_RATE)
        self.assertEqual(args.agent.algorithm.max_learning_rate, MAX_LEARNING_RATE)
        self.assertEqual(args.agent.algorithm.temperature, HIM_TEMPERATURE)
        self.assertEqual(args.agent.algorithm.swap_loss_coef, SWAP_LOSS_COEF)
        self.assertEqual(args.agent.algorithm.estimation_loss_coef, ESTIMATION_LOSS_COEF)
        self.assertEqual(args.agent.algorithm.actor_mirror_loss_coef, ACTOR_MIRROR_LOSS_COEF)
        self.assertEqual(args.agent.algorithm.actor_mirror_chunk_size, ACTOR_MIRROR_CHUNK_SIZE)
        self.assertIs(args.agent.algorithm.actor_mirror_phase_negate, ACTOR_MIRROR_PHASE_NEGATE)
        self.assertEqual(args.agent.algorithm.actor_mirror_warmup_iters, ACTOR_MIRROR_WARMUP_ITERS)
        resume_cmd=training_command(template,'/frozen/6.0','/output/train',num_envs=4096,mini_batches=8,
                                    target=12001,tag='resume_12001',checkpoint='/ckpt/model_9000.pt')
        rflags=flags_from_command(resume_cmd)
        self.assertEqual(rflags['--checkpoint-file'],'/ckpt/model_9000.pt')
        self.assertEqual(rflags['--agent.resume'],'True')
        with self.assertRaises(ValueError):training_command(template,'/a','/b',num_envs=4096,
            mini_batches=8,target=30002,tag='illegal')
        with self.assertRaises(ValueError):training_command(template,'/a','/b',num_envs=32768,
            mini_batches=8,target=9001,tag='unreviewed')

    def test_live_startup_timing_uses_exact_prefix_even_if_supervisor_observes_later(self):
        from scripts.run_him_accuracy_candidate import capacity_from_files
        with TemporaryDirectory() as name:
            folder=Path(name)
            (folder/'train.log').write_text('Iteration time: 5.0s\n'*31)
            (folder/'train.gpu.csv').write_text('time,90,13000,16311,200\n'*24)
            result=capacity_from_files(folder,'train',4096,8,first_updates_only=True)
            self.assertEqual(result['measured_updates'],24)
            with self.assertRaises(ValueError):capacity_from_files(folder,'train',4096,8)


if __name__=='__main__':unittest.main()
