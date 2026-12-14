"""HIM Table 5 equations, coordinate conventions, and profile switching."""

import math
from types import SimpleNamespace
import unittest

import torch

from mjlab.envs import mdp as envs_mdp
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply
from src.tasks.velocity.config.go2.env_cfgs import HIMloco_Go2_env_cfg, unitree_go2_rough_env_cfg
from src.tasks.velocity.mdp import rewards
from src.tasks.velocity.mdp.reward_profiles import apply_him_reward_profile


class HIMPaperRewardTests(unittest.TestCase):
  def test_explicit_paper_profile_has_exactly_the_eleven_table_five_terms(self):
    expected = {
      "track_linear_velocity": 1.0, "track_angular_velocity": 0.5,
      "vertical_velocity_l2": -2.0, "body_ang_vel": -0.05,
      "body_orientation_l2": -0.2, "joint_acc_l2": -2.5e-7,
      "joint_power": -2e-5, "base_height_l2": -1.0,
      "foot_clearance": -0.01, "action_rate_l2": -0.01,
      "smoothness_l2": -0.01,
    }
    for play in (False, True):
      with self.subTest(play=play):
        cfg = HIMloco_Go2_env_cfg(play=play, reward_profile="paper_aligned")
        self.assertEqual({k: v.weight for k, v in cfg.rewards.items() if v.weight}, expected)
        self.assertEqual(cfg.rewards["base_height_l2"].params["target_height"], 0.30)
        self.assertEqual(cfg.rewards["foot_clearance"].params["target_height"], -0.20)
        sensor = next(s for s in cfg.scene.sensors if s.name == "him_base_height_scan")
        self.assertEqual(sensor.ray_alignment, "yaw")
        self.assertEqual(sensor.pattern.size, (0.3, 0.4))
        self.assertEqual(sensor.pattern.resolution, 0.05)

  def test_tracking_matches_the_paper_scales_and_separates_stabilization(self):
    command = torch.tensor([[0.2, 0.3, 0.4], [0.3, 0.2, -0.4]])
    env = SimpleNamespace(
      scene={"robot": SimpleNamespace(data=SimpleNamespace(
        root_link_lin_vel_b=torch.tensor([[0., 0., 3.], [0., 0., -3.]]),
        root_link_ang_vel_b=torch.tensor([[2., 3., 0.], [-2., -3., 0.]]),
      ))},
      command_manager=SimpleNamespace(get_command=lambda _: command),
    )
    cfg = HIMloco_Go2_env_cfg(reward_profile="paper_aligned")
    lin = cfg.rewards["track_linear_velocity"]
    yaw = cfg.rewards["track_angular_velocity"]
    torch.testing.assert_close(lin.func(env, **lin.params), torch.full((2,), math.exp(-0.13 / 0.25)))
    torch.testing.assert_close(
      yaw.func(env, **yaw.params) * yaw.weight,
      torch.full((2,), 0.5 * math.exp(-0.16 / 0.25)),
    )

  def test_foot_height_uses_body_coordinates_and_squared_error(self):
    angle = 0.7
    orientation = torch.tensor([[math.cos(angle / 2), math.sin(angle / 2), 0., 0.]])
    position_b = torch.tensor([[[.2, .1, -.1], [-.2, -.1, -.3]]])
    velocity_b = torch.tensor([[[3., 4., 1.], [0., 2., -1.]]])
    root_position = torch.tensor([[2., -3., 5.]])
    root_velocity = torch.tensor([[.5, -.8, .4]])
    foot_orientation = orientation[:, None].expand(-1, 2, -1)
    data = SimpleNamespace(
      root_link_pos_w=root_position, root_link_quat_w=orientation,
      root_link_lin_vel_w=root_velocity,
      site_pos_w=quat_apply(foot_orientation, position_b) + root_position[:, None],
      site_lin_vel_w=quat_apply(foot_orientation, velocity_b) + root_velocity[:, None],
    )
    env = SimpleNamespace(scene={"robot": SimpleNamespace(data=data)})
    value = rewards.feet_clearance_body_frame(env, -.2, SceneEntityCfg("robot"))
    torch.testing.assert_close(value, torch.tensor([.1**2 * 5 + .1**2 * 2]))
    data.root_link_pos_w += torch.tensor([[9., -7., 4.]])
    data.site_pos_w += torch.tensor([[[9., -7., 4.]]])
    torch.testing.assert_close(
      rewards.feet_clearance_body_frame(env, -.2, SceneEntityCfg("robot")), value,
    )
    data.site_lin_vel_w = root_velocity[:, None].expand(-1, 2, -1).clone()
    torch.testing.assert_close(
      rewards.feet_clearance_body_frame(env, -.2, SceneEntityCfg("robot")), torch.zeros(1),
    )

  def test_body_height_follows_local_terrain_and_joint_power_keeps_both_signs(self):
    robot_data = SimpleNamespace(
      root_link_pos_w=torch.tensor([[0., 0., 1.4], [0., 0., .6]]),
      joint_vel=torch.tensor([[2., -3.], [-2., 3.]]),
      qfrc_actuator=torch.tensor([[-4., -5.], [4., 5.]]),
    )
    ray_data = SimpleNamespace(hit_pos_w=torch.tensor([
      [[0., 0., 1.0], [0., 0., 1.2]], [[0., 0., 0.0], [0., 0., .2]],
    ]))
    env = SimpleNamespace(scene={
      "robot": SimpleNamespace(data=robot_data), "ground": SimpleNamespace(data=ray_data),
    })
    cost = rewards.base_height_above_terrain_l2(env, .3, "ground")
    torch.testing.assert_close(cost, torch.tensor([0., .04]), atol=1e-7, rtol=1e-5)
    robot_data.root_link_pos_w[:, 2] += 2
    ray_data.hit_pos_w[..., 2] += 2
    torch.testing.assert_close(rewards.base_height_above_terrain_l2(env, .3, "ground"), cost)
    torch.testing.assert_close(rewards.joint_power_l1(env), torch.full((2,), 23.))

  def test_acceleration_uses_policy_step_history_and_resets_selected_envs(self):
    velocity = torch.tensor([[1., 2.], [3., 4.]])
    env = SimpleNamespace(step_dt=.02, scene={
      "robot": SimpleNamespace(data=SimpleNamespace(joint_vel=velocity)),
    })
    term = rewards.him_joint_acceleration_l2(RewardTermCfg(func=rewards.him_joint_acceleration_l2, weight=1), env)
    torch.testing.assert_close(term(env), torch.zeros(2))
    velocity += 1
    torch.testing.assert_close(term(env), torch.full((2,), 5000.))
    term.reset(torch.tensor([0]))
    torch.testing.assert_close(term(env), torch.tensor([0., 0.]))
    velocity[0] += 1
    torch.testing.assert_close(term(env), torch.tensor([5000., 0.]))
    term.reset()
    torch.testing.assert_close(term(env), torch.zeros(2))

  def test_switching_back_to_old_profiles_restores_every_old_weight(self):
    cfg = HIMloco_Go2_env_cfg(reward_profile="paper_aligned")
    for profile in ("legacy", "standing_pose", "split_tracking", "revised", "revised_strong_action", "baseline_v2"):
      with self.subTest(profile=profile):
        reference = HIMloco_Go2_env_cfg(reward_profile=profile)
        apply_him_reward_profile(cfg, profile)
        self.assertEqual({k: v.weight for k, v in cfg.rewards.items()},
                         {k: v.weight for k, v in reference.rewards.items()})
        expected_acceleration = (rewards.him_joint_acceleration_l2 if profile == "baseline_v2"
                                 else envs_mdp.joint_acc_l2)
        self.assertIs(cfg.rewards["joint_acc_l2"].func, expected_acceleration)
        self.assertNotIn("foot_clearance", cfg.rewards)
        for name, term in cfg.rewards.items():
          self.assertIs(term.func, reference.rewards[name].func)
        apply_him_reward_profile(cfg, "paper_aligned")

  def test_profile_override_provisions_its_sensor_without_changing_task(self):
    cfg = HIMloco_Go2_env_cfg()
    self.assertNotIn("him_base_height_scan", {s.name for s in cfg.scene.sensors})
    terrain, curriculum = cfg.scene.terrain, cfg.curriculum
    apply_him_reward_profile(cfg, "paper_aligned")
    self.assertEqual(sum(s.name == "him_base_height_scan" for s in cfg.scene.sensors), 1)
    apply_him_reward_profile(cfg, "paper_aligned")
    self.assertEqual(sum(s.name == "him_base_height_scan" for s in cfg.scene.sensors), 1)
    apply_him_reward_profile(cfg, "baseline_v2")
    self.assertNotIn("him_base_height_scan", {s.name for s in cfg.scene.sensors})
    self.assertIs(cfg.scene.terrain, terrain)
    self.assertIs(cfg.curriculum, curriculum)

  def test_old_profiles_preserve_the_general_go2_foot_clearance_term(self):
    cfg = unitree_go2_rough_env_cfg()
    original = cfg.rewards["foot_clearance"]
    apply_him_reward_profile(cfg, "revised")
    self.assertIs(cfg.rewards["foot_clearance"], original)
    self.assertIs(original.func, rewards.feet_clearance)
    self.assertEqual(original.weight, -1.0)


if __name__ == "__main__":
  unittest.main()
