"""Regression checks for HIM's privileged next-state teacher input."""

from copy import deepcopy
from dataclasses import asdict
import math
from types import SimpleNamespace
import unittest

import torch
from tensordict import TensorDict

from mjlab.envs import mdp as envs_mdp
from src.tasks.velocity.config.go2.env_cfgs import HIMloco_Go2_env_cfg
from src.tasks.velocity.config.go2.rl_cfg import unitree_go2_him_runner_cfg
from src.tasks.velocity.rl.himppo import HIM_PPO


class HIMTargetObservationTests(unittest.TestCase):
  def test_target_is_a_clean_physical_state_with_root_velocity(self):
    for play in (False, True):
      with self.subTest(play=play):
        cfg = HIMloco_Go2_env_cfg(play=play)
        source = cfg.observations["actor"]
        target = cfg.observations["target_encoder"]
        self.assertIn("command", source.terms)
        self.assertIn("phase", source.terms)
        self.assertNotIn("base_lin_vel", source.terms)
        # Preserve the current pure-HIM setting; LP-ACRL independently uses 5.
        self.assertEqual(source.history_length, 6)
        self.assertFalse(source.flatten_history_dim)
        self.assertEqual(list(target.terms), [
          "base_ang_vel", "projected_gravity", "joint_pos", "joint_vel",
          "actions", "base_lin_vel",
        ])
        self.assertEqual(target.history_length, 0)
        self.assertFalse(target.enable_corruption)
        self.assertTrue(all(term.noise is None for term in target.terms.values()))
        velocity = torch.tensor([[0.8, -0.1, 0.2], [-0.3, 0.4, 0.0]])
        env = SimpleNamespace(scene={
          "robot": SimpleNamespace(data=SimpleNamespace(root_link_lin_vel_b=velocity)),
        })
        for group in (target, cfg.observations["velocity"]):
          term = group.terms["base_lin_vel"]
          self.assertIs(term.func, envs_mdp.base_lin_vel)
          torch.testing.assert_close(term.func(env, **term.params), velocity)

  @staticmethod
  def observations(target_dim=45):
    velocity = torch.randn(4, 3)
    return TensorDict({
      "actor": torch.randn(4, 5, 47),
      "critic": torch.randn(4, 64),
      "target_encoder": torch.cat((torch.randn(4, target_dim - 3), velocity), dim=-1),
      "velocity": velocity,
    }, batch_size=[4])

  @staticmethod
  def algorithm(obs, **algorithm_overrides):
    cfg = asdict(unitree_go2_him_runner_cfg())
    cfg["num_steps_per_env"] = 2
    for name in ("actor", "critic"):
      cfg[name]["hidden_dims"] = (16,)
    cfg["algorithm"].update(num_learning_epochs=1, num_mini_batches=1, schedule="fixed")
    cfg["algorithm"].update(algorithm_overrides)
    for name in ("source_encoder", "target_encoder"):
      cfg["algorithm"][name]["hidden_dims"] = (16,)
    env = SimpleNamespace(num_envs=4, num_actions=12)
    return HIM_PPO.construct_algorithm(obs, env, cfg, "cpu")

  def test_successful_rollout_update_counter_is_saved_and_restored(self):
    obs = self.observations()
    alg = self.algorithm(obs)
    self.assertEqual(alg.completed_learning_iterations, 0)
    with torch.no_grad():
      for _ in range(2):
        alg.act(obs)
        obs = self.observations()
        alg.process_env_step(obs, torch.ones(4), torch.zeros(4, dtype=torch.bool), {})
      alg.compute_returns(obs)
    alg.update()
    self.assertEqual(alg.completed_learning_iterations, 1)
    package = deepcopy(alg.save())
    self.assertEqual(package["completed_learning_iterations"], 1)
    restored = self.algorithm(obs)
    restored.load(package, load_cfg=None, strict=True)
    self.assertEqual(restored.completed_learning_iterations, 1)
    # Legacy labels cannot distinguish a fresh run from repeated resumes.
    del package["completed_learning_iterations"]
    restored.load(package, load_cfg=None, strict=True)
    self.assertIsNone(restored.completed_learning_iterations)
    self.assertNotIn("completed_learning_iterations", restored.save())

  def test_default_encoder_uses_the_adaptive_ppo_learning_rate_and_restores_it(self):
    torch.manual_seed(91)
    obs = self.observations()
    alg = self.algorithm(obs, schedule="adaptive", encoder_learning_rate=None)
    with torch.no_grad():
      for _ in range(2):
        alg.act(obs)
        obs = self.observations()
        alg.process_env_step(obs, torch.ones(4), torch.zeros(4, dtype=torch.bool), {})
      alg.compute_returns(obs)
      # A deliberately large policy change makes the public update reduce LR.
      alg.actor.mlp[-1].bias.add_(10.)
    losses = alg.update()
    self.assertTrue(all(math.isfinite(value) for value in losses.values()))
    self.assertAlmostEqual(alg.learning_rate, 1.e-3 / 1.5)
    self.assertAlmostEqual(alg.encoder_optimizer.param_groups[0]["lr"], alg.learning_rate)
    saved = deepcopy(alg.save())
    # Older packages may contain an encoder rate left at the original 1e-3.
    saved["encoder_optimizer_state_dict"]["param_groups"][0]["lr"] = 1.e-3
    restored = self.algorithm(obs, encoder_learning_rate=None)
    restored.load(saved, load_cfg=None, strict=True)
    self.assertAlmostEqual(restored.encoder_optimizer.param_groups[0]["lr"], alg.learning_rate)

  def test_an_explicit_encoder_learning_rate_remains_independent(self):
    obs = self.observations()
    alg = self.algorithm(obs, encoder_learning_rate=4.e-4)
    saved = alg.save()
    saved["ppo_optimizer_state_dict"]["param_groups"][0]["lr"] = 2.e-5
    saved["encoder_optimizer_state_dict"]["param_groups"][0]["lr"] = 9.e-3
    alg.load(saved, load_cfg=None, strict=True)
    self.assertAlmostEqual(alg.encoder_optimizer.param_groups[0]["lr"], 4.e-4)

  def test_distinct_input_dimensions_preserve_next_state_alignment_and_update(self):
    torch.manual_seed(17)
    obs = self.observations()
    alg = self.algorithm(obs)
    self.assertEqual(alg.source_encoder.flat_input_dim, 5 * 47)
    self.assertEqual(alg.target_encoder.input_dim, 45)
    before = [parameter.detach().clone() for parameter in alg.target_encoder.parameters()]
    with torch.no_grad():
      for step in range(2):
        actions = alg.act(obs)
        self.assertEqual(actions.shape, (4, 12))
        next_obs = self.observations()
        alg.process_env_step(next_obs, torch.ones(4), torch.zeros(4, dtype=torch.bool), {})
        torch.testing.assert_close(alg.storage.observations["actor"][step], obs["actor"])
        torch.testing.assert_close(
          alg.storage.next_target_observations[step], next_obs["target_encoder"],
        )
        torch.testing.assert_close(alg.storage.velocity_targets[step], next_obs["velocity"])
        obs = next_obs
      alg.compute_returns(obs)
    losses = alg.update()
    self.assertTrue(all(math.isfinite(value) for value in losses.values()))
    self.assertGreater(losses["estimation"], 0)
    self.assertGreater(losses["swap"], 0)
    self.assertTrue(any(
      not torch.equal(old, new) for old, new in zip(before, alg.target_encoder.parameters())
    ))

  def test_old_actor_can_load_without_loading_the_old_target_branch(self):
    old_obs = self.observations(target_dim=47)
    old_alg = self.algorithm(old_obs)
    saved = deepcopy(old_alg.save())
    new_obs = self.observations()
    new_obs["actor"] = old_obs["actor"].clone()
    new_alg = self.algorithm(new_obs)
    new_alg.load(saved, load_cfg={"actor": True}, strict=True)
    old_alg.eval_mode()
    new_alg.eval_mode()
    with torch.no_grad():
      torch.testing.assert_close(old_alg.actor(old_obs), new_alg.actor(new_obs))
    with self.assertRaisesRegex(RuntimeError, "size mismatch"):
      new_alg.load(saved, load_cfg={"target_encoder": True}, strict=True)


if __name__ == "__main__":
  unittest.main()
