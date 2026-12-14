"""The engineering objective is explicit, reversible, and inactive during motion."""
from types import SimpleNamespace
import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg
from src.tasks.velocity.config.go2.env_cfgs import HIMloco_Go2_env_cfg
from src.tasks.velocity.mdp import rewards
from src.tasks.velocity.mdp.reward_profiles import apply_him_reward_profile


def test_profile_preserves_the_paper_terms_and_adds_only_two_declared_costs():
    cfg = HIMloco_Go2_env_cfg(reward_profile='paper_aligned')
    paper = {k: (v.func, dict(v.params), v.weight) for k,v in cfg.rewards.items()}
    sensors = cfg.scene.sensors
    apply_him_reward_profile(cfg, 'paper_stable_rest')
    for k, (func, params, weight) in paper.items():
        if k not in ('stand_still', 'is_terminated'):
            assert cfg.rewards[k].func is func
            assert cfg.rewards[k].params == params
            assert cfg.rewards[k].weight == weight
    assert [s.name for s in cfg.scene.sensors] == [s.name for s in sensors]
    assert cfg.rewards['stand_still'].func is rewards.stand_still_on_zero_command
    assert cfg.rewards['stand_still'].weight == -1.0
    assert 'command_threshold' not in cfg.rewards['stand_still'].params
    assert cfg.rewards['is_terminated'].weight == -100.0
    apply_him_reward_profile(cfg, 'paper_aligned')
    assert cfg.rewards['stand_still'].weight == cfg.rewards['is_terminated'].weight == 0.0


def test_rest_cost_is_not_a_gait_constraint_or_a_slow_yaw_dead_zone():
    commands = torch.tensor([[0.,0.,0.], [0.,0.,.05], [.2,.1,0.], [1.2,.5,1.]])
    data = SimpleNamespace(joint_pos=torch.ones(4,12)*.2, default_joint_pos=torch.zeros(4,12))
    env = SimpleNamespace(scene={'robot':SimpleNamespace(data=data)},
                          command_manager=SimpleNamespace(get_command=lambda _:commands))
    cost = rewards.stand_still_on_zero_command(env, 'twist', SceneEntityCfg('robot', joint_ids=slice(None)))
    torch.testing.assert_close(cost, torch.tensor([.48,0.,0.,0.]))
