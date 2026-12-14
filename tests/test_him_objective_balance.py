"""Controlled HIM tracking reward ablations."""
from copy import deepcopy
import math
from types import SimpleNamespace

import pytest
import torch
from src.tasks.velocity.config.go2.env_cfgs import HIMloco_Go2_env_cfg
from src.tasks.velocity.mdp.reward_profiles import apply_him_reward_profile


def test_balanced_profile_changes_only_yaw_tracking_parameters():
    original=HIMloco_Go2_env_cfg(reward_profile='planar_v3')
    candidate=deepcopy(original)
    apply_him_reward_profile(candidate,'planar_v3_balanced_yaw')
    assert set(original.rewards)==set(candidate.rewards)
    for name,term in original.rewards.items():
        other=candidate.rewards[name]
        assert term.func is other.func
        if name!='track_angular_velocity':
            assert term.weight==other.weight
            assert term.params==other.params
    yaw=candidate.rewards['track_angular_velocity']
    assert yaw.weight==.5 and yaw.params['std']==.5
    assert candidate.observations==original.observations
    assert candidate.terminations==original.terminations
    assert candidate.scene.sensors==original.scene.sensors
    assert candidate.commands==original.commands
    assert candidate.actions==original.actions


def test_relative_tracking_curvature_matches_paper_not_12_5x_yaw_bias():
    cfg=HIMloco_Go2_env_cfg(reward_profile='planar_v3_balanced_yaw')
    linear=cfg.rewards['track_linear_velocity'];yaw=cfg.rewards['track_angular_velocity']
    ratio=(yaw.weight/yaw.params['std']**2)/(linear.weight/linear.params['std']**2)
    assert math.isclose(ratio,.5)
    old=HIMloco_Go2_env_cfg(reward_profile='planar_v3')
    old_yaw=old.rewards['track_angular_velocity']
    old_ratio=(old_yaw.weight/old_yaw.params['std']**2)/(linear.weight/linear.params['std']**2)
    assert math.isclose(old_ratio/ratio,12.5)


def test_profile_roundtrip_is_explicit_and_does_not_change_default():
    cfg=HIMloco_Go2_env_cfg(reward_profile='planar_v3_balanced_yaw')
    apply_him_reward_profile(cfg,'planar_v3')
    assert cfg.rewards['track_angular_velocity'].weight==1.
    assert cfg.rewards['track_angular_velocity'].params['std']==.2
    apply_him_reward_profile(cfg,'planar_v3_balanced_yaw')
    assert cfg.rewards['track_angular_velocity'].weight==.5
    assert cfg.rewards['track_angular_velocity'].params['std']==.5


def test_reciprocal_xy_candidate_distinguishes_high_errors_without_changing_other_terms():
    original = HIMloco_Go2_env_cfg(reward_profile='planar_v3_balanced_yaw')
    candidate = deepcopy(original)
    apply_him_reward_profile(candidate, 'planar_v3_balanced_yaw_reciprocal_xy')
    assert set(candidate.rewards) == set(original.rewards)
    key = 'track_linear_velocity'
    for name, term in original.rewards.items():
        other = candidate.rewards[name]
        assert other.weight == term.weight and other.params == term.params
        if name != key:
            assert other.func is term.func
    for field in ('actions', 'commands', 'observations', 'terminations', 'scene'):
        assert getattr(candidate, field) == getattr(original, field)

    command = torch.tensor([[2., 0., 1.]] * 5, dtype=torch.float64)
    # Matching XY, e=.005, two orthogonal e=1.5 samples, then e=2.0.
    velocity = torch.tensor([[2., 0., 3.], [1.995, 0., 0.], [.5, 0., 0.],
                             [2., -1.5, -2.], [0., 0., 0.]], dtype=torch.float64)
    env = SimpleNamespace(scene={'robot': SimpleNamespace(data=SimpleNamespace(root_link_lin_vel_b=velocity))},
                          command_manager=SimpleNamespace(get_command=lambda _: command))
    old, new = (cfg.rewards[key].func(env, **cfg.rewards[key].params) for cfg in (original, candidate))
    assert new.tolist() == pytest.approx([1., .999900009999, .1, .1, 1./17.])
    assert abs((1.-new[1])/(1.-old[1])-1.) < .0001
    assert new[2]-new[4] > 300*(old[2]-old[4])
    assert not torch.cuda.is_initialized()

    apply_him_reward_profile(candidate, 'planar_v3_balanced_yaw')
    assert candidate.rewards[key].func is original.rewards[key].func
