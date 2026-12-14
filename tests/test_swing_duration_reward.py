"""Penalize the declared long-unloading defect, leave ordinary gait unpenalized."""
from src.mujoco_warp_runtime import configure_runtime

configure_runtime()

from types import SimpleNamespace
import pytest
import torch
from src.tasks.velocity.mdp import rewards
from src.tasks.velocity.config.go2.env_cfgs import HIMloco_Go2_env_cfg
from src.tasks.velocity.mdp.reward_profiles import apply_him_reward_profile
from src.experiment_control.posture_quality import FlatPostureCriteria


def test_normal_swing_and_stationary_support_have_identical_zero_cost():
    air=torch.tensor([[0.,0.,0.,0.],[.25,0.,0.,.25],[0.,.4,.4,0.],[1.,0.,0.,0.]])
    env=SimpleNamespace(scene={'feet':SimpleNamespace(data=SimpleNamespace(current_air_time=air))})
    torch.testing.assert_close(rewards.excess_feet_air_time(env,'feet',1.),torch.zeros(4))


@pytest.mark.parametrize('leg',range(4))
def test_any_unreturned_leg_is_penalized_and_contact_clears_the_cost(leg):
    air=torch.zeros(1,4);air[0,leg]=3.
    env=SimpleNamespace(scene={'feet':SimpleNamespace(data=SimpleNamespace(current_air_time=air))})
    torch.testing.assert_close(rewards.excess_feet_air_time(env,'feet',1.),torch.tensor([4.]))
    air.zero_()
    torch.testing.assert_close(rewards.excess_feet_air_time(env,'feet',1.),torch.zeros(1))


def test_candidate_changes_one_constraint_objective_and_no_sensors_or_inputs():
    cfg=HIMloco_Go2_env_cfg(reward_profile='planar_v3_balanced_yaw')
    before={k:(term.func,term.weight,dict(term.params)) for k,term in cfg.rewards.items()}
    observations,commands,terminations,sensors=cfg.observations,cfg.commands,cfg.terminations,cfg.scene.sensors
    apply_him_reward_profile(cfg,'planar_v3_balanced_yaw_swing_limit')
    assert set(cfg.rewards)==set(before)|{'excess_swing_time'}
    for name,(func,weight,params) in before.items():
        assert cfg.rewards[name].func is func and cfg.rewards[name].weight==weight and cfg.rewards[name].params==params
    term=cfg.rewards['excess_swing_time']
    assert term.weight<0 and term.params['max_air_time']==FlatPostureCriteria().max_swing_s
    sensor=next(s for s in sensors if s.name==term.params['sensor_name'])
    assert sensor.track_air_time
    assert cfg.observations is observations and cfg.commands is commands and cfg.terminations is terminations and cfg.scene.sensors==sensors
    apply_him_reward_profile(cfg,'planar_v3_balanced_yaw')
    assert 'excess_swing_time' not in cfg.rewards


def test_invalid_duration_and_untracked_sensor_are_rejected():
    env=SimpleNamespace(scene={'feet':SimpleNamespace(data=SimpleNamespace(current_air_time=None))})
    with pytest.raises(ValueError):rewards.excess_feet_air_time(env,'feet',0.)
    with pytest.raises(ValueError,match='track_air_time'):rewards.excess_feet_air_time(env,'feet',1.)


def test_max_violation_caps_extreme_air_time_without_altering_normal_range():
    import math
    air=torch.tensor([[0.0, 0.55, 1.10, 2.20], [20.0, 0.0, 0.0, 0.0]])
    env=SimpleNamespace(scene={'feet':SimpleNamespace(data=SimpleNamespace(current_air_time=air))})
    uncapped=rewards.excess_feet_air_time(env,'feet',0.55)
    capped=rewards.excess_feet_air_time(env,'feet',0.55,max_violation=3.0)
    torch.testing.assert_close(capped[0],uncapped[0])
    torch.testing.assert_close(capped[1],torch.tensor(9.0))
    for bad in (0.0, -1.0, math.nan, math.inf):
        with pytest.raises(ValueError,match='Maximum violation'):
            rewards.excess_feet_air_time(env,'feet',0.55,max_violation=bad)
