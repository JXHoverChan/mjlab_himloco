from copy import deepcopy
import pytest
from src.experiment_control.blind_training import configuration, validate_blind_actor_config


def test_v2_training_keeps_blind_observations_and_real_update_scale():
    c,a=configuration(24576,'/tmp/test-v2-config')
    assert len(validate_blind_actor_config(c))==7
    assert c.lp_acrl.patch_size==128.
    assert c.lp_acrl.terrain_representation=='bank'
    assert c.lp_acrl.initial_state_profile=='terrain_poses_v1'
    assert c.lp_acrl.use_epte_sp
    assert c.scene.num_envs==24576
    assert c.terminate_body_ground_contact and 'body_ground_contact' in c.terminations
    assert a.num_steps_per_env==24
    assert a.algorithm.num_mini_batches==8
    assert a.algorithm.num_learning_epochs==5
    assert a.algorithm.encoder_learning_rate is None
    assert a.clip_actions == 100.
    assert c.sim.nan_guard.enabled and c.sim.nan_guard.buffer_size==200
    assert c.rewards['track_angular_velocity'].weight==.5
    assert c.rewards['track_angular_velocity'].params['std']==.5


def test_privileged_builtin_sensor_cannot_enter_actor():
    c,_=configuration(12288,'/tmp/test-v2-config')
    c.observations['actor'].terms['base_ang_vel'].params={'sensor_name':'robot/imu_lin_vel'}
    with pytest.raises(RuntimeError):validate_blind_actor_config(c)


def test_campaign_cli_and_capacity_build_the_same_failure_contract(tmp_path):
    import mjlab
    import tyro
    from scripts.train import TrainConfig
    from src.experiment_control.blind_campaign import training_command
    from src.tasks.velocity.mdp.lp_acrl_terms import _contract_value

    cfg,_=configuration(16384,tmp_path)
    cmd=training_command('python',tmp_path,tmp_path,501,'2.6',num_envs=16384)
    parsed=tyro.cli(TrainConfig,args=cmd[5:],default=TrainConfig.from_task(cmd[4]),config=mjlab.TYRO_FLAGS)
    assert parsed.env.terminate_body_ground_contact
    assert _contract_value(parsed.env.terminations) == _contract_value(cfg.terminations)
    assert parsed.env.lp_acrl == cfg.lp_acrl
    assert parsed.env.scene.num_envs == cfg.scene.num_envs
    assert not parsed.agent.resume and parsed.enable_nan_guard


def test_campaign_reward_candidate_reaches_the_training_cli_and_capacity(tmp_path, monkeypatch):
    import mjlab
    import tyro
    from scripts.train import TrainConfig
    from src.experiment_control import blind_campaign, blind_training
    from src.tasks.velocity.mdp.lp_acrl_terms import _contract_value
    from src.tasks.velocity.mdp.reward_profiles import apply_him_reward_profile

    profile = 'paper_aligned'
    monkeypatch.setattr(blind_training, 'REWARD_PROFILE', profile)
    monkeypatch.setattr(blind_campaign, 'REWARD_PROFILE', profile)
    cfg, _ = configuration(16384, tmp_path)
    command = blind_campaign.training_command('python', tmp_path, tmp_path, 501, '2.8', num_envs=16384)
    parsed = tyro.cli(TrainConfig, args=command[5:], default=TrainConfig.from_task(command[4]), config=mjlab.TYRO_FLAGS)
    assert parsed.reward_profile == profile and profile in blind_training.BLIND_REWARD_PROFILES
    apply_him_reward_profile(parsed.env, parsed.reward_profile)
    assert _contract_value(parsed.env.rewards) == _contract_value(cfg.rewards)
    assert _contract_value(parsed.env.scene.sensors) == _contract_value(cfg.scene.sensors)
    assert 'him_base_height_scan' in {s.name for s in cfg.scene.sensors}
    assert all(term.weight==0 for name,term in cfg.rewards.items() if name in ('is_terminated','pose','foot_slip','soft_landing','terrain_progress'))
    assert 'excess_swing_time' not in cfg.rewards
    assert parsed.env.lp_acrl == cfg.lp_acrl
    assert not parsed.agent.resume and parsed.enable_nan_guard


def test_swing_candidate_is_preserved_while_paper_objective_is_selected():
    from src.experiment_control import blind_training
    from src.tasks.velocity.mdp.reward_profiles import RewardProfile
    from typing import get_args
    profile='planar_v3_balanced_yaw_swing_limit'
    assert profile in blind_training.BLIND_REWARD_PROFILES
    assert profile in get_args(RewardProfile)
    assert blind_training.REWARD_PROFILE=='paper_aligned'
