from types import SimpleNamespace

import pytest
import torch

from src.tasks.velocity.config.go2.env_cfgs import HIMloco_Go2_LPACRL_env_cfg
from src.tasks.velocity.mdp.lp_acrl_terms import (
    LpPreparedStartVelocityCommandCfg,
    LpTaskVelocityCommandCfg,
)


def configured_command(bounds):
    cfg = HIMloco_Go2_LPACRL_env_cfg()
    cfg.command_preparation_seconds = bounds
    cfg.__post_init__()
    return cfg.commands['twist']


def test_default_preserves_the_original_command_type():
    assert type(configured_command((0., 0.))) is LpTaskVelocityCommandCfg
    assert type(configured_command((0.5, 1.5))) is LpPreparedStartVelocityCommandCfg
    with pytest.raises(ValueError, match='finite'):
        configured_command((0.5, float('nan')))


def episode_terms(count=256):
    targets = torch.tensor([1.4, -0.3, 0.9]).expand(count, -1).clone()
    targets[-1] = 0
    env = SimpleNamespace(
        scene={'robot': object()}, cfg=SimpleNamespace(seed=42),
        num_envs=count, device='cpu', step_dt=0.02, max_episode_length=1000,
        episode_length_buf=torch.full((count,), 999, dtype=torch.long),
        curriculum_manager=SimpleNamespace(get_term_cfg=lambda _: SimpleNamespace(
            func=SimpleNamespace(commands=targets))),
    )
    return env, targets


def test_preparation_is_per_episode_correct_at_tick_and_partial_reset():
    env, targets = episode_terms()
    term = configured_command((0.5, 1.5)).build(env)
    ids = torch.arange(env.num_envs)
    term.reset(ids)  # The manager clears old episode ages only after this call.
    assert torch.count_nonzero(term.command) == 0
    assert term._onset_steps.min() == 25 and term._onset_steps.max() == 75

    env.episode_length_buf[:] = term._onset_steps - 1
    term.compute(env.step_dt)
    assert torch.count_nonzero(term.command) == 0
    assert term.is_standing_env.all()
    env.episode_length_buf += 1
    term.compute(env.step_dt)
    torch.testing.assert_close(term.command, targets)
    assert term.is_standing_env.sum() == 1

    subset = ids[::2]
    targets[subset] = torch.tensor([0., 0., -0.8])
    term.reset(subset)
    env.episode_length_buf[subset] = 0
    term.compute(env.step_dt, subset)
    assert torch.count_nonzero(term.command[subset]) == 0
    torch.testing.assert_close(term.command[1::2], targets[1::2])
    env.episode_length_buf[subset] = term._onset_steps[subset]
    term.compute(env.step_dt)
    torch.testing.assert_close(term.command, targets)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('bounds', [(0.501, 0.502), (0.5, 20.0)])
def test_preparation_rejects_unreachable_or_empty_schedule(bounds):
    env, _ = episode_terms()
    with pytest.raises(ValueError, match='control tick'):
        configured_command(bounds).build(env)
