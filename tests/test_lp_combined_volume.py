"""Equal-volume combination tasks without changing other LP task contracts."""
from dataclasses import replace

import pytest
import torch

from src.tasks.velocity.mdp.lp_acrl import (
    LearningProgressSampler, LpAcrlConfig, command_box, command_tasks,
    maximum_planar_command_speed, sample_commands,
)


PROFILE = 'tracking_v1_2_combined'
OLD = LpAcrlConfig(command_profile='tracking_v1_1')


def test_combined_profile_changes_only_the_three_combination_shells():
    candidate = replace(OLD, command_profile=PROFILE)
    baseline, new = command_tasks(OLD), command_tasks(candidate)
    assert new[:11] == baseline[:11]
    assert [mode for mode, _, _ in new[11:]] == ['combined']*3
    assert [lo**3 for _, lo, _ in new[11:]] == pytest.approx([0., 1/3, 2/3])
    assert [hi**3 for _, _, hi in new[11:]] == pytest.approx([1/3, 2/3, 1.])
    assert command_box(candidate) == command_box(OLD)
    assert maximum_planar_command_speed(candidate) == maximum_planar_command_speed(OLD)
    a, b = (torch.Generator().manual_seed(918) for _ in range(2))
    ids = torch.arange(11).repeat_interleave(128)
    assert torch.equal(sample_commands(ids, a, OLD), sample_commands(ids, b, candidate))
    assert torch.equal(a.get_state(), b.get_state())


def test_candidate_has_volume_uniform_radius_and_matches_uniform_combined_reference_box():
    cfg = replace(OLD, command_profile=PROFILE)
    ids = torch.arange(11, 14).repeat_interleave(8192)
    commands = sample_commands(ids, torch.Generator().manual_seed(20261112), cfg)
    lo, hi = map(torch.tensor, command_box(cfg))
    assert ((commands >= lo) & (commands <= hi)).all()
    normalized = commands.abs()/torch.where(commands >= 0, hi, -lo)
    radius, controlling_axis = normalized.max(-1)
    cubes = radius.view(3, -1)**3
    for i, row in enumerate(cubes):
        assert row.min().item() >= i/3-1e-6
        assert row.max().item() <= (i+1)/3+1e-6
        assert row.mean().item() == pytest.approx((i+.5)/3, abs=.004)
    assert torch.allclose(controlling_axis.bincount(minlength=3)/len(ids),
                          torch.full((3,), 1/3), atol=.012, rtol=0.)
    vx, vy, yaw = commands.unbind(-1)
    assert (vx > 0).float().mean().item() == pytest.approx(2.5/4.5, abs=.014)
    in_eval = (vx.abs() <= 2) & (vy.abs() <= 1) & (yaw.abs() <= 2)
    high = (vx.abs() > 1) & (yaw.abs() > 1)
    assert (high[in_eval]).float().mean().item() == pytest.approx(.25, abs=.02)


def test_combined_profile_loads_only_its_own_checkpoint_and_preserves_all_task_support():
    cfg = replace(OLD, command_profile=PROFILE)
    baseline, candidate = LearningProgressSampler(OLD), LearningProgressSampler(cfg)
    assert candidate.tasks == baseline.tasks and len(candidate.tasks) == 854
    assert torch.equal(candidate.probabilities, baseline.probabilities)
    assert bool(candidate.active_mask.all())
    with pytest.raises(ValueError, match='contract mismatch'):
        candidate.load_state_dict(baseline.state_dict())
    with pytest.raises(ValueError, match='contract mismatch'):
        baseline.load_state_dict(candidate.state_dict())
    candidate.submit([11, 12, 13], [.1, .2, .3])
    candidate.sample(100)
    restored = LearningProgressSampler(cfg, seed=93)
    restored.load_state_dict(candidate.state_dict())
    assert all(torch.equal(a, b) for a, b in zip(candidate.sample(4096), restored.sample(4096), strict=True))


def test_combined_profile_registered_cli_and_geometry_contract():
    import mjlab
    import tyro
    from scripts.train import TrainConfig
    from src.tasks import register_tasks

    register_tasks()
    default = TrainConfig.from_task('Unitree-Go2-HIM-LP-ACRL')
    common = ['--env.lp-acrl.patch-size', '128', '--env.lp-acrl.initial-state-profile', 'terrain_poses_v1']
    old, candidate = (tyro.cli(TrainConfig, default=default, config=mjlab.TYRO_FLAGS,
                              args=common+['--env.lp-acrl.command-profile', value]).env
                      for value in (OLD.command_profile, PROFILE))
    assert candidate.lp_acrl.command_profile == PROFILE
    assert candidate.validate_task_geometry() == old.validate_task_geometry()
    assert candidate.commands['twist'].ranges == old.commands['twist'].ranges
