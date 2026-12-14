"""Production intent coverage and its declared reference measure, CPU only."""
from dataclasses import replace

import pytest
import torch

from src.tasks.velocity.mdp.lp_acrl import LpAcrlConfig, LearningProgressSampler, command_tasks


def config():
    weights = tuple(i / 231 for i in range(1, 22))
    return LpAcrlConfig(command_profile='tracking_v1_3_intent', terrain_profile='complete_v1',
                        command_reference=weights)


def test_intent_preserves_axial_tasks_and_adds_zero_yaw_planar_area():
    cfg = config()
    sampler = LearningProgressSampler(cfg, seed=142)
    assert len(command_tasks(cfg)) == 21
    assert len(sampler.tasks) == 1701
    ids, commands = sampler.sample(12000)
    cells = torch.tensor([sampler.tasks[i].command_index for i in ids])
    assert len(cells.unique()) == 21
    assert (commands[cells >= 14, 2] == 0).all()
    assert commands[cells >= 14, :2].abs().sum() > 0
    assert (commands[(cells >= 8) & (cells <= 10), :2] == 0).all()
    assert (commands[cells == 0] == 0).all()


def test_reference_mass_is_split_across_terrain_cells_and_restored_strictly():
    cfg = config()
    sampler = LearningProgressSampler(cfg, seed=142)
    indices = torch.tensor([task.command_index for task in sampler.tasks])
    mass = torch.zeros(21, dtype=torch.float64).scatter_add_(0, indices, sampler.probabilities)
    torch.testing.assert_close(mass, torch.tensor(cfg.command_reference, dtype=torch.float64), rtol=0, atol=1e-15)
    assert sampler.contract['version'] == 6
    legacy = LearningProgressSampler(replace(cfg, terrain_profile='legacy_seven'))
    assert legacy.contract['version'] == 5
    state = sampler.state_dict()
    restored = LearningProgressSampler(cfg, seed=1)
    restored.load_state_dict(state)
    for a, b in zip(sampler.sample(1024), restored.sample(1024)):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    other = replace(cfg, command_reference=tuple(reversed(cfg.command_reference)))
    with pytest.raises(ValueError, match='contract mismatch'):
        LearningProgressSampler(other).load_state_dict(state)
    empty = LearningProgressSampler(LpAcrlConfig())
    assert empty.contract['version'] == 4
    assert 'command_reference' not in empty.contract['cfg']
    assert 'task_prior_profile' not in empty.contract['cfg']


def test_benchmark_aligned_prior_preserves_command_marginals_and_roundtrips():
    weights = tuple(i / 231 for i in range(1, 22))
    cfg = LpAcrlConfig(
        command_profile='tracking_v1_3_intent',
        terrain_profile='complete_v1',
        command_reference=weights,
        task_prior_profile='benchmark_aligned_v1',
    )
    sampler = LearningProgressSampler(cfg, seed=77)
    assert sampler.contract['version'] == 7
    assert sampler.contract['cfg']['task_prior_profile'] == 'benchmark_aligned_v1'
    indices = torch.tensor([task.command_index for task in sampler.tasks])
    mass = torch.zeros(21, dtype=torch.float64).scatter_add_(0, indices, sampler.probabilities)
    torch.testing.assert_close(mass, torch.tensor(weights, dtype=torch.float64), rtol=0, atol=1e-15)
    # Slopes L1..L4 receive substantially higher prior weight than extreme L7..L9.
    l2_slope = [i for i, t in enumerate(sampler.tasks) if t.terrain == 'hf_pyramid_slope' and t.level == 2 and t.command_index == 0][0]
    l8_slope = [i for i, t in enumerate(sampler.tasks) if t.terrain == 'hf_pyramid_slope' and t.level == 8 and t.command_index == 0][0]
    assert sampler.probabilities[l2_slope] > sampler.probabilities[l8_slope] * 5.0
    state = sampler.state_dict()
    restored = LearningProgressSampler(cfg, seed=1)
    restored.load_state_dict(state)
    for a, b in zip(sampler.sample(512), restored.sample(512)):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    with pytest.raises(ValueError, match='contract mismatch'):
        LearningProgressSampler(replace(cfg, task_prior_profile='uniform_terrain')).load_state_dict(state)


def test_reference_mix_ratio_enforces_floor_and_benchmark_aligned_v7_ordering():
    from src.tasks.velocity.mdp.lp_acrl import terrain_level_prior_weight

    weights = tuple(i / 231 for i in range(1, 22))
    cfg = LpAcrlConfig(
        command_profile='tracking_v1_3_intent',
        terrain_profile='complete_v1',
        command_reference=weights,
        task_prior_profile='benchmark_aligned_v7',
        reference_mix_ratio=0.25,
    )
    sampler = LearningProgressSampler(cfg, seed=77)
    assert sampler.contract['version'] == 8
    assert sampler.contract['cfg']['reference_mix_ratio'] == 0.25
    assert sampler.contract['cfg']['task_prior_profile'] == 'benchmark_aligned_v7'

    # Negative progress collapse cannot starve any task below mix * base_prob.
    progress = torch.linspace(-5.0, 5.0, len(sampler.tasks), dtype=torch.float64)
    probs = sampler._probabilities_for(progress, ready=True)
    torch.testing.assert_close(probs.sum(), torch.tensor(1.0, dtype=torch.float64), rtol=0.0, atol=1e-12)
    assert bool((probs >= 0.25 * sampler._base_probabilities - 1e-15).all())
    assert float((probs / sampler._base_probabilities).min()) >= 0.25 - 1e-12
    no_mix = LearningProgressSampler(replace(cfg, reference_mix_ratio=0.0), seed=77)
    unfloored = no_mix._probabilities_for(progress, ready=True)
    assert float((unfloored / no_mix._base_probabilities).min()) < 1e-9
    assert float(probs.max() / probs.min()) < float(unfloored.max() / unfloored.min()) / 1e6

    # Roundtrip strict state restoration & contract check.
    state = sampler.state_dict()
    restored = LearningProgressSampler(cfg, seed=1)
    restored.load_state_dict(state)
    for a, b in zip(sampler.sample(256), restored.sample(256)):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    with pytest.raises(ValueError, match='contract mismatch'):
        LearningProgressSampler(replace(cfg, reference_mix_ratio=0.0)).load_state_dict(state)

    # Prior ordering checks for benchmark_aligned_v7.
    assert (
        terrain_level_prior_weight('pyramid_stairs_inv', 4, 'benchmark_aligned_v7')
        > terrain_level_prior_weight('pyramid_stairs', 4, 'benchmark_aligned_v7')
    )
    assert (
        terrain_level_prior_weight('pyramid_stairs_inv', 6, 'benchmark_aligned_v7')
        > terrain_level_prior_weight('pyramid_stairs_inv', 6, 'benchmark_aligned_v6')
    )
    with pytest.raises(ValueError, match='reference_mix_ratio'):
        LpAcrlConfig(reference_mix_ratio=-0.1)
    with pytest.raises(ValueError, match='adaptive'):
        LpAcrlConfig(sampling='uniform', reference_mix_ratio=0.25)
