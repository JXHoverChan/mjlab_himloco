import numpy as np
import pytest

from scripts.audit_lp_sampling_persistence import allocation_summary, episode_profile, probabilities


def test_swapping_progress_can_create_transient_concentration_not_persistent_focus():
    x = [[1., -1.], [-1., 1.]]
    p = probabilities(x, .5)
    q = probabilities(x, .1)
    a, b = map(allocation_summary, (p, q))
    assert a['median_adjacent_total_variation'] == pytest.approx(np.tanh(2.))
    assert a['average_snapshot_tv_from_uniform'] == pytest.approx(0.)
    assert b['median_effective_tasks'] < a['median_effective_tasks']
    assert b['median_adjacent_total_variation'] > a['median_adjacent_total_variation']


def test_ending_counts_are_not_end_snapshot_probabilities():
    counts = [[50, 40, 10], [51, 49, 20], [56, 54, 40]]
    p = [[.2, .3, .5], [.3, .2, .5], [.45, .05, .5]]
    r = episode_profile(counts, p, [True, True, False], [True, False, False])
    assert r['nominal_share_at_end'] == pytest.approx(.9)
    assert r['submitted_episodes_by_interval'] == [1, 5]
    assert r['submitted_scope_by_interval'] == [10, 10]
    assert r['submitted_share'] == .3


def test_reject_inconsistent_cumulative_counts_or_probability_series():
    with pytest.raises(ValueError, match='regressed'):
        episode_profile([[10, 2], [9, 4]], [[.5,.5], [.5,.5]], [True, True], [True, False])
    with pytest.raises(ValueError, match='probability distributions'):
        allocation_summary(np.array([[.2,.2],[.5,.5]]))
