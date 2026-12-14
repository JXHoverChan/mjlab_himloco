import pytest

from scripts.audit_him_tracking_headroom import describe_cell, in_focus, split_pair


LINEAR = {"velocity_type": "linear", "range_scale": 2}


def row(index, vx, vy, survival, error, yaw=0.):
    return {"repeat": 0, "test": index, "terrain": "slope", "level": 1,
            "initial_sha": f"init{index}", "command_sha": f"command{index}",
            "cmd_vx": vx, "cmd_vy": vy, "cmd_yaw": yaw,
            "survival": survival, "linear_error": error}


def test_bounds_keep_denominator_and_distinguish_full_surviving_error():
    trials = [row(0, .8, .3, 1, .16), row(1, 1., .2, 1, .2),
              row(2, -.5, -.3, 0, .4), row(3, .0, .5, 0, .2)]
    result = describe_cell(LINEAR, trials, .04)
    assert result["error"] == pytest.approx(.24)
    assert result["failure_only_lower_bound"] == pytest.approx(.09)
    assert result["coverage_gap_slice_lower_bound"] == pytest.approx(.1)
    assert result["failure_or_coverage_gap_slice_lower_bound"] == pytest.approx(.05)
    assert result["other_surviving_trials"] == 1
    assert result["minimum_other_survivor_mean_error_reduction_to_pass"] == pytest.approx(.04)


def test_high_high_limited_to_original_range_and_direction_uses_magnitude():
    point = row(0, -1.2, .1, 1, .16, yaw=-1.5)
    assert in_focus({"velocity_type": "combined", "range_scale": 2}, point)
    assert not in_focus({"velocity_type": "combined", "range_scale": 1}, point)
    assert not in_focus({"velocity_type": "combined", "range_scale": 2}, point | {"cmd_yaw": -1.})
    with pytest.raises(ValueError, match="yaw"):
        in_focus(LINEAR, point)


def test_pair_splits_common_survivors_and_failures_without_dropping_trials():
    old = [row(0, .8, .3, 1, .2), row(1, 1., 0., 0, .5)]
    new = [row(0, .8, .3, 1, .3), row(1, 1., 0., 1, .1)]
    parts = split_pair(LINEAR, old, new)
    assert [r["contribution_to_full_cell_mean_delta"] for r in parts] == pytest.approx([-.2, .05])
    assert [r["reference_survived"] for r in parts] == [False, True]
    assert sum(r["trials"] for r in parts) == len(old)
    with pytest.raises(ValueError, match="Different command"):
        split_pair(LINEAR, old, list(reversed(new)))
