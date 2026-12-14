import numpy as np
import pytest

from scripts.audit_him_slope_reset_controls import (
    clear_matched_root_z,
    contact_bracket,
    foot_sphere_contact_lower_bound,
    integer_shift_cells,
)


def test_shared_shift_clears_whole_spread_on_both_sides():
    y = np.array([-0.071, -0.026])
    extent = (-0.2, 0.21)
    n = integer_shift_cells(y, extent, 0.1)
    assert n == 3
    assert np.min(y + n*0.1 + extent[0]) > 0
    assert np.max(y - n*0.1 + extent[1]) < 0
    assert np.min(y + (n-1)*0.1 + extent[0]) < 0


def test_touching_seam_requires_another_lattice_cell():
    assert integer_shift_cells([0.0], (-0.25, 0.25), 0.125) == 3


def test_bracket_contains_native_contact_threshold_and_is_bounded():
    threshold = 0.25387
    low, high = contact_bracket(lambda z: z <= threshold, -0.5, 1.5, 1e-7)
    assert low <= threshold < high
    assert high - low <= 1e-7


def test_bracket_rejects_no_contact_in_original_bounds():
    with pytest.raises(ValueError, match="does not bracket"):
        contact_bracket(lambda z: False, 0.0, 1.0, 1e-7)


def test_float32_control_clearance_bound_includes_both_native_intervals():
    z = np.float32(5.6)
    a = (5.35, 5.35000006)
    b = (-2.50, -2.49999992)
    next_z, bound = clear_matched_root_z(z, a, b)
    assert next_z.dtype == np.float32
    for threshold in a:
        for next_threshold in b:
            assert abs((float(next_z)-next_threshold)-(float(z)-threshold)) <= bound + 1e-14
    assert bound < 1e-6


def test_sphere_bottom_witness_avoids_a_deep_contact_bracket():
    h = [0.01, 0.00, 0.10, 0.07]
    local_z = [-0.23] * 4
    radius = [0.02] * 4
    low = foot_sphere_contact_lower_bound(h, local_z, radius)
    assert low == pytest.approx(0.35)
    old_global_min_bound = min(h) + radius[0] - local_z[0]
    assert low - old_global_min_bound == pytest.approx(0.10)
    # The bottom point guarantee still brackets a steeper in-cell tangent,
    # which the native collision predicate (not the height projection) selects.
    actual_contact = low + radius[0]*(np.sqrt(1 + 0.42**2)-1)
    a, b = contact_bracket(lambda z: z <= actual_contact, low, 0.44, 1e-7)
    assert a <= actual_contact < b
