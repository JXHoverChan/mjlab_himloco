import numpy as np
import pytest

from scripts.audit_him_footprint_geometry import seam_report, triangles


def test_height_gradient_use_native_diagonal_and_physical_spacing():
    # A non-planar cell: the two triangles have different gradients.
    z = [[0.0, 2.0], [1.0, 6.0]]
    h, g, _, ambiguous = triangles(z, [[0.75, 0.25], [0.25, 0.75], [0.5, 0.5]], [2.0, 4.0])
    np.testing.assert_allclose(h, [2.5, 2.0, 3.0])
    np.testing.assert_allclose(g[:2], [[1.0, 1.0], [2.5, 0.25]])
    assert ambiguous.tolist() == [False, False, True]


def test_out_of_patch_projection_is_not_silently_clamped():
    with pytest.raises(ValueError, match="outside"):
        triangles(np.zeros((2, 2)), [[-0.001, 0.25]], [1.0, 1.0])


@pytest.mark.parametrize("sign", [1, -1])
def test_ridge_and_trough_have_the_same_opening_but_different_gradient_sign(sign):
    feet = np.array([[1, -1], [1, 1], [-1, -1], [-1, 1]])  # FR, FL, RR, RL
    gradient = sign * np.array([[0, 1], [0, -1], [0, 1], [0, -1]])
    r = seam_report(feet, gradient, [0, 0], sign)
    assert r["seam_axes"] == [False, True]
    assert r["both_left_right_pairs_on_opposite_facets"]
    assert r["max_normal_opening_deg"] == pytest.approx(90)
    assert not seam_report(feet, gradient, [0, 0], -sign)["any_opposite_facets"]


def test_crossing_flat_geometry_does_not_count_as_an_opposed_slope():
    feet = [[1, -1], [1, 1], [-1, -1], [-1, 1]]
    r = seam_report(feet, np.zeros((4, 2)), [0, 0], 1)
    assert r["all_foot_probes_flat"]
    assert not r["any_opposite_facets"]


def test_ambiguous_point_is_not_assigned_a_single_normal():
    feet = [[1, -1], [1, 1], [-1, -1], [-1, 1]]
    g = [[0, 1], [0, -1], [0, 1], [0, -1]]
    r = seam_report(feet, g, [0, 0], 1, [False, True, False, False])
    assert r["ambiguous_foot_gradients"] == 1
    assert len(r["grade_deg"]) == 3
    assert r["any_opposite_facets"]
    assert not r["both_left_right_pairs_on_opposite_facets"]
