"""Independent CPU geometry checks, never initialise Warp or a GPU."""
import numpy as np
import pytest
from scripts.hfield_surface_reference import closest_triangle, height_at_xy, sphere_surface_reference


def plane_case(size=1., center=(.1, .2, .3), radius=.08):
  fixture = {'hfield_size': [size, size, 1., .1]}
  case = {'sphere_pos': list(center), 'sphere_radius': radius,
          'hfield_pos': [0., 0., 0.], 'hfield_matrix': np.eye(3).tolist()}
  return fixture, case


def test_quadratic_closest_point_covers_interior_edge_and_vertex():
  a, b, c = np.array([0., 0., 0.]), np.array([1., 0., 0.]), np.array([0., 1., 0.])
  for p, expected in [([.2, .3, 1.], [.2, .3, 0.]), ([1., 1., 1.], [.5, .5, 0.]),
                      ([-1., -1., 1.], [0., 0., 0.])]:
    np.testing.assert_allclose(closest_triangle(np.array(p), a, b, c), expected)


@pytest.mark.parametrize('z', [.3, -.3, 0.])
def test_exact_flat_surface_signed_depth_and_upward_normal(z):
  f, c = plane_case(center=(.1, .2, z))
  r = sphere_surface_reference(f, np.zeros((31, 31)), c)
  assert r['sphere_signed_distance'] == pytest.approx(z - .08)
  np.testing.assert_allclose(r['normal_world'], [0., 0., 1.], atol=1e-13)


def test_sloped_surface_and_query_bound_not_fixed_window():
  f, c = plane_case(size=2., center=(0., 0., .5), radius=.1)
  x = np.linspace(-2., 2., 101)
  data = np.broadcast_to(.5 * x + 1., (101, 101))
  r = sphere_surface_reference(f, data, c)
  assert height_at_xy(data, f['hfield_size'], [0., 0.]) == pytest.approx(1.)
  assert r['sphere_signed_distance'] == pytest.approx(-.5 / np.sqrt(1.25) - .1)
  np.testing.assert_allclose(r['normal_world'], [-1 / np.sqrt(5), 0., 2 / np.sqrt(5)], atol=1e-12)
  # Nearest point is five cells away: an arbitrary 3x3/5x5 search is incorrect.
  assert abs(r['closest_point_local'][0]) > 4 * .04
  assert r['searched_cols'][1] - r['searched_cols'][0] > 20


def test_piecewise_linear_height_uses_captured_diagonal():
  data = np.array([[0., 1.], [2., 4.]])
  assert height_at_xy(data, [1., 1., 1., 1.], [-.5, .5]) == pytest.approx(2.)
  assert height_at_xy(data, [1., 1., 1., 1.], [.5, -.5]) == pytest.approx(1.5)
  with pytest.raises(ValueError, match='inside'):
    height_at_xy(data, [1., 1., 1., 1.], [2., 0.])


def test_rigid_transform_preserves_distance_and_rotates_normal():
  f, c = plane_case(center=(.1, .2, -.03))
  data = np.zeros((11, 11))
  baseline = sphere_surface_reference(f, data, c)
  angle = .7
  rot = np.array([[np.cos(angle), 0., np.sin(angle)], [0., 1., 0.],
                  [-np.sin(angle), 0., np.cos(angle)]])
  shift = np.array([-227., -32., 4.])
  c.update(sphere_pos=(shift + rot @ c['sphere_pos']).tolist(), hfield_pos=shift.tolist(), hfield_matrix=rot.tolist())
  moved = sphere_surface_reference(f, data, c)
  assert moved['sphere_signed_distance'] == pytest.approx(baseline['sphere_signed_distance'], abs=1e-14)
  np.testing.assert_allclose(moved['normal_world'], rot @ [0., 0., 1.], atol=1e-12)


def test_complete_failure_capture_has_expected_independent_distances():
  import json
  from pathlib import Path
  from scripts.check_mujoco_warp_hfield import build_model
  fixture_path = Path(__file__).resolve().parents[1] / 'scripts/fixtures/mujoco_warp_hfield_sphere_full.json'
  f = json.loads(fixture_path.read_text())
  model = build_model(f)
  data = model.hfield_data.reshape(f['nrow'], f['ncol'])
  expected = [.066125618877, .009639019054, -.008561589077, -.012662750746,
              -.013822726715, -.024419017129, -.045246996159]
  for case, distance in zip(f['cases'], expected):
    actual = sphere_surface_reference(f, data, case)
    assert actual['sphere_signed_distance'] == pytest.approx(distance, abs=1e-11)


def test_contact_judge_rejects_large_finite_depth_and_false_side_contacts():
  from scripts.check_mujoco_warp_hfield_capture import judge_contacts
  f, c = plane_case(center=(.1, .2, .05))
  f['margin'] = 0.
  data = np.zeros((11, 11))
  good = {'dist': -.03, 'pos': [.1, .2, -.015], 'normal': [0., 0., 1.]}
  assert judge_contacts(f, data, c, [good])['passed']
  assert not judge_contacts(f, data, c, [{**good, 'dist': -.376}])['passed']
  side = {'dist': -.02, 'pos': [.1, .2, .05], 'normal': [1., 0., 0.]}
  assert not judge_contacts(f, data, c, [good, side])['passed']
  bad = {**good, 'dist': float('nan')}
  assert not judge_contacts(f, data, c, [bad])['passed']
  assert np.isnan(bad['dist'])


def test_contact_judge_rejects_missing_contact_and_keeps_separation():
  from scripts.check_mujoco_warp_hfield_capture import judge_contacts
  f, c = plane_case(center=(.1, .2, .05)); f['margin'] = 0.
  assert not judge_contacts(f, np.zeros((11, 11)), c, [])['passed']
  c['sphere_pos'][2] = .3
  assert judge_contacts(f, np.zeros((11, 11)), c, [])['passed']
