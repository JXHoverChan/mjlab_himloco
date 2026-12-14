"""CPU-only fixture and numerical-contract checks; real CUDA runs are separate."""
import json
from pathlib import Path

import pytest

from scripts.check_mujoco_warp_hfield import build_model, compare_contacts

FIXTURE = Path(__file__).resolve().parents[1] / 'scripts/fixtures/mujoco_warp_hfield_sphere.json'


def test_minimal_regression_removes_robot_and_all_unrelated_geometry():
  fixture = json.loads(FIXTURE.read_text())
  model = build_model(fixture)
  assert model.ngeom == 2 and model.nbody == 2
  assert model.nq == 7 and model.nv == 6 and model.nu == 0
  assert model.nhfield == 1
  assert int(model.hfield_nrow[0]) == fixture['nrow'] == 1280
  assert int(model.hfield_ncol[0]) == fixture['ncol'] == 1280


def test_cropped_cells_must_cover_every_tested_sphere_bound():
  fixture = json.loads(FIXTURE.read_text())
  fixture['cases'][0]['tested_row_range'][0] = 0
  with pytest.raises(ValueError, match='missing from the crop'):
    build_model(fixture)


def test_collision_check_rejects_large_finite_penetration_and_position_error():
  reference = [{'dist': -0.014, 'pos': [0.0, 0.0, 0.0]}]
  assert compare_contacts(reference, reference, tolerance_m=1e-3)['passed']
  wrong_depth = [{'dist': -0.376, 'pos': [0.0, 0.0, 0.0]}]
  assert not compare_contacts(reference, wrong_depth, tolerance_m=1e-3)['passed']
  wrong_position = [{'dist': -0.014, 'pos': [0.2, 0.0, 0.0]}]
  assert not compare_contacts(reference, wrong_position, tolerance_m=1e-3)['passed']


def test_missing_and_nonfinite_contacts_fail_without_repairing_the_values():
  reference = [{'dist': -0.014, 'pos': [0.0, 0.0, 0.0]}]
  observed = [{'dist': float('nan'), 'pos': [0.0, 0.0, 0.0]}]
  assert compare_contacts([], [], tolerance_m=1e-3)['passed']
  assert not compare_contacts(reference, [], tolerance_m=1e-3)['passed']
  assert not compare_contacts(reference, observed, tolerance_m=1e-3)['passed']
  assert str(observed[0]['dist']) == 'nan'


def test_complete_fixture_preserves_all_original_height_samples():
  import numpy as np
  full_path = FIXTURE.with_name('mujoco_warp_hfield_sphere_full.json')
  fixture = json.loads(full_path.read_text())
  model = build_model(fixture)
  data = np.load(FIXTURE.with_name('mujoco_warp_hfield_sphere_data.npz'))['heightfield']
  np.testing.assert_array_equal(model.hfield_data.reshape(data.shape), data)
  assert float(data[500, 500]) > 0  # Well outside the old 3x3 crop.


def test_complete_fixture_rejects_changed_content_hash():
  fixture = json.loads(FIXTURE.with_name('mujoco_warp_hfield_sphere_full.json').read_text())
  fixture['heightfield_data']['sha256'] = '0' * 64
  with pytest.raises(ValueError, match='SHA-256 mismatch'):
    build_model(fixture)
