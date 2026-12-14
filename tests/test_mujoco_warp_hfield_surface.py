"""Pin and audit the upstream algorithm independently of CUDA execution."""
import hashlib
import json

import pytest

from scripts import prepare_mujoco_warp_hfield_surface as surface
from scripts.check_mujoco_warp_hfield_surface import case_specs


def test_vendored_helper_is_the_exact_pinned_upstream_file():
  meta = json.loads((surface.PATCH / 'source_manifest.json').read_text())
  assert meta['upstream_commit'] == '6c18a515ed029cc7dd3a5419d42c4ce98ec22ed0'
  assert hashlib.sha256((surface.PATCH/'collision_hfield.py').read_bytes()).hexdigest() == meta['collision_hfield_sha256']
  assert hashlib.sha256((surface.PATCH/'kernel_body.py.txt').read_bytes()).hexdigest() == meta['kernel_body_sha256']


def test_patch_preserves_all_non_heightfield_collision_code(monkeypatch):
  original = ('prefix\n'+surface.IMPORT+'between\n'+surface.START+'old heightfield body\n'+surface.END+'suffix\n').encode()
  monkeypatch.setattr(surface,'BASE_CONVEX_SHA256',hashlib.sha256(original).hexdigest())
  result = surface.patch_source(original,'new surface body\n').decode()
  assert result.startswith('prefix\n'+surface.IMPORT)
  assert 'between\nnew surface body\n' in result and result.endswith(surface.END+'suffix\n')
  assert 'old heightfield body' not in result


def test_unknown_or_already_patched_sources_are_rejected():
  with pytest.raises(ValueError, match='Unrecognized'):
    surface.patch_source(b'unknown dependency','body')


def test_analytical_suite_covers_all_shapes_margins_and_field_size():
  specs=case_specs(); names={s['name'] for s in specs}
  assert len(specs)==38 and len(names)==38
  for shape in ['sphere','box','mesh','capsule','ellipsoid','cylinder']:
    assert {shape+'_'+suffix for suffix in ['deep','shallow','translated','margin','rotated','sloped_data_rotated']} <= names
  assert {'sphere_size128_deep','sphere_size128_shallow'} <= names
