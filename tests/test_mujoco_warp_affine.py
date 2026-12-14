"""The package operation is isolated and accepts only the validated source."""
import hashlib
from pathlib import Path

import pytest

from scripts import prepare_mujoco_warp_affine as affine


def test_patch_changes_only_the_triangle_coordinate_function(monkeypatch):
  source = ('prefix\n' + affine.START + 'old body' + affine.END + 'suffix').encode()
  monkeypatch.setattr(affine, 'GJK_SHA256', hashlib.sha256(source).hexdigest())
  result = affine.patch_source(source).decode()
  assert result == 'prefix\n' + affine.STABLE_FUNCTION.rstrip() + affine.END + 'suffix'
  assert 'e2 = v2 - v1' in result and 'q = p - v1' in result
  assert 'wp.vec3(1.0 - l2 - l3, l2, l3)' in result
  assert 'clip' not in result and 'epsilon' not in result and 'nan_to_num' not in result


def test_unrecognized_or_already_modified_source_is_rejected():
  with pytest.raises(ValueError, match='Unrecognized'):
    affine.patch_source(b'not the captured dependency')


def test_prepare_never_changes_original_or_selects_a_training_runtime(tmp_path, monkeypatch):
  package = tmp_path / 'base/mujoco_warp'; src = package / '_src'
  src.mkdir(parents=True)
  (package / '__init__.py').write_text('# base\n')
  convex = b'validated convex implementation'
  gjk = (affine.START + 'old body' + affine.END + 'remaining source').encode()
  (src / 'collision_convex.py').write_bytes(convex)
  (src / 'collision_gjk.py').write_bytes(gjk)
  monkeypatch.setattr(affine, 'CONVEX_SHA256', hashlib.sha256(convex).hexdigest())
  monkeypatch.setattr(affine, 'GJK_SHA256', hashlib.sha256(gjk).hexdigest())
  manifest = affine.prepare(package.parent, tmp_path / 'isolated')
  assert (src / 'collision_gjk.py').read_bytes() == gjk
  assert manifest['training_selection_changed'] is False
  assert manifest['upstream_backport'] is False
  assert (tmp_path / 'isolated/runtime_config.json').exists()
  with pytest.raises(FileExistsError):
    affine.prepare(package.parent, tmp_path / 'isolated')
