"""Frame changes preserve the algorithm and never modify installed dependencies."""
import hashlib

import pytest

from scripts import prepare_mujoco_warp_hfield_local as local


def source_fixture(monkeypatch):
  text = 'prefix\n' + local.POSE + 'middle\n' + local.PRISM + local.CENTER + local.CONTACT + 'suffix\n'
  source = text.encode()
  monkeypatch.setattr(local, 'CONVEX_SHA256', hashlib.sha256(source).hexdigest())
  return source


def test_heightfield_support_and_witnesses_use_one_common_origin(monkeypatch):
  source = source_fixture(monkeypatch)
  result = local.patch_source(source).decode()
  assert 'hfield_origin = geom2.pos\n    geom2.pos = wp.vec3(0.0)' in result
  assert 'prism_local[vertex] = prism[vertex] - hfield_origin' in result
  assert 'geom1.hfprism = prism_local' in result
  assert 'pos_local = 0.5 * (w1 + w2) + hfield_origin' in result
  assert result.startswith('prefix\n') and result.endswith('suffix\n')
  assert 'clip' not in result and 'nan_to_num' not in result
  assert 'tolerance' not in result and 'continue' not in result


def test_unrecognized_and_repeated_backports_are_rejected(monkeypatch):
  source = source_fixture(monkeypatch)
  patched = local.patch_source(source)
  with pytest.raises(ValueError, match='Unrecognized'):
    local.patch_source(patched)


def test_preparation_preserves_base_and_writes_exact_source_fingerprints(tmp_path, monkeypatch):
  source = source_fixture(monkeypatch)
  package = tmp_path / 'base/mujoco_warp'; src = package / '_src'; src.mkdir(parents=True)
  (package / '__init__.py').write_text('# original package\n')
  (src / 'collision_convex.py').write_bytes(source)
  gjk = b'unchanged gjk'; (src / 'collision_gjk.py').write_bytes(gjk)
  monkeypatch.setattr(local, 'GJK_SHA256', hashlib.sha256(gjk).hexdigest())
  output = tmp_path / 'isolated'
  result = local.prepare(package.parent, output)
  assert (src / 'collision_convex.py').read_bytes() == source
  assert (src / 'collision_gjk.py').read_bytes() == gjk
  assert result['training_selection_changed'] is False
  assert result['upstream_backport'] is False
  assert result['collision_convex_sha256'] == hashlib.sha256((output / 'mujoco_warp/_src/collision_convex.py').read_bytes()).hexdigest()
  with pytest.raises(FileExistsError):
    local.prepare(package.parent, output)
