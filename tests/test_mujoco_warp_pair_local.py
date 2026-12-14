"""Test the backport preparation without importing CUDA or modifying dependencies."""
import hashlib

import pytest

from scripts import prepare_mujoco_warp_pair_local as backport


def test_backport_changes_frame_and_restores_world_contact():
  original = "prefix\n" + backport.GJK_CALL + "\nuntouched\n" + backport.CONTACT_POSITION + "\nsuffix\n"
  patched = backport.patch_source(original)
  assert "    origin = geom1.pos\n    geom1.pos = wp.vec3(0.0)\n" in patched
  assert "    geom2.pos = geom2.pos - origin\n" in patched
  assert "        0.5 * (witness1[i] + witness2[i]) + origin," in patched
  assert patched.startswith("prefix\n") and patched.endswith("suffix\n")
  assert "\nuntouched\n" in patched
  assert "clip" not in patched and "nan_to_num" not in patched


@pytest.mark.parametrize("count", [0, 2])
def test_backport_rejects_missing_or_ambiguous_callsite(count):
  original = (backport.GJK_CALL + "\n") * count + backport.CONTACT_POSITION
  with pytest.raises(ValueError, match="refusing"):
    backport.patch_source(original)


def test_backport_rejects_already_patched_source():
  original = backport.GJK_CALL + "\n" + backport.CONTACT_POSITION
  with pytest.raises(ValueError, match="refusing"):
    backport.patch_source(backport.patch_source(original))


def test_backport_rejects_unrecognized_source_bytes():
  with pytest.raises(ValueError, match="Unrecognized"):
    backport.validate_source(b"not the validated dependency")


def test_prepare_copies_package_without_modifying_original(tmp_path, monkeypatch):
  package = tmp_path / "installed" / "mujoco_warp"
  (package / "_src").mkdir(parents=True)
  original = (backport.GJK_CALL + "\n" + backport.CONTACT_POSITION + "\n").encode()
  source_file = package / "_src/collision_convex.py"
  source_file.write_bytes(original)
  (package / "__init__.py").write_text("# preserved\n")

  class Distribution:
    version = "3.11.0"

    def locate_file(self, name):
      assert name == "mujoco_warp"
      return package

  monkeypatch.setattr(backport.importlib.metadata, "distribution", lambda _: Distribution())
  monkeypatch.setattr(backport, "SOURCE_SHA256", hashlib.sha256(original).hexdigest())
  output = tmp_path / "deps with spaces"
  cache = tmp_path / "cache"
  config = tmp_path / "checkout/mujoco_warp.runtime.local.json"
  backport.prepare(output, cache, config)
  assert source_file.read_bytes() == original
  assert (output / "mujoco_warp/_src/collision_convex.py").read_text() == backport.patch_source(original.decode())
  assert (output / "mujoco_warp/__init__.py").read_text() == "# preserved\n"
  assert (output / "backport_manifest.json").is_file()
  assert "export PYTHONPATH=" in (output / "activate.sh").read_text()
  assert "export WARP_CACHE_PATH=" in (output / "activate.sh").read_text()
  import json
  runtime = json.loads(config.read_text())
  assert runtime == json.loads((output / "runtime_config.json").read_text())
  assert runtime["package_root"] == str(output)
  assert runtime["collision_convex_sha256"] == hashlib.sha256(
    (output / "mujoco_warp/_src/collision_convex.py").read_bytes()).hexdigest()
  with pytest.raises(FileExistsError, match="Runtime config already exists"):
    backport.prepare(tmp_path / "another dependency", cache, config)
  assert not (tmp_path / "another dependency").exists()
  with pytest.raises(FileExistsError):
    backport.prepare(output)
