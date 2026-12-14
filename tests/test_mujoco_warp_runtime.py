"""Verify dependency selection in fresh processes without CUDA or simulation."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
PROBE = '''
import json
from src.mujoco_warp_runtime import configure_runtime, verify_runtime
configure_runtime()
print(json.dumps(verify_runtime()))
'''


def package(tmp_path, name, source="VALUE = 'selected'\n"):
  root = tmp_path / name
  module = root / "mujoco_warp"
  (module / "_src").mkdir(parents=True)
  (module / "__init__.py").write_text("__version__ = 'test-runtime'\n")
  (module / "_src/__init__.py").write_text("")
  collision = module / "_src/collision_convex.py"
  collision.write_text(source)
  return root, hashlib.sha256(collision.read_bytes()).hexdigest()


def configuration(tmp_path, root, digest, **extra):
  path = tmp_path / "runtime.json"
  path.write_text(json.dumps({"package_root": str(root),
                            "collision_convex_sha256": digest, **extra}))
  return path


def probe(config, code=PROBE):
  environment = {**os.environ, "HIMLOCO_RUNTIME_CONFIG": str(config)}
  return subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                        env=environment, text=True, capture_output=True)


def test_selects_pinned_package_and_records_actual_import(tmp_path):
  root, digest = package(tmp_path, "dependency with spaces")
  config = configuration(tmp_path, root, digest, warp_cache_path=str(tmp_path / "cache"))
  result = probe(config)
  assert result.returncode == 0, result.stderr
  evidence = json.loads(result.stdout)
  assert evidence["collision_convex_sha256"] == digest
  assert evidence["mujoco_warp_file"] == str(root / "mujoco_warp/__init__.py")
  assert evidence["collision_convex_file"] == str(root / "mujoco_warp/_src/collision_convex.py")
  assert evidence["config_file"] == str(config)
  assert evidence["warp_cache_path"] == str(tmp_path / "cache")
  assert evidence["pid"] > 0 and evidence["python_executable"] == sys.executable


def test_fresh_child_inherits_selection_and_checks_it_again(tmp_path):
  root, digest = package(tmp_path, "dependency")
  config = configuration(tmp_path, root, digest)
  parent = '''
import json, subprocess, sys
from src.mujoco_warp_runtime import configure_runtime, verify_runtime
configure_runtime()
first = verify_runtime()
child = subprocess.run([sys.executable, '-c', %r], text=True, capture_output=True, check=True)
second = json.loads(child.stdout)
assert first['collision_convex_file'] == second['collision_convex_file']
assert first['collision_convex_sha256'] == second['collision_convex_sha256']
assert first['pid'] != second['pid']
print(json.dumps(second))
''' % PROBE
  result = probe(config, parent)
  assert result.returncode == 0, result.stderr
  assert json.loads(result.stdout)["collision_convex_sha256"] == digest


def test_checkout_default_works_from_another_working_directory(tmp_path):
  root, digest = package(tmp_path, "dependency")
  config = configuration(tmp_path, root, digest)
  code = f'''
import os
from pathlib import Path
from src import mujoco_warp_runtime as runtime
os.environ.pop('HIMLOCO_RUNTIME_CONFIG', None)
runtime.DEFAULT_CONFIG = Path({str(config)!r})
os.chdir({str(tmp_path)!r})
'''+ PROBE
  result = probe(config, code)
  assert result.returncode == 0, result.stderr
  assert json.loads(result.stdout)["config_file"] == str(config)


def test_archives_provenance_from_the_calling_process(tmp_path):
  root, digest = package(tmp_path, "dependency")
  config = configuration(tmp_path, root, digest)
  output = tmp_path / "training/params/runtime_rank3.json"
  code = f'''
import json, os
from pathlib import Path
from src.mujoco_warp_runtime import configure_runtime, write_runtime_provenance
configure_runtime()
evidence = write_runtime_provenance(Path({str(output)!r}), rank=3)
assert evidence['pid'] == os.getpid()
'''
  result = probe(config, code)
  assert result.returncode == 0, result.stderr
  evidence = json.loads(output.read_text())
  assert evidence["rank"] == 3 and evidence["collision_convex_sha256"] == digest


def test_configured_missing_dependency_never_uses_installed_package(tmp_path):
  config = configuration(tmp_path, tmp_path / "absent", "a" * 64)
  result = probe(config)
  assert result.returncode != 0
  assert "collision_convex.py" in result.stderr


def test_wrong_source_hash_stops_before_import(tmp_path):
  marker = tmp_path / "imported"
  root, _ = package(tmp_path, "dependency", f"open({str(marker)!r}, 'w').write('imported')\n")
  config = configuration(tmp_path, root, "a" * 64)
  result = probe(config)
  assert result.returncode != 0
  assert "SHA-256" in result.stderr and not marker.exists()


def test_already_imported_different_package_is_rejected(tmp_path):
  old, _ = package(tmp_path, "original", "VALUE = 'original'\n")
  fixed, digest = package(tmp_path, "fixed")
  config = configuration(tmp_path, fixed, digest)
  code = f"import sys; sys.path.insert(0, {str(old)!r}); import mujoco_warp\n" + PROBE
  result = probe(config, code)
  assert result.returncode != 0
  assert "already imported" in result.stderr


def test_known_defective_source_is_rejected_even_if_it_matches_config(tmp_path):
  root, digest = package(tmp_path, "dependency")
  config = configuration(tmp_path, root, digest)
  code = f"from src import mujoco_warp_runtime as runtime; runtime.KNOWN_DEFECTIVE_SHA256 = {digest!r}\n" + PROBE
  result = probe(config, code)
  assert result.returncode != 0
  assert "known defective" in result.stderr


def test_known_defective_installed_source_is_rejected_without_config(tmp_path):
  root, digest = package(tmp_path, "dependency")
  code = f'''
import os, sys
from pathlib import Path
from src import mujoco_warp_runtime as runtime
os.environ.pop('HIMLOCO_RUNTIME_CONFIG', None)
runtime.DEFAULT_CONFIG = Path({str(tmp_path / 'absent.json')!r})
runtime.KNOWN_DEFECTIVE_SHA256 = {digest!r}
sys.path.insert(0, {str(root)!r})
runtime.verify_runtime()
'''
  result = probe(tmp_path / "unused.json", code)
  assert result.returncode != 0 and "known defective" in result.stderr


def test_source_changed_after_import_is_rejected(tmp_path):
  root, digest = package(tmp_path, "dependency")
  config = configuration(tmp_path, root, digest)
  collision = root / "mujoco_warp/_src/collision_convex.py"
  code = '''
from pathlib import Path
from src.mujoco_warp_runtime import configure_runtime, verify_runtime
configure_runtime()
import mujoco_warp._src.collision_convex
Path(%r).write_text("VALUE = 'changed'\\n")
verify_runtime()
''' % str(collision)
  result = probe(config, code)
  assert result.returncode != 0 and "SHA-256" in result.stderr


@pytest.mark.parametrize("updates", [{"unknown_option": True}, {"collision_convex_sha256": "bad"}])
def test_configuration_typos_are_rejected(tmp_path, updates):
  root, digest = package(tmp_path, "dependency")
  config = configuration(tmp_path, root, digest)
  config.write_text(json.dumps({**json.loads(config.read_text()), **updates}))
  result = probe(config)
  assert result.returncode != 0 and "runtime config" in result.stderr


def test_explicit_missing_config_is_an_error(tmp_path):
  result = probe(tmp_path / "absent.json")
  assert result.returncode != 0 and "absent.json" in result.stderr


def test_unconfigured_import_does_not_select_or_initialize_a_dependency(tmp_path):
  # Use a subprocess so this assertion is independent of the pytest plugin imports.
  code = f'''
import os, sys
from pathlib import Path
from src import mujoco_warp_runtime as runtime
os.environ.pop('HIMLOCO_RUNTIME_CONFIG', None)
runtime.DEFAULT_CONFIG = Path({str(tmp_path / 'absent.json')!r})
before = list(sys.path)
assert runtime.configure_runtime() is None
assert sys.path == before
assert 'mujoco_warp' not in sys.modules
'''
  result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, text=True, capture_output=True)
  assert result.returncode == 0, result.stderr


def test_optional_gjk_pin_is_verified_and_archived(tmp_path):
  root, digest = package(tmp_path, 'dependency')
  gjk = root / 'mujoco_warp/_src/collision_gjk.py'
  gjk.write_text("VALUE = 'stable affine'\n")
  gjk_digest = hashlib.sha256(gjk.read_bytes()).hexdigest()
  config = configuration(tmp_path, root, digest, collision_gjk_sha256=gjk_digest)
  result = probe(config)
  assert result.returncode == 0, result.stderr
  evidence = json.loads(result.stdout)
  assert evidence['collision_gjk_sha256'] == gjk_digest
  assert evidence['collision_gjk_file'] == str(gjk)


def test_wrong_gjk_pin_stops_before_loading_a_dependency(tmp_path):
  root, digest = package(tmp_path, 'dependency')
  marker = tmp_path / 'imported'
  (root / 'mujoco_warp/__init__.py').write_text(f"open({str(marker)!r}, 'w').write('imported')\n")
  (root / 'mujoco_warp/_src/collision_gjk.py').write_text('# captured source\n')
  config = configuration(tmp_path, root, digest, collision_gjk_sha256='a' * 64)
  result = probe(config)
  assert result.returncode != 0 and 'collision_gjk.py' in result.stderr
  assert 'SHA-256' in result.stderr and not marker.exists()


def test_heightfield_helper_pin_is_checked_before_import_and_archived(tmp_path):
  root, digest = package(tmp_path, 'dependency')
  helper = root / 'mujoco_warp/_src/collision_hfield.py'
  helper.write_text('# pinned surface algorithm\n')
  helper_digest = hashlib.sha256(helper.read_bytes()).hexdigest()
  config = configuration(tmp_path, root, digest, collision_hfield_sha256=helper_digest)
  result = probe(config)
  assert result.returncode == 0, result.stderr
  assert json.loads(result.stdout)['collision_hfield_sha256'] == helper_digest
  helper.write_text('# modified helper\n')
  result = probe(config)
  assert result.returncode != 0 and 'SHA-256' in result.stderr


def test_invalid_heightfield_helper_digest_is_rejected(tmp_path):
  root, digest = package(tmp_path, 'dependency')
  config = configuration(tmp_path, root, digest, collision_hfield_sha256='not-a-sha256')
  result = probe(config)
  assert result.returncode != 0 and 'runtime config' in result.stderr
