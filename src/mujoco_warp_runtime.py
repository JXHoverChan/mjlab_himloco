"""Select and verify an explicitly pinned MuJoCo-Warp before importing mjlab.

A checkout can select an isolated dependency using mujoco_warp.runtime.local.json.
No package is patched here. Missing or mismatching configured dependencies are
errors, and the known defective 3.11.0 convex implementation cannot train.
This module uses only the standard library; selection never initializes CUDA.
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "mujoco_warp.runtime.local.json"
CONFIG_ENV = "HIMLOCO_RUNTIME_CONFIG"
KNOWN_DEFECTIVE_SHA256 = "8d58ed4320e6fb4f897f23b34194bbde11980d57edbb0f65ccc9381d87440110"


def _sha256(path: Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()


def _config(config_file: Path | None) -> dict | None:
  selected = config_file if config_file is not None else os.environ.get(CONFIG_ENV)
  path = Path(selected).expanduser().resolve() if selected is not None else DEFAULT_CONFIG
  if selected is None and not path.exists():
    return None
  values = json.loads(path.read_text())
  required = {"package_root", "collision_convex_sha256"}
  allowed = required | {"warp_cache_path", "collision_gjk_sha256", "collision_hfield_sha256"}
  if not isinstance(values, dict) or not required <= values.keys() or values.keys() - allowed:
    raise ValueError(f"Invalid MuJoCo-Warp runtime config: {path}; expected {sorted(allowed)}")
  for key in ("collision_convex_sha256", "collision_gjk_sha256", "collision_hfield_sha256"):
    if key not in values:
      continue
    digest = values[key]
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
      raise ValueError(f"Invalid {key} SHA-256 in MuJoCo-Warp runtime config: {path}")
  for key in ("package_root", "warp_cache_path"):
    if key not in values:
      continue
    if not isinstance(values[key], str) or not values[key]:
      raise ValueError(f"Invalid {key} in MuJoCo-Warp runtime config: {path}")
    value = Path(values[key]).expanduser()
    values[key] = str((path.parent / value).resolve())
  return {"config_file": str(path), **values}


def _check_loaded_package(package_dir: Path) -> None:
  for name, module in list(sys.modules.items()):
    if name != "mujoco_warp" and not name.startswith("mujoco_warp."):
      continue
    filename = getattr(module, "__file__", None)
    if filename is not None and not Path(filename).resolve().is_relative_to(package_dir):
      raise RuntimeError(
        f"MuJoCo-Warp already imported from {filename}; configured package is {package_dir}. "
        "Select the dependency before importing mjlab or mujoco_warp and start a fresh process."
      )


def configure_runtime(config_file: Path | None = None) -> dict | None:
  """Apply a checkout's explicit dependency selection before any mjlab import."""
  config = _config(config_file)
  if config is None:
    return None
  root = Path(config["package_root"])
  package_dir = root / "mujoco_warp"
  collision = package_dir / "_src/collision_convex.py"
  actual = _sha256(collision)
  if not (package_dir / "__init__.py").is_file():
    raise FileNotFoundError(f"Configured MuJoCo-Warp package has no __init__.py: {package_dir}")
  if actual != config["collision_convex_sha256"]:
    raise RuntimeError(f"MuJoCo-Warp SHA-256 mismatch at {collision}: {actual}")
  for name in ("gjk", "hfield"):
    key = f"collision_{name}_sha256"
    if key in config:
      source = package_dir / f"_src/collision_{name}.py"
      source_digest = _sha256(source)
      if source_digest != config[key]:
        raise RuntimeError(f"MuJoCo-Warp SHA-256 mismatch at {source}: {source_digest}")
  _check_loaded_package(package_dir)
  # sys.path handles this process; PYTHONPATH and CONFIG_ENV handle fresh workers.
  sys.path[:] = [str(root), *(p for p in sys.path if p != str(root))]
  inherited = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p and p != str(root)]
  os.environ["PYTHONPATH"] = os.pathsep.join([str(root), *inherited])
  os.environ[CONFIG_ENV] = config["config_file"]
  if "warp_cache_path" in config:
    os.environ["WARP_CACHE_PATH"] = config["warp_cache_path"]
  return config


def verify_runtime(config_file: Path | None = None) -> dict:
  """Check the modules actually imported by this worker and return provenance."""
  config = configure_runtime(config_file)
  package = importlib.import_module("mujoco_warp")
  collision_module = importlib.import_module("mujoco_warp._src.collision_convex")
  package_file = Path(package.__file__).resolve()
  collision_file = Path(collision_module.__file__).resolve()
  digest = _sha256(collision_file)
  gjk_file = package_file.parent / "_src/collision_gjk.py"
  gjk_digest = _sha256(gjk_file) if gjk_file.is_file() else None
  hfield_file = package_file.parent / "_src/collision_hfield.py"
  hfield_digest = _sha256(hfield_file) if hfield_file.is_file() else None
  if config is not None:
    expected = Path(config["package_root"]) / "mujoco_warp/_src/collision_convex.py"
    if collision_file != expected or digest != config["collision_convex_sha256"]:
      raise RuntimeError(f"Loaded MuJoCo-Warp differs from the pinned runtime config: {collision_file}")
    if "collision_gjk_sha256" in config and gjk_digest != config["collision_gjk_sha256"]:
      raise RuntimeError(f"Loaded MuJoCo-Warp GJK SHA-256 differs from runtime config: {gjk_file}")
    if "collision_hfield_sha256" in config and hfield_digest != config["collision_hfield_sha256"]:
      raise RuntimeError(f"Loaded MuJoCo-Warp heightfield SHA-256 differs from runtime config: {hfield_file}")
    _check_loaded_package(expected.parent.parent)
  if digest == KNOWN_DEFECTIVE_SHA256:
    raise RuntimeError(
      f"Refusing known defective MuJoCo-Warp convex collision source: {collision_file}. "
      "Select the validated PR 1613 dependency in mujoco_warp.runtime.local.json "
      "before launching training. Version 3.11.0 alone does not identify the fix."
    )
  versions = {}
  for name in ("mjlab", "mujoco", "mujoco-warp", "warp-lang", "torch", "rsl-rl-lib"):
    try:
      versions[name] = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
      versions[name] = None
  return {
    "config_file": None if config is None else config["config_file"],
    "selection": config,
    "mujoco_warp_file": str(package_file),
    "mujoco_warp_version": getattr(package, "__version__", None),
    "collision_convex_file": str(collision_file),
    "collision_convex_sha256": digest,
    "collision_gjk_file": str(gjk_file) if gjk_file.is_file() else None,
    "collision_gjk_sha256": gjk_digest,
    "collision_hfield_file": str(hfield_file) if hfield_file.is_file() else None,
    "collision_hfield_sha256": hfield_digest,
    "distribution_versions": versions,
    "python_executable": sys.executable,
    "python_version": sys.version,
    "warp_cache_path": os.environ.get("WARP_CACHE_PATH"),
    "pid": os.getpid(),
  }


def write_runtime_provenance(path: Path, **context) -> dict:
  """Verify in the calling process and archive exactly what it loaded."""
  evidence = {**verify_runtime(), **context}
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(json.dumps(evidence, indent=2) + "\n")
  print(f"[Runtime] MuJoCo-Warp: {evidence['mujoco_warp_file']}", flush=True)
  print(f"[Runtime] collision_convex.py SHA-256: {evidence['collision_convex_sha256']}", flush=True)
  return evidence
