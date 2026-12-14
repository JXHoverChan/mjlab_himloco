#!/usr/bin/env python3
"""Prepare an isolated, source-checked backport of upstream MuJoCo-Warp PR 1613.

The installed package is never modified. --runtime-config makes training select
the dependency persistently; activate.sh also supports controlled replay.
This backport is limited to the exact 3.11.0 source validated on the server.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shlex
import shutil

SOURCE_SHA256 = "8d58ed4320e6fb4f897f23b34194bbde11980d57edbb0f65ccc9381d87440110"
UPSTREAM_COMMIT = "917a14b77735944140b66345325c8a14f2fe6be7"
GJK_CALL = "    needs_epa, dist, ncollision, w1, w2, gjk_result, geom1, geom2 = gjk_phase("
CONTACT_POSITION = "        0.5 * (witness1[i] + witness2[i]),"


def patch_source(source: str) -> str:
  """Apply the upstream coordinate change, refusing ambiguous source layouts."""
  if source.count(GJK_CALL) != 1 or source.count(CONTACT_POSITION) != 1:
    raise ValueError("Source does not match the unpatched CCD layout; refusing to modify it")
  shifted = (
    "    # Shift origin to geom1 position for translation invariance with numerical precision.\n"
    "    origin = geom1.pos\n"
    "    geom1.pos = wp.vec3(0.0)\n"
    "    geom2.pos = geom2.pos - origin\n"
  )
  return source.replace(GJK_CALL, shifted + GJK_CALL).replace(
    CONTACT_POSITION, "        0.5 * (witness1[i] + witness2[i]) + origin,"
  )


def validate_source(source: bytes) -> None:
  digest = hashlib.sha256(source).hexdigest()
  if digest != SOURCE_SHA256:
    raise ValueError(
      f"Unrecognized collision_convex.py SHA-256: {digest}. "
      "Do not backport blindly to another version or an already modified package."
    )


def prepare(output_dir: Path, cache_dir: Path | None = None,
            runtime_config_file: Path | None = None) -> Path:
  if runtime_config_file is not None:
    runtime_config_file = runtime_config_file.expanduser().resolve()
    if runtime_config_file.exists():
      raise FileExistsError(f"Runtime config already exists: {runtime_config_file}")
  distribution = importlib.metadata.distribution("mujoco-warp")
  if distribution.version != "3.11.0":
    raise ValueError(f"This backport requires mujoco-warp==3.11.0, found {distribution.version}")
  package_dir = Path(distribution.locate_file("mujoco_warp")).resolve()
  original = (package_dir / "_src/collision_convex.py").read_bytes()
  validate_source(original)
  patched = patch_source(original.decode("utf-8"))
  output_dir = output_dir.expanduser().resolve()
  if output_dir.exists():
    raise FileExistsError(f"Output already exists; choose a new directory: {output_dir}")
  output_dir.mkdir(parents=True)
  destination = output_dir / "mujoco_warp"
  shutil.copytree(package_dir, destination, ignore=shutil.ignore_patterns("__pycache__"))
  (destination / "_src/collision_convex.py").write_text(patched, encoding="utf-8")
  manifest = {
    "base_version": distribution.version,
    "original_package": str(package_dir),
    "upstream_pr": "https://github.com/google-deepmind/mujoco_warp/pull/1613",
    "upstream_merge_commit": UPSTREAM_COMMIT,
    "original_collision_convex_sha256": SOURCE_SHA256,
    "patched_collision_convex_sha256": hashlib.sha256(patched.encode("utf-8")).hexdigest(),
    "modified_files": ["mujoco_warp/_src/collision_convex.py"],
    "installed_package_modified": False,
  }
  (output_dir / "backport_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
  activation = (
    "# Select the explicitly backported dependency for this shell and its children.\n"
    f"export PYTHONPATH={shlex.quote(str(output_dir))}\"${{PYTHONPATH:+:$PYTHONPATH}}\"\n"
  )
  if cache_dir is not None:
    cache_dir = cache_dir.expanduser().resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    activation += f"export WARP_CACHE_PATH={shlex.quote(str(cache_dir))}\n"
  (output_dir / "activate.sh").write_text(activation)
  runtime = {
    "package_root": str(output_dir),
    "collision_convex_sha256": manifest["patched_collision_convex_sha256"],
  }
  if cache_dir is not None:
    runtime["warp_cache_path"] = str(cache_dir)
  (output_dir / "runtime_config.json").write_text(json.dumps(runtime, indent=2) + "\n")
  if runtime_config_file is not None:
    runtime_config_file.parent.mkdir(parents=True, exist_ok=True)
    with runtime_config_file.open("x") as stream:
      stream.write(json.dumps(runtime, indent=2) + "\n")
  return output_dir


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--output-dir", type=Path, required=True)
  parser.add_argument("--cache-dir", type=Path)
  parser.add_argument("--runtime-config", type=Path,
                      help="write the checkout's persistent mujoco_warp.runtime.local.json")
  args = parser.parse_args()
  output = prepare(args.output_dir, args.cache_dir, args.runtime_config)
  print(f"Prepared upstream PR 1613 backport: {output}")
  if args.runtime_config is not None:
    print(f"Persistent training runtime config: {args.runtime_config.resolve()}")
  print(f"For standalone diagnostic replay: source {shlex.quote(str(output / 'activate.sh'))}")
  print("The original installed package and all training configurations are unchanged.")


if __name__ == "__main__":
  main()
