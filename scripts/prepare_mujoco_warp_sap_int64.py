#!/usr/bin/env python3
"""Create an isolated MuJoCo-Warp overlay with per-world SAP prefix sums."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import shutil

DRIVER_SHA256 = "760f21aaeeb156929965ffa5645399dde5f8bf79e3f6a502d5278b9ab949c6ba"
CONVEX_SHA256 = "dfdb76923e40be222c9e6a7e1880133c546f9c6f4a1d72a22b4f2557ae0ed7d9"
SAP_WORLD_SCAN = '''@wp.func
def _sap_world_prefix(
  cumulative_sum_in: wp.array2d[int],
  chunk_prefix_in: wp.array2d[int],
  worldid: int,
  geomid: int,
) -> int:
  chunkid = geomid // 256
  prefix = 0
  if chunkid > 0:
    prefix = chunk_prefix_in[worldid, chunkid - 1]
  return cumulative_sum_in[worldid, geomid] + prefix


@wp.func
def _sap_world_binary_search(
  cumulative_sum_in: wp.array2d[int],
  chunk_prefix_in: wp.array2d[int],
  worldid: int,
  value: int,
  lower: int,
  upper: int,
) -> int:
  while lower < upper:
    mid = (lower + upper) >> 1
    if _sap_world_prefix(cumulative_sum_in, chunk_prefix_in, worldid, mid) > value:
      upper = mid
    else:
      lower = mid + 1
  return upper


@wp.kernel
def _sap_scan_world_chunks(
  range_in: wp.array2d[int],
  cumulative_sum_out: wp.array2d[int],
  chunk_totals_out: wp.array2d[int],
):
  worldid, chunkid = wp.tid()
  values = wp.tile_load(range_in[worldid], shape=256, offset=chunkid * 256)
  prefix = wp.tile_scan_inclusive(values)
  wp.tile_store(cumulative_sum_out[worldid], prefix, offset=chunkid * 256)
  chunk_totals_out[worldid, chunkid] = wp.tile_extract(prefix, 255)


@wp.kernel
def _sap_scan_chunk_totals(
  chunk_totals_in: wp.array2d[int],
  chunk_prefix_out: wp.array2d[int],
):
  worldid = wp.tid()
  totals = wp.tile_load(chunk_totals_in[worldid], shape=256)
  prefix = wp.tile_scan_inclusive(totals)
  wp.tile_store(chunk_prefix_out[worldid], prefix)


'''


def sha256(data: bytes) -> str:
  return hashlib.sha256(data).hexdigest()


def patch_source(source: str, workers_per_world: int | None = None) -> str:
  """Use per-world SAP prefixes and exact grid-stride candidate traversal."""
  if workers_per_world is not None and (
    isinstance(workers_per_world, bool) or not isinstance(workers_per_world, int) or workers_per_world < 1
  ):
    raise ValueError("workers_per_world must be a positive integer")

  worker_count = "m.ngeom" if workers_per_world is None else str(workers_per_world)
  patched = source
  replacements = (
    (
      "    cumulative_sum_in: wp.array[int],\n    nsweep_in: int,",
      "    cumulative_sum_in: wp.array2d[int],\n    chunk_prefix_in: wp.array2d[int],\n    nsweep_in: int,",
    ),
    (
      "    worldgeomid = wp.tid()\n\n    nworldgeom = nworld_in * ngeom\n    nworkpackages = cumulative_sum_in[nworldgeom - 1]\n\n    while worldgeomid < nworkpackages:\n      # binary search to find current and next geom pair indices\n      i = sap_binary_search(cumulative_sum_in, worldgeomid, 0, nworldgeom)\n      j = i + worldgeomid + 1\n\n      if i > 0:\n        j -= cumulative_sum_in[i - 1]\n\n      worldid = i // ngeom\n      i = i % ngeom\n      j = j % ngeom",
      "    worldid, worldgeomid = wp.tid()\n    nworkpackages = _sap_world_prefix(cumulative_sum_in, chunk_prefix_in, worldid, ngeom - 1)\n\n    while worldgeomid < nworkpackages:\n      i = _sap_world_binary_search(\n        cumulative_sum_in, chunk_prefix_in, worldid, worldgeomid, 0, ngeom\n      )\n      j = i + worldgeomid + 1\n\n      if i > 0:\n        j -= _sap_world_prefix(cumulative_sum_in, chunk_prefix_in, worldid, i - 1)\n\n      j = j % ngeom",
    ),
    (
      "  range_ = wp.empty((d.nworld, m.ngeom), dtype=int)\n  cumulative_sum = wp.empty((d.nworld, m.ngeom), dtype=int)\n  segmented_index = wp.empty(d.nworld + 1 if m.opt.broadphase == BroadphaseType.SAP_SEGMENTED else 0, dtype=int)",
      "  if m.ngeom > 65535:\n    raise ValueError(\"Per-world SAP prefix exceeds the supported int32 bound for this geometry count\")\n  scan_size = ((m.ngeom + 255) // 256) * 256\n  scan_chunks = scan_size // 256\n  range_ = wp.zeros((d.nworld, scan_size), dtype=int)\n  cumulative_sum = wp.empty((d.nworld, scan_size), dtype=int)\n  chunk_totals = wp.zeros((d.nworld, 256), dtype=int)\n  chunk_prefix = wp.empty_like(chunk_totals)\n  segmented_index = wp.empty(d.nworld + 1 if m.opt.broadphase == BroadphaseType.SAP_SEGMENTED else 0, dtype=int)",
    ),
    (
      "  # scan is used for load balancing among the threads\n  wp.utils.array_scan(range_.reshape(-1), cumulative_sum.reshape(-1), True)\n\n  # estimate number of overlap checks\n  # assumes each geom has 5 other geoms (batched over all worlds)\n  nsweep = 5 * nworldgeom",
      "  wp.launch_tiled(\n    kernel=_sap_scan_world_chunks,\n    dim=(d.nworld, scan_chunks),\n    inputs=[range_, cumulative_sum, chunk_totals],\n    block_dim=256,\n  )\n  wp.launch_tiled(\n    kernel=_sap_scan_chunk_totals,\n    dim=d.nworld,\n    inputs=[chunk_totals, chunk_prefix],\n    block_dim=256,\n  )\n\n  # Candidate prefixes and work cursors are independent per world.\n  nsweep = 5 * m.ngeom",
    ),
    (
      "  wp.launch_tiled(\n    kernel=_sap_scan_world_chunks,\n    dim=(d.nworld, scan_chunks),\n    inputs=[range_, cumulative_sum, chunk_totals],\n    block_dim=256,\n  )\n  wp.launch_tiled(\n    kernel=_sap_scan_chunk_totals,\n    dim=d.nworld,\n    inputs=[chunk_totals, chunk_prefix],\n    block_dim=256,\n  )\n\n  # Candidate prefixes and work cursors are independent per world.\n  nsweep = 5 * m.ngeom",
      "  wp.launch_tiled(\n    kernel=_sap_scan_world_chunks,\n    dim=(d.nworld, scan_chunks),\n    inputs=[range_, cumulative_sum, chunk_totals],\n    block_dim=256,\n  )\n  wp.launch_tiled(\n    kernel=_sap_scan_chunk_totals,\n    dim=d.nworld,\n    inputs=[chunk_totals, chunk_prefix],\n    block_dim=256,\n  )\n\n  # One worker starts at each geom; the kernel's grid-stride loop covers every\n  # candidate package without estimating a fixed overlap count per geom.\n  nsweep = m.ngeom",
      f"  wp.launch_tiled(\n    kernel=_sap_scan_world_chunks,\n    dim=(d.nworld, scan_chunks),\n    inputs=[range_, cumulative_sum, chunk_totals],\n    block_dim=256,\n  )\n  wp.launch_tiled(\n    kernel=_sap_scan_chunk_totals,\n    dim=d.nworld,\n    inputs=[chunk_totals, chunk_prefix],\n    block_dim=256,\n  )\n\n  # Each worker advances by nsweep_in, so this launch width may be smaller\n  # than the per-world candidate count without omitting candidate packages.\n  nsweep = {worker_count}",
    ),
    ("    dim=nsweep,", "    dim=(d.nworld, nsweep),"),
    (
      "      cumulative_sum.reshape(-1),\n      nsweep,",
      "      cumulative_sum,\n      chunk_prefix,\n      nsweep,",
    ),
  )
  for replacement in replacements:
    if len(replacement) == 2:
      old, new = replacement
    else:
      old, default_new, parameterized_new = replacement
      new = default_new if workers_per_world is None else parameterized_new
    if patched.count(old) != 1:
      raise ValueError(f"Expected exactly one SAP source anchor, found {patched.count(old)}: {old[:80]!r}")
    patched = patched.replace(old, new)

  anchor = "@cache_kernel\ndef _sap_broadphase("
  if patched.count(anchor) != 1:
    raise ValueError("Expected exactly one SAP kernel insertion point")
  return patched.replace(anchor, SAP_WORLD_SCAN + anchor)


def prepare(
  source_package: Path,
  output_dir: Path,
  cache_dir: Path | None = None,
  workers_per_world: int | None = None,
) -> Path:
  package_dir = source_package.expanduser().resolve()
  if package_dir.name != "mujoco_warp" or not (package_dir / "__init__.py").is_file():
    raise ValueError(f"Expected an explicit mujoco_warp package directory, got {package_dir}")
  driver_path = package_dir / "_src/collision_driver.py"
  driver_bytes = driver_path.read_bytes()
  if sha256(driver_bytes) != DRIVER_SHA256:
    raise ValueError(f"Unrecognized collision_driver.py: {sha256(driver_bytes)}")
  convex_path = package_dir / "_src/collision_convex.py"
  convex_bytes = convex_path.read_bytes()
  if sha256(convex_bytes) != CONVEX_SHA256:
    raise ValueError(f"Expected the existing PR1613 convex backport, found {sha256(convex_bytes)}")

  output_dir = output_dir.expanduser().resolve()
  if output_dir.exists():
    raise FileExistsError(f"Output already exists; choose a new directory: {output_dir}")
  output_dir.mkdir(parents=True)
  destination = output_dir / "mujoco_warp"
  shutil.copytree(package_dir, destination, ignore=shutil.ignore_patterns("__pycache__"))
  patched = patch_source(driver_bytes.decode("utf-8"), workers_per_world=workers_per_world)
  (destination / "_src/collision_driver.py").write_text(patched, encoding="utf-8")

  manifest = {
    "base_package": str(package_dir),
    "collision_driver_original_sha256": DRIVER_SHA256,
    "collision_driver_patched_sha256": sha256(patched.encode("utf-8")),
    "collision_convex_preserved_sha256": sha256(convex_bytes),
    "modified_files": ["mujoco_warp/_src/collision_driver.py"],
    "sap_prefix_dtype": "per-world int32 after hierarchical tile scan",
    "candidate_workers_per_world": workers_per_world if workers_per_world is not None else "ngeom",
    "candidate_traversal": "exact grid-stride traversal",
    "installed_package_modified": False,
  }
  (output_dir / "backport_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
  activation = f"export PYTHONPATH={shlex.quote(str(output_dir))}\"${{PYTHONPATH:+:$PYTHONPATH}}\"\n"
  if cache_dir is not None:
    cache_dir = cache_dir.expanduser().resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    activation += f"export WARP_CACHE_PATH={shlex.quote(str(cache_dir))}\n"
  (output_dir / "activate.sh").write_text(activation)
  return output_dir


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--source-package", type=Path, required=True,
                      help="Verified mujoco_warp package directory to copy before the SAP edit")
  parser.add_argument("--output-dir", type=Path, required=True)
  parser.add_argument("--cache-dir", type=Path)
  parser.add_argument(
    "--workers-per-world",
    type=int,
    help="Candidate traversal threads per world; omitted preserves one worker per geom",
  )
  args = parser.parse_args()
  output = prepare(
    args.source_package,
    args.output_dir,
    args.cache_dir,
    workers_per_world=args.workers_per_world,
  )
  print(f"Prepared isolated per-world SAP prefix overlay: {output}")
  print(f"Activate with: source {shlex.quote(str(output / 'activate.sh'))}")
  print("The installed package and existing PR1613 convex backport were not modified.")


if __name__ == "__main__":
  main()
