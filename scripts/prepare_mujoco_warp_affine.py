#!/usr/bin/env python3
"""Prepare a source-pinned, isolated stable barycentric-coordinate variant.

The algorithm is unchanged: project a triangle on its largest-area coordinate
plane and solve its affine coordinates. Edge differences remove cancellation
between products of large absolute coordinates. There is no clipping, epsilon,
contact rejection, or renormalization after the solve.

This builds an experimental dependency; it does not select it for training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

CONVEX_SHA256 = 'dfdb76923e40be222c9e6a7e1880133c546f9c6f4a1d72a22b4f2557ae0ed7d9'
GJK_SHA256 = '82e719593331e6ef01c0cf04ec89254c0a4fc6d76ebcc64c6f604cd3a7899f56'
START = '@wp.func\ndef _tri_affine_coord('
END = '\n\n@wp.func\ndef _tri_point_intersect('
STABLE_FUNCTION = '''@wp.func
def _tri_affine_coord(v1: wp.vec3, v2: wp.vec3, v3: wp.vec3, p: wp.vec3) -> wp.vec3:
  # Affine coordinates in an edge basis. This is algebraically equivalent to
  # signed-area minors, without subtracting products of absolute positions.
  e2 = v2 - v1
  e3 = v3 - v1
  q = p - v1
  normal = wp.cross(e2, e3)
  a0 = wp.abs(normal[0])
  a1 = wp.abs(normal[1])
  a2 = wp.abs(normal[2])
  x = int(0)
  y = int(1)
  if a0 >= a1 and a0 >= a2:
    x = 1
    y = 2
  elif a1 >= a2:
    x = 0
    y = 2
  denominator = e2[x] * e3[y] - e3[x] * e2[y]
  l2 = (q[x] * e3[y] - e3[x] * q[y]) / denominator
  l3 = (e2[x] * q[y] - q[x] * e2[y]) / denominator
  return wp.vec3(1.0 - l2 - l3, l2, l3)
'''


def patch_source(source: bytes) -> bytes:
  if hashlib.sha256(source).hexdigest() != GJK_SHA256:
    raise ValueError('Unrecognized collision_gjk.py; refusing an ambiguous patch')
  text = source.decode()
  if text.count(START) != 1 or text.count(END) != 1:
    raise ValueError('Affine function boundaries are not unique')
  start, end = text.index(START), text.index(END)
  return (text[:start] + STABLE_FUNCTION.rstrip() + text[end:]).encode()


def prepare(base_root: Path, output: Path, cache: Path | None = None) -> dict:
  base_root, output = base_root.resolve(), output.resolve()
  package = base_root / 'mujoco_warp'
  convex = package / '_src/collision_convex.py'
  gjk = package / '_src/collision_gjk.py'
  if hashlib.sha256(convex.read_bytes()).hexdigest() != CONVEX_SHA256:
    raise ValueError('Base dependency must be the validated 3.11.0 PR1613 variant')
  patched = patch_source(gjk.read_bytes())
  if output.exists():
    raise FileExistsError(f'Output already exists: {output}')
  output.mkdir(parents=True)
  shutil.copytree(package, output / 'mujoco_warp', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
  target = output / 'mujoco_warp/_src/collision_gjk.py'
  target.write_bytes(patched)
  manifest = {'base_root': str(base_root), 'base_collision_convex_sha256': CONVEX_SHA256,
              'base_collision_gjk_sha256': GJK_SHA256,
              'collision_gjk_sha256': hashlib.sha256(patched).hexdigest(),
              'modified_files': ['mujoco_warp/_src/collision_gjk.py'],
              'method': 'projected triangle edge-coordinate solve',
              'upstream_backport': False, 'installed_package_modified': False,
              'training_selection_changed': False}
  config = {'package_root': str(output), 'collision_convex_sha256': CONVEX_SHA256,
            'collision_gjk_sha256': manifest['collision_gjk_sha256']}
  if cache is not None:
    cache = cache.resolve(); cache.mkdir(parents=True, exist_ok=True)
    config['warp_cache_path'] = str(cache)
  (output / 'affine_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
  (output / 'runtime_config.json').write_text(json.dumps(config, indent=2) + '\n')
  return manifest


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--base-root', type=Path, required=True)
  parser.add_argument('--output-dir', type=Path, required=True)
  parser.add_argument('--cache-dir', type=Path)
  args = parser.parse_args()
  print(json.dumps(prepare(args.base_root, args.output_dir, args.cache_dir), indent=2))


if __name__ == '__main__':
  main()
