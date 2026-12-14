#!/usr/bin/env python3
"""Prepare a source-pinned pair-local frame for heightfield convex collision.

This applies the same common-origin numerical principle as upstream PR1613 to
its separate heightfield path. Heightfield filtering/grid queries remain in the
heightfield frame; only each convex-prism CCD solve is translated. Witnesses
are transformed back before contact construction. No geometry, tolerances,
contacts, solver settings, or state values are clipped or discarded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

CONVEX_SHA256 = 'dfdb76923e40be222c9e6a7e1880133c546f9c6f4a1d72a22b4f2557ae0ed7d9'
GJK_SHA256 = '82e719593331e6ef01c0cf04ec89254c0a4fc6d76ebcc64c6f604cd3a7899f56'
POSE = '    # geom1 has identity pose\n'
PRISM = '          geom1.hfprism = prism\n'
CENTER = '          x1 = geom1.pos + geom1.rot @ (prism[0] + prism[1] + prism[2] + prism[3] + prism[4] + prism[5]) * wp.static(1.0 / 6.0)\n'
CONTACT = '          pos_local = 0.5 * (w1 + w2)\n'


def patch_source(source: bytes) -> bytes:
  if hashlib.sha256(source).hexdigest() != CONVEX_SHA256:
    raise ValueError('Unrecognized collision_convex.py; require the validated 3.11.0 PR1613 source')
  text = source.decode()
  for marker in (POSE, PRISM, CENTER, CONTACT):
    if text.count(marker) != 1:
      raise ValueError('Heightfield CCD source boundaries are not unique')
  text = text.replace(POSE,
    '    # Common origin for all CCD queries against this heightfield pair.\n'
    '    # Filtering and prism generation above/below keep heightfield coordinates.\n'
    '    hfield_origin = geom2.pos\n'
    '    geom2.pos = wp.vec3(0.0)\n\n' + POSE)
  text = text.replace(PRISM,
    '          # Translate all six prism vertices, including its base, with geom2.\n'
    '          prism_local = mat63()\n'
    '          for vertex in range(6):\n'
    '            prism_local[vertex] = prism[vertex] - hfield_origin\n'
    '          geom1.hfprism = prism_local\n')
  text = text.replace(CENTER,
    '          x1 = (prism_local[0] + prism_local[1] + prism_local[2] + prism_local[3] + prism_local[4] + prism_local[5]) * wp.static(1.0 / 6.0)\n')
  text = text.replace(CONTACT, '          pos_local = 0.5 * (w1 + w2) + hfield_origin\n')
  return text.encode()


def prepare(base_root: Path, output: Path, cache: Path | None = None) -> dict:
  base_root, output = base_root.resolve(), output.resolve()
  package = base_root / 'mujoco_warp'
  convex, gjk = (package / '_src' / name for name in ['collision_convex.py', 'collision_gjk.py'])
  if hashlib.sha256(gjk.read_bytes()).hexdigest() != GJK_SHA256:
    raise ValueError('GJK source does not match the validated 3.11.0 dependency')
  patched = patch_source(convex.read_bytes())
  if output.exists():
    raise FileExistsError(f'Output already exists: {output}')
  output.mkdir(parents=True)
  shutil.copytree(package, output / 'mujoco_warp', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
  (output / 'mujoco_warp/_src/collision_convex.py').write_bytes(patched)
  manifest = {'base_root': str(base_root), 'base_collision_convex_sha256': CONVEX_SHA256,
              'collision_convex_sha256': hashlib.sha256(patched).hexdigest(),
              'collision_gjk_sha256': GJK_SHA256,
              'modified_files': ['mujoco_warp/_src/collision_convex.py'],
              'method': 'common collision-pair origin in the heightfield CCD path',
              'upstream_backport': False, 'installed_package_modified': False,
              'training_selection_changed': False}
  config = {'package_root': str(output), 'collision_convex_sha256': manifest['collision_convex_sha256'],
            'collision_gjk_sha256': GJK_SHA256}
  if cache is not None:
    cache = cache.resolve(); cache.mkdir(parents=True, exist_ok=True)
    config['warp_cache_path'] = str(cache)
  (output / 'hfield_local_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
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
