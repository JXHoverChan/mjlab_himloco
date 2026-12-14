#!/usr/bin/env python3
"""Backport pinned upstream heightfield-surface contacts to isolated 3.11.0.

PR1848 is not merged. The exact upstream helper is vendored with its license;
its caller is adapted only for the older adhesion/warning/kernel interfaces.
This does not edit installed packages or select a new training runtime.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

BASE_CONVEX_SHA256 = 'dfdb76923e40be222c9e6a7e1880133c546f9c6f4a1d72a22b4f2557ae0ed7d9'
BASE_GJK_SHA256 = '82e719593331e6ef01c0cf04ec89254c0a4fc6d76ebcc64c6f604cd3a7899f56'
PATCH = Path(__file__).resolve().parents[1] / 'patches/mujoco_warp_3_11_hfield_surface'
START = '    # geom1 has identity pose\n'
END = '\n  return ccd_hfield_kernel\n'
IMPORT = 'from mujoco_warp._src.collision_gjk import support\n'


def patch_source(source: bytes, body: str) -> bytes:
  if hashlib.sha256(source).hexdigest() != BASE_CONVEX_SHA256:
    raise ValueError('Unrecognized collision_convex.py; require validated 3.11.0 PR1613')
  text = source.decode()
  if any(text.count(marker) != 1 for marker in (START, END, IMPORT)):
    raise ValueError('Heightfield branch boundaries are not unique')
  a, b = text.index(START), text.index(END)
  text = text[:a] + body.rstrip() + '\n' + text[b:]
  text = text.replace(IMPORT, IMPORT +
    'from mujoco_warp._src.collision_hfield import hfield_cell_contact\n'
    'from mujoco_warp._src.collision_hfield import hfield_triangle\n')
  return text.encode()


def prepare(base_root: Path, output: Path, cache: Path | None = None) -> dict:
  meta = json.loads((PATCH / 'source_manifest.json').read_text())
  helper = (PATCH / 'collision_hfield.py').read_bytes()
  body = (PATCH / 'kernel_body.py.txt').read_bytes()
  for name, data in [('collision_hfield', helper), ('kernel_body', body)]:
    if hashlib.sha256(data).hexdigest() != meta[name + '_sha256']:
      raise ValueError(f'Vendored {name} differs from the pinned upstream source')
  base_root, output = base_root.resolve(), output.resolve()
  package = base_root / 'mujoco_warp'
  gjk = package / '_src/collision_gjk.py'
  if hashlib.sha256(gjk.read_bytes()).hexdigest() != BASE_GJK_SHA256:
    raise ValueError('GJK source differs from the validated 3.11.0 dependency')
  patched = patch_source((package / '_src/collision_convex.py').read_bytes(), body.decode())
  if output.exists():
    raise FileExistsError(f'Output already exists: {output}')
  output.mkdir(parents=True)
  shutil.copytree(package, output / 'mujoco_warp', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
  (output / 'mujoco_warp/_src/collision_convex.py').write_bytes(patched)
  (output / 'mujoco_warp/_src/collision_hfield.py').write_bytes(helper)
  manifest = {**meta, 'base_root': str(base_root),
              'base_collision_convex_sha256': BASE_CONVEX_SHA256,
              'collision_convex_sha256': hashlib.sha256(patched).hexdigest(),
              'collision_gjk_sha256': BASE_GJK_SHA256,
              'installed_package_modified': False, 'training_selection_changed': False}
  config = {'package_root': str(output), 'collision_convex_sha256': manifest['collision_convex_sha256'],
            'collision_gjk_sha256': BASE_GJK_SHA256, 'collision_hfield_sha256': meta['collision_hfield_sha256']}
  if cache is not None:
    cache = cache.resolve(); cache.mkdir(parents=True, exist_ok=True)
    config['warp_cache_path'] = str(cache)
  (output / 'hfield_surface_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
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
