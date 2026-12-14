#!/usr/bin/env python3
"""Two-geometry regression for captured heightfield/sphere collision errors.

Only the exact union of heightfield cells queried by the sphere's bounding box
is retained. All unused cells are zero. The full field dimensions are preserved
because changing grid spacing or local coordinates would change this regression.
No policy, reward, constraint solver, or integrator is executed.
This is a CPU/GPU differential diagnostic, not an independent physical oracle.
For top-surface truth (CPU can emit internal-prism contacts), use
check_mujoco_warp_hfield_capture with the full heightfield fixture.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def build_model(fixture: dict):
  import mujoco
  import numpy as np

  if fixture['schema'] not in ('himloco.hfield_sphere_regression.v1', 'himloco.hfield_sphere_regression.v2'):
    raise ValueError('Unsupported heightfield collision fixture schema')
  first = fixture['cases'][0]
  for case in fixture['cases']:
    if case['hfield_pos'] != first['hfield_pos'] or case['hfield_quat'] != first['hfield_quat']:
      raise ValueError('All cases must share the captured heightfield pose')
  text = lambda value: ' '.join(map(str, value))
  model = mujoco.MjModel.from_xml_string(f'''<mujoco>
    <option ccd_iterations="{fixture['ccd_iterations']}" ccd_tolerance="{fixture['ccd_tolerance']}"/>
    <asset><hfield name="terrain" nrow="{fixture['nrow']}" ncol="{fixture['ncol']}"
      size="{text(fixture['hfield_size'])}"/></asset>
    <worldbody>
      <geom name="terrain" type="hfield" hfield="terrain"
        pos="{text(first['hfield_pos'])}" quat="{text(first['hfield_quat'])}"/>
      <body><freejoint/><geom name="sphere" type="sphere" size="{first['sphere_radius']}"/></body>
    </worldbody></mujoco>''')
  model.opt.enableflags = fixture['enableflags']
  model.opt.disableflags = fixture['disableflags']
  data = model.hfield_data.reshape(fixture['nrow'], fixture['ncol'])
  if fixture['schema'] == 'himloco.hfield_sphere_regression.v2':
    import hashlib
    import io
    source = fixture['heightfield_data']
    payload = (Path(__file__).parent / 'fixtures' / source['file']).read_bytes()
    if hashlib.sha256(payload).hexdigest() != source['sha256']:
      raise ValueError('Full heightfield data SHA-256 mismatch')
    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
      full = archive[source['array']]
    if full.shape != data.shape or not np.isfinite(full).all():
      raise ValueError('Full heightfield data must match the finite captured grid')
    data[:] = full
  else:
    crop = np.asarray(fixture['data_crop'], dtype=np.float32)
    r, c = fixture['row_start'], fixture['col_start']
    if crop.ndim != 2 or not np.isfinite(crop).all():
      raise ValueError('Heightfield crop must be a finite matrix')
    if not (0 <= r < r + crop.shape[0] <= fixture['nrow'] and
            0 <= c < c + crop.shape[1] <= fixture['ncol']):
      raise ValueError('Heightfield crop exceeds the captured grid')
    for case in fixture['cases']:
      a, b = case['tested_row_range']; x, y = case['tested_col_range']
      if not (r <= a <= b < r + crop.shape[0] and c <= x <= y < c + crop.shape[1]):
        raise ValueError('A recorded collision queries cells missing from the crop')
    data[:] = fixture['fill_outside_tested_cells']
    data[r:r + crop.shape[0], c:c + crop.shape[1]] = crop
  # The original margin belongs to geom2. Both captured margins are zero.
  model.geom_margin[1] = fixture['margin']
  return model


def compare_contacts(reference: list[dict], observed: list[dict], *, tolerance_m: float) -> dict:
  import numpy as np

  if not reference or not observed:
    both_empty = not reference and not observed
    return {'passed': both_empty,
            'reason': 'Both backends report separation' if both_empty else 'Only one backend reports contact',
            'reference_count': len(reference), 'observed_count': len(observed)}
  distances = np.asarray([c['dist'] for c in observed])
  positions = np.asarray([c['pos'] for c in observed])
  refs = np.asarray([c['pos'] for c in reference])
  nearest = np.linalg.norm(positions[:, None] - refs[None, :], axis=-1).min(axis=1)
  distance_error = abs(float(distances.min()) - min(c['dist'] for c in reference))
  finite = bool(np.isfinite(distances).all() and np.isfinite(positions).all())
  return {'passed': finite and distance_error <= tolerance_m and float(nearest.max()) <= tolerance_m,
          'all_finite': finite, 'minimum_distance_error_m': distance_error,
          'maximum_nearest_reference_position_error_m': float(nearest.max()),
          'reference_count': len(reference), 'observed_count': len(observed)}


def check_collision(fixture: dict, device: str, *, tolerance_m: float = 1e-3) -> dict:
  import mujoco
  import numpy as np
  import mujoco_warp as mjw
  import warp as wp

  model = build_model(fixture)
  rows = []
  with wp.ScopedDevice(device):
    wm = mjw.put_model(model)
    wd = mjw.make_data(model, nworld=1, nconmax=64, nccdmax=64, njmax=64)
    for case in fixture['cases']:
      cpu = mujoco.MjData(model)
      cpu.qpos[:3] = case['sphere_pos']
      cpu.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
      mujoco.mj_kinematics(model, cpu)
      mujoco.mj_collision(model, cpu)
      # Test the identical recorded float32 geometry, not kinematic roundoff.
      positions = cpu.geom_xpos.astype(np.float32)
      matrices = cpu.geom_xmat.reshape(model.ngeom, 3, 3).astype(np.float32)
      cpu.geom_xpos[:] = positions
      cpu.geom_xmat[:] = matrices.reshape(model.ngeom, 9)
      mujoco.mj_collision(model, cpu)
      reference = [{'pos': c.pos.tolist(), 'dist': float(c.dist)} for c in cpu.contact[:cpu.ncon]]
      wd.geom_xpos.assign(wp.array(positions[None], dtype=wp.vec3, device=device))
      wd.geom_xmat.assign(wp.array(matrices[None], dtype=wp.mat33, device=device))
      mjw.collision(wm, wd)
      wp.synchronize()
      n = int(wd.nacon.numpy()[0])
      observed = [{'pos': p.tolist(), 'dist': float(d)} for p, d in
                  zip(wd.contact.pos.numpy()[:n], wd.contact.dist.numpy()[:n])]
      comparison = compare_contacts(reference, observed, tolerance_m=tolerance_m)
      overflow = int(wd.overflow.numpy()[0])
      rows.append({'case': case['name'], 'reference': reference, 'warp': observed,
                   **comparison, 'overflow': overflow, 'passed': comparison['passed'] and overflow == 0})
  return {'schema': 'himloco.hfield_sphere_check.v1', 'device': device,
          'backend': mjw.__file__, 'test_tolerance_m': tolerance_m,
          'model_ngeom': model.ngeom, 'passed': all(r['passed'] for r in rows), 'cases': rows}


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--fixture', type=Path, default=Path(__file__).parent / 'fixtures/mujoco_warp_hfield_sphere.json')
  parser.add_argument('--device', default='cuda:0')
  parser.add_argument('--output', type=Path, required=True)
  args = parser.parse_args()
  from src.mujoco_warp_runtime import configure_runtime, verify_runtime
  configure_runtime()
  result = check_collision(json.loads(args.fixture.read_text()), args.device)
  result['runtime'] = verify_runtime()
  args.output.parent.mkdir(parents=True, exist_ok=True)
  with args.output.open('x') as stream:
    json.dump(result, stream, indent=2)
    stream.write('\n')
  print(json.dumps(result, indent=2))
  raise SystemExit(0 if result['passed'] else 1)


if __name__ == '__main__':
  main()
