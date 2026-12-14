#!/usr/bin/env python3
"""Verify captured sphere contacts against real surface geometry, not CPU prisms.

No policy, reward, constraint solver, or integrator is executed. Both the original
CPU differential result and the independent geometric verdict are retained.
Multiple worlds receive distinct rigid transforms; the source geometry is exact.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path


def judge_contacts(fixture, data, case, contacts, tolerance_m=1e-3):
  import numpy as np
  from scripts.hfield_surface_reference import height_at_xy, sphere_surface_reference
  oracle = sphere_surface_reference(fixture, data, case)
  expected = oracle['sphere_signed_distance']
  result = {'oracle': oracle, 'contact_count': len(contacts)}
  if not contacts:
    return {**result, 'passed': expected > fixture['margin'], 'reason': 'No contacts'}
  values = np.array([[c['dist'], *c['pos'], *c['normal']] for c in contacts])
  if not np.isfinite(values).all():
    return {**result, 'passed': False, 'reason': 'Nonfinite contact geometry'}
  deepest = contacts[int(np.argmin(values[:, 0]))]
  rotation = np.asarray(case['hfield_matrix'])
  shift = np.asarray(case['hfield_pos'])
  center = np.asarray(case['sphere_pos'])
  witnesses = []
  for contact in contacts:
    pos, normal, dist = np.asarray(contact['pos']), np.asarray(contact['normal']), contact['dist']
    surface_point = rotation.T @ (pos - .5 * dist * normal - shift)
    sphere_point = pos + .5 * dist * normal
    try:
      height_error = abs(surface_point[2] - height_at_xy(data, fixture['hfield_size'], surface_point[:2]))
    except ValueError:
      height_error = None
    witnesses.append({'surface_height_error_m': None if height_error is None else float(height_error),
                      'sphere_radius_error_m': float(abs(np.linalg.norm(sphere_point - center) - case['sphere_radius'])),
                      'normal_length_error': float(abs(np.linalg.norm(normal) - 1.))})
  errors = {'minimum_distance_error_m': abs(deepest['dist'] - expected),
            'deepest_position_error_m': float(np.linalg.norm(np.asarray(deepest['pos']) - oracle['contact_midpoint_world'])),
            'deepest_normal_error': float(np.linalg.norm(np.asarray(deepest['normal']) - oracle['normal_world']))}
  passed = expected <= fixture['margin'] and errors['minimum_distance_error_m'] <= tolerance_m
  passed = passed and errors['deepest_position_error_m'] <= tolerance_m and errors['deepest_normal_error'] <= .01
  passed = passed and all(w['surface_height_error_m'] is not None and w['surface_height_error_m'] <= tolerance_m and w['sphere_radius_error_m'] <= tolerance_m
                          and w['normal_length_error'] <= 1e-4 for w in witnesses)
  return {**result, **errors, 'witnesses': witnesses, 'passed': bool(passed)}


def check_capture(fixture, device, worlds):
  import mujoco
  import mujoco_warp as mjw
  import numpy as np
  import warp as wp
  from scripts.check_mujoco_warp_hfield import build_model, compare_contacts
  if fixture['schema'] != 'himloco.hfield_sphere_regression.v2':
    raise ValueError('Independent surface check requires the complete heightfield fixture')
  if worlds < 1:
    raise ValueError('worlds must be positive')
  model = build_model(fixture)
  heightfield = model.hfield_data.reshape(fixture['nrow'], fixture['ncol'])
  rows = []
  with wp.ScopedDevice(device):
    wm = mjw.put_model(model)
    wd = mjw.make_data(model, nworld=worlds, nconmax=64, nccdmax=64, njmax=64)
    for case in fixture['cases']:
      cpu = mujoco.MjData(model)
      cpu.qpos[:3] = case['sphere_pos']; cpu.qpos[3:7] = [1., 0., 0., 0.]
      mujoco.mj_kinematics(model, cpu)
      poses, matrices, actual = [], [], []
      for world in range(worlds):
        angle = 2 * np.pi * world / worlds
        rot = np.array([[np.cos(angle), -np.sin(angle), 0.], [np.sin(angle), np.cos(angle), 0.], [0., 0., 1.]])
        shift = np.array([10. * world, -3. * world, 2. * world])
        positions = (cpu.geom_xpos @ rot.T + shift).astype(np.float32)
        frames = (rot[None] @ cpu.geom_xmat.reshape(model.ngeom, 3, 3)).astype(np.float32)
        poses.append(positions); matrices.append(frames)
        actual.append({**case, 'sphere_pos': positions[1].astype(float).tolist(),
                       'hfield_pos': positions[0].astype(float).tolist(), 'hfield_matrix': frames[0].astype(float).tolist()})
      cpu.geom_xpos[:] = poses[0]; cpu.geom_xmat[:] = matrices[0].reshape(model.ngeom, 9)
      mujoco.mj_collision(model, cpu)
      cpu_contacts = [{'pos': c.pos.tolist(), 'dist': float(c.dist)} for c in cpu.contact[:cpu.ncon]]
      wd.geom_xpos.assign(wp.array(np.array(poses), dtype=wp.vec3, device=device))
      wd.geom_xmat.assign(wp.array(np.array(matrices), dtype=wp.mat33, device=device))
      mjw.collision(wm, wd); wp.synchronize()
      count = int(wd.nacon.numpy()[0]); ids = wd.contact.worldid.numpy()[:count]
      pos = wd.contact.pos.numpy()[:count]; dist = wd.contact.dist.numpy()[:count]; normal = wd.contact.frame.numpy()[:count, 0]
      overflow = wd.overflow.numpy()
      for world, world_case in enumerate(actual):
        observed = [{'pos': p.tolist(), 'dist': float(d), 'normal': n.tolist()} for p, d, n in
                    zip(pos[ids == world], dist[ids == world], normal[ids == world])]
        verdict = judge_contacts(fixture, heightfield, world_case, observed)
        row = {'case': case['name'], 'world': world, 'contacts': observed, **verdict,
               'overflow': int(overflow[world]), 'passed': verdict['passed'] and int(overflow[world]) == 0}
        if world == 0:
          row['cpu_contacts_diagnostic_only'] = cpu_contacts
          row['cpu_differential_diagnostic_only'] = compare_contacts(cpu_contacts, observed, tolerance_m=1e-3)
        rows.append(row)
        print(json.dumps({'case': case['name'], 'world': world, 'passed': row['passed'],
                          'depth_error': row.get('minimum_distance_error_m')}), flush=True)
  return {'schema': 'himloco.hfield_surface_capture.v1', 'device': device, 'worlds': worlds,
          'backend': mjw.__file__, 'oracle': 'independent float64 constrained triangle geometry over complete captured surface',
          'tolerance_m': 1e-3, 'normal_tolerance': .01, 'passed': all(r['passed'] for r in rows), 'cases': rows}


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--fixture', type=Path, default=Path(__file__).parent / 'fixtures/mujoco_warp_hfield_sphere_full.json')
  parser.add_argument('--device', default='cuda:0'); parser.add_argument('--worlds', type=int, default=8)
  parser.add_argument('--output', type=Path, required=True)
  args = parser.parse_args()
  from src.mujoco_warp_runtime import configure_runtime, verify_runtime
  configure_runtime()
  result = check_capture(json.loads(args.fixture.read_text()), args.device, args.worlds)
  result['runtime'] = verify_runtime()
  args.output.parent.mkdir(parents=True, exist_ok=True)
  with args.output.open('x') as stream:
    json.dump(result, stream, indent=2, allow_nan=False); stream.write('\n')
  raise SystemExit(0 if result['passed'] else 1)


if __name__ == '__main__':
  main()
