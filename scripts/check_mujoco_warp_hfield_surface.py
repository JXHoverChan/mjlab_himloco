#!/usr/bin/env python3
"""Analytical heightfield regression; no learning, integration, or CPU oracle.

A plane gives exact signed depth and outward normal for all supported convex
primitive shapes. Physical margins change contact inclusion, not actual depth.
Whole-scene rigid transformations must preserve these geometric quantities.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

SHAPES = {
  'sphere': ('type="sphere" size=".08"', .08),
  'box': ('type="box" size=".1 .1 .05"', .05),
  'mesh': ('type="mesh" mesh="box"', .05),
  'capsule': ('type="capsule" size=".05 .1" euler="90 0 0"', .05),
  'ellipsoid': ('type="ellipsoid" size=".1 .08 .05"', .05),
  'cylinder': ('type="cylinder" size=".1 .05"', .05),
}


def case_specs() -> list[dict]:
  cases = []
  for name, (geom, extent) in SHAPES.items():
    for label, center, shift, grid in [
      ('deep', -.08, [0., 0., 0.], 16),
      ('shallow', extent - .002, [0., 0., 0.], 16),
      ('translated', -.08, [-227., -32., 4.], 16),
    ]:
      cases.append({'name': name + '_' + label, 'geom': geom,
                    'extent': extent, 'center_z': center, 'shift': shift,
                    'grid': grid, 'size_xy': 1., 'local_xy': [.013, .021],
                    'expected_depth': center - extent, 'margin': 0.})
    cases.append({'name': name + '_margin', 'geom': geom,
                  'extent': extent, 'center_z': extent + .001, 'shift': [0., 0., 0.],
                  'grid': 16, 'size_xy': 1., 'local_xy': [.013, .021],
                  'expected_depth': .001, 'margin': .005})
  for label, center in [('deep', -.08), ('shallow', .078)]:
    cases.append({'name': 'sphere_size128_' + label, 'geom': SHAPES['sphere'][0],
                  'extent': .08, 'center_z': center, 'shift': [-192., 0., 0.],
                  'grid': 1280, 'size_xy': 64., 'local_xy': [-35.41943359375, -32.1893081665],
                  'expected_depth': center - .08, 'margin': 0.})
  # Keep all original 26 cases unchanged, and test rotational covariance plus
  # non-horizontal sampled height data for every primitive (not only spheres).
  for name, (geom, extent) in SHAPES.items():
    for label, slope in [('rotated', [0., 0.]), ('sloped_data_rotated', [.2, .15])]:
      cases.append({'name': name + '_' + label, 'geom': geom, 'extent': extent,
                    'center_z': -.08, 'shift': [-227., -32., 4.], 'grid': 16,
                    'size_xy': 1., 'local_xy': [.013, .021], 'expected_depth': -.08 - extent,
                    'margin': 0., 'slope': slope, 'scene_angle': .7})
  return cases


def run_suite(device: str) -> dict:
  import mujoco
  import mujoco_warp as mjw
  import numpy as np
  import warp as wp

  rows = []
  vertices = ' '.join(f'{x} {y} {z}' for x in (-.1, .1) for y in (-.1, .1) for z in (-.05, .05))
  with wp.ScopedDevice(device):
    for case in case_specs():
      shift = np.asarray(case['shift'])
      slope = np.asarray(case.get('slope', [0., 0.]))
      normal = np.array([-slope[0], -slope[1], 1.]); normal /= np.linalg.norm(normal)
      align_quat = np.array([1. + normal[2], -normal[1], normal[0], 0.])
      align_quat /= np.linalg.norm(align_quat)
      axis = np.array([.3, .4, .5]); axis /= np.linalg.norm(axis)
      angle = case.get('scene_angle', 0.)
      scene_quat = np.r_[np.cos(angle / 2), np.sin(angle / 2) * axis]
      scene_matrix = np.empty(9); mujoco.mju_quat2Mat(scene_matrix, scene_quat)
      scene_matrix = scene_matrix.reshape(3, 3)
      body_quat = np.empty(4); mujoco.mju_mulQuat(body_quat, scene_quat, align_quat)
      base = .5 if np.any(slope) else 0.
      height_z = 1. if np.any(slope) else .05
      center = base + np.dot(slope, case['local_xy']) + case['center_z'] / normal[2]
      pos = shift + scene_matrix @ [*case['local_xy'], center]
      expected_normal = scene_matrix @ normal
      s = lambda v: ' '.join(map(str, v))
      model = mujoco.MjModel.from_xml_string(f'''<mujoco>
        <asset><hfield name="flat" nrow="{case['grid']}" ncol="{case['grid']}"
          size="{case['size_xy']} {case['size_xy']} {height_z} .1"/>
          <mesh name="box" vertex="{vertices}"/></asset>
        <worldbody><geom type="hfield" hfield="flat" pos="{s(shift)}" quat="{s(scene_quat)}" margin="{case['margin']}"/>
          <body pos="{s(pos)}" quat="{s(body_quat)}"><freejoint/><geom {case['geom']} margin="{case['margin']}"/></body>
        </worldbody></mujoco>''')
      if np.any(slope):
        axis_values = np.linspace(-case['size_xy'], case['size_xy'], case['grid'])
        xx, yy = np.meshgrid(axis_values, axis_values)
        model.hfield_data[:] = (base + slope[0] * xx + slope[1] * yy).ravel()
      cpu = mujoco.MjData(model); mujoco.mj_forward(model, cpu)
      wm = mjw.put_model(model)
      wd = mjw.make_data(model, nworld=1, nconmax=128, nccdmax=128, njmax=256)
      wd.geom_xpos.assign(wp.array(cpu.geom_xpos.astype(np.float32)[None], dtype=wp.vec3, device=device))
      wd.geom_xmat.assign(wp.array(cpu.geom_xmat.astype(np.float32).reshape(1, model.ngeom, 3, 3), dtype=wp.mat33, device=device))
      mjw.collision(wm, wd); wp.synchronize()
      n = int(wd.nacon.numpy()[0]); distances = wd.contact.dist.numpy()[:n]; frames = wd.contact.frame.numpy()[:n]
      min_dist = float(distances.min()) if n else None
      normal = frames[int(np.argmin(distances)), 0] if n else np.full(3, np.nan)
      depth_error = abs(min_dist - case['expected_depth']) if n else None
      normal_error = float(np.linalg.norm(normal - expected_normal))
      overflow = int(wd.overflow.numpy()[0])
      passed = bool(n and np.isfinite(distances).all() and depth_error <= 1e-4 and normal_error <= 1e-3 and overflow == 0)
      row = {'case': case, 'contacts': n, 'minimum_distance_m': min_dist,
             'depth_error_m': depth_error, 'deepest_normal': normal.tolist(),
             'expected_normal': expected_normal.tolist(), 'normal_error': normal_error, 'overflow': overflow, 'passed': passed}
      rows.append(row)
      print(json.dumps({'case': case['name'], 'passed': passed, 'depth_error_m': depth_error, 'normal_error': normal_error}), flush=True)
  return {'schema': 'himloco.hfield_surface_analytical.v1', 'device': device,
          'backend': mjw.__file__, 'oracle': 'exact signed distance and outward normal to a plane, including sampled slopes and full-scene rigid rotations',
          'depth_tolerance_m': 1e-4, 'normal_tolerance': 1e-3,
          'passed': all(r['passed'] for r in rows), 'cases': rows}


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--device', default='cuda:0')
  parser.add_argument('--output', type=Path, required=True)
  args = parser.parse_args()
  from src.mujoco_warp_runtime import configure_runtime, verify_runtime
  configure_runtime()
  result = run_suite(args.device)
  result['runtime'] = verify_runtime()
  args.output.parent.mkdir(parents=True, exist_ok=True)
  with args.output.open('x') as stream:
    json.dump(result, stream, indent=2); stream.write('\n')
  print('ANALYTICAL_SUITE_PASSED', result['passed'])
  raise SystemExit(0 if result['passed'] else 1)


if __name__ == '__main__':
  main()
