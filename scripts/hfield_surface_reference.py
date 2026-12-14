"""Independent float64 geometry oracle for the captured sphere/heightfield case.

This module uses a constrained quadratic closest-point problem, not the Warp
collision implementation. A vertical intersection supplies an upper bound on
nearest-surface distance; that bound determines the queried cells exactly. No
fixed neighbourhood, physics solver, or modified collision output is used.
"""
from __future__ import annotations

import numpy as np


def closest_triangle(point, a, b, c):
  """Minimise squared distance over a triangle via its interior and three edges."""
  edges = np.stack([b - a, c - a], axis=1)
  uv = np.linalg.solve(edges.T @ edges, edges.T @ (point - a))
  candidates = []
  if uv.min() >= 0 and uv.sum() <= 1:
    candidates.append(a + edges @ uv)
  for start, end in ((a, b), (b, c), (c, a)):
    edge = end - start
    t = np.clip(np.dot(point - start, edge) / np.dot(edge, edge), 0., 1.)
    candidates.append(start + t * edge)
  return min(candidates, key=lambda q: np.dot(q - point, q - point))


def height_at_xy(data, size, xy):
  """Exact piecewise-affine height, using MuJoCo's lower-left/upper-right diagonal."""
  nr, nc = data.shape
  sx, sy, sz, _ = size
  col = (xy[0] + sx) * (nc - 1) / (2 * sx)
  row = (xy[1] + sy) * (nr - 1) / (2 * sy)
  if not (0 <= col <= nc - 1 and 0 <= row <= nr - 1):
    raise ValueError('Surface reference requires XY inside the heightfield')
  c, r = min(int(np.floor(col)), nc - 2), min(int(np.floor(row)), nr - 2)
  x, y = col - c, row - r
  ll, ul, ur, lr = (float(data[r, c]), float(data[r + 1, c]),
                    float(data[r + 1, c + 1]), float(data[r, c + 1]))
  height = ll + (ul - ll) * y + (ur - ul) * x if y >= x else ll + (lr - ll) * x + (ur - lr) * y
  return height * sz


def sphere_surface_reference(fixture, data, case):
  """Signed sphere separation from the true top surface; excludes internal prisms.

  For these captured poses, the top-surface nearest-point definition is the
  independent geometric reference. This is not a general oracle for all convex
  shapes, nor for side/base contacts outside a heightfield's XY domain.
  """
  nr, nc = data.shape
  sx, sy, sz, _ = fixture['hfield_size']
  dx, dy = 2 * sx / (nc - 1), 2 * sy / (nr - 1)
  rotation = np.asarray(case['hfield_matrix'], dtype=np.float64)
  shift = np.asarray(case['hfield_pos'], dtype=np.float64)
  point = rotation.T @ (np.asarray(case['sphere_pos'], dtype=np.float64) - shift)
  height = height_at_xy(data, fixture['hfield_size'], point[:2])
  bound = abs(point[2] - height)
  # The vertical hit is a feasible surface point. Every closer point must lie
  # within this horizontal distance; outward rounding includes shared edges.
  c0 = max(0, int(np.floor(np.nextafter((point[0] - bound + sx) / dx, -np.inf))))
  c1 = min(nc - 2, int(np.floor(np.nextafter((point[0] + bound + sx) / dx, np.inf))))
  r0 = max(0, int(np.floor(np.nextafter((point[1] - bound + sy) / dy, -np.inf))))
  r1 = min(nr - 2, int(np.floor(np.nextafter((point[1] + bound + sy) / dy, np.inf))))

  def vertex(r, c):
    return np.array([dx * c - sx, dy * r - sy, float(data[r, c]) * sz])

  best = None
  for r in range(r0, r1 + 1):
    for c in range(c0, c1 + 1):
      ll, ul, ur, lr = vertex(r, c), vertex(r + 1, c), vertex(r + 1, c + 1), vertex(r, c + 1)
      for a, b, c_vertex in ((ll, ul, ur), (ll, ur, lr)):
        q = closest_triangle(point, a, b, c_vertex)
        squared = float(np.dot(q - point, q - point))
        if best is None or squared < best[0]:
          best = (squared, q, np.cross(b - a, c_vertex - a))
  if best is None:
    raise ValueError('No surface triangles inside the proven distance bound')
  squared, q, face_normal = best
  distance = np.sqrt(squared)
  sign = 1. if point[2] >= height else -1.
  if distance > 0:
    normal = (point - q) / (sign * distance)
  else:
    normal = face_normal / np.linalg.norm(face_normal)
    if normal[2] < 0:
      normal = -normal
  normal_world = rotation @ normal
  sphere_point = np.asarray(case['sphere_pos']) - case['sphere_radius'] * normal_world
  q_world = shift + rotation @ q
  return {'sphere_signed_distance': float(sign * distance - case['sphere_radius']),
          'signed_center_distance': float(sign * distance), 'center_height': float(height),
          'center_above': sign > 0, 'closest_point_local': q.tolist(),
          'normal_world': normal_world.tolist(), 'contact_midpoint_world': ((q_world + sphere_point) / 2).tolist(),
          'vertical_distance_bound_m': float(bound),
          'searched_rows': [r0, r1], 'searched_cols': [c0, c1]}
