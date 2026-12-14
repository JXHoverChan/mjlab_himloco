"""Admit exact native heightfield triangles with a denser BVH leaf layout.

This measures index memory and verifies ray distance, normal and miss identity.
It never changes collision geometry, physics, policy inputs or learning state.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import time

from src.experiment_control.server_runtime import require_server_workspace, require_supervised_job
from src.mujoco_warp_runtime import configure_runtime

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, required=True)
    args = p.parse_args()
    plan = json.loads(args.plan.read_bytes())
    require_server_workspace(ROOT)
    require_supervised_job(plan['ledger'], 'terrain_bvh_layout_probe', root=ROOT,
        required_files=['scripts/probe_terrain_bvh_layout.py', 'src/terrain_bank.py'])
    configure_runtime()
    import mujoco
    import numpy as np
    import torch
    import warp as wp
    from mujoco_warp._src.bvh import build_hfield_bvh
    from scripts.run_lp_acrl_cycle import sha, write_json, validate_runtime_provenance
    from src.mujoco_warp_runtime import write_runtime_provenance
    from src.terrain_ray_probe import cast
    output = Path(plan['output'])/'bvh_probe'
    output.mkdir()
    runtime = write_runtime_provenance(output/'runtime.json', role='exact_terrain_bvh_leaf_layout_admission')
    validate_runtime_provenance(runtime)
    if sha(plan['terrain_inventory_model']) != plan['immutable'][plan['terrain_inventory_model']]:
        raise ValueError('Terrain inventory model identity differs')
    model = mujoco.MjModel.from_binary_path(plan['terrain_inventory_model'])
    # Predeclared high rough-slope resource from the same complete-v1 terrain.
    hid = 38
    if model.nhfield != 60 or tuple((model.hfield_nrow[hid], model.hfield_ncol[hid])) != (1280, 1280):
        raise ValueError('Unexpected real terrain catalogue for BVH resource admission')
    with wp.ScopedDevice('cuda:0'):
        wp.synchronize()
        base = wp.get_mempool_used_mem_current('cuda:0')
        original, bounds = build_hfield_bvh(model, hid, constructor='cubql', leaf_size=2)
        wp.synchronize()
        first_used = wp.get_mempool_used_mem_current('cuda:0')
        dense = wp.Mesh(points=original.points, indices=original.indices,
                        bvh_constructor='cubql', bvh_leaf_size=8)
        wp.synchronize()
        dense_index_bytes = wp.get_mempool_used_mem_current('cuda:0') - first_used
        # Compare the index increments using shared, identical point/index buffers.
        another_original = wp.Mesh(points=original.points, indices=original.indices,
                                   bvh_constructor='cubql', bvh_leaf_size=2)
        wp.synchronize()
        original_index_bytes = wp.get_mempool_used_mem_current('cuda:0') - first_used - dense_index_bytes
        if dense_index_bytes <= 0 or original_index_bytes <= dense_index_bytes:
            raise RuntimeError('The denser layout did not demonstrate lower live GPU index memory')
        vertices, indices = original.points.numpy(), original.indices.numpy()
        np.testing.assert_array_equal(vertices, dense.points.numpy())
        np.testing.assert_array_equal(indices, dense.indices.numpy())
        rng = np.random.default_rng(142)
        xy = rng.uniform([-64.1, -64.1], [64.1, 64.1], (65536, 2))
        origins = np.column_stack([xy, np.full(len(xy), float(vertices[:, 2].max()) + 10.)]).astype(np.float32)
        points = wp.array(origins, dtype=wp.vec3)
        results, timings = [], []
        for mesh in (original, dense):
            distances = wp.empty(len(xy), dtype=float)
            normals = wp.empty(len(xy), dtype=wp.vec3)
            wp.launch(cast, dim=len(xy), inputs=[mesh.id, points, distances, normals])
            wp.synchronize()
            start = time.perf_counter()
            for _ in range(10):
                wp.launch(cast, dim=len(xy), inputs=[mesh.id, points, distances, normals])
            wp.synchronize()
            timings.append((time.perf_counter() - start)/10)
            results.append((distances.numpy(), normals.numpy()))
        np.testing.assert_array_equal(results[0][0], results[1][0])
        np.testing.assert_array_equal(results[0][1], results[1][1])
        write_json(output/'result.json', dict(status='passed', resource_id=hid,
            leaf_sizes=[2, 8], rays=len(xy), unchanged_vertices_sha256=hashlib.sha256(vertices.tobytes()).hexdigest(),
            unchanged_indices_sha256=hashlib.sha256(indices.tobytes()).hexdigest(),
            original_index_bytes=original_index_bytes, dense_index_bytes=dense_index_bytes,
            index_memory_relative_reduction=1-dense_index_bytes/original_index_bytes,
            native_field_total_bytes=first_used-base, ray_seconds=timings,
            distances_bitwise_equal=True, normals_bitwise_equal=True,
            model_sha256=sha(plan['terrain_inventory_model']), no_learning_updates=True))
    print('Exact terrain geometry and 65536 GPU ray outputs preserved; live index memory reduced.', flush=True)


if __name__ == '__main__':
    main()
