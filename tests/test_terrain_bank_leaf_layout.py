"""BVH leaf grouping changes the index, never terrain triangles or ray hits."""
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import warp as wp

from src.terrain_bank import heightfield_resource_key, preload_heightfield_assets
from src.terrain_asset_cache import HeightfieldAssetCache
from src.terrain_ray_probe import cast


def field_model():
    spec = mujoco.MjSpec()
    values = np.random.default_rng(7).uniform(0, 1, (17, 19)).astype(np.float32)
    field = spec.add_hfield(name='surface', nrow=17, ncol=19, size=[2., 3., .4, .1],
                           userdata=values.ravel().tolist())
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname=field.name)
    return spec.compile()


def context(model):
    return SimpleNamespace(hfield_registry={}, hfield_bvh_id=wp.zeros(model.nhfield, dtype=wp.uint64),
                           hfield_bounds_size=wp.zeros(model.nhfield, dtype=wp.vec3))




def test_different_leaf_layouts_do_not_alias_and_keep_identical_geometry():
    model = field_model()
    with wp.ScopedDevice('cpu'):
        assert heightfield_resource_key(model, 0, 'cpu', 'sah', leaf_size=2) != heightfield_resource_key(
            model, 0, 'cpu', 'sah', leaf_size=8)
        a, b, pool = context(model), context(model), {}
        preload_heightfield_assets(model, a, constructor='sah', leaf_size=2, shared_assets=pool)
        preload_heightfield_assets(model, b, constructor='sah', leaf_size=8, shared_assets=pool)
        first, second = (ctx.hfield_registry[int(ctx.hfield_bvh_id.numpy()[0])] for ctx in (a, b))
        assert first.id != second.id
        np.testing.assert_array_equal(first.points.numpy(), second.points.numpy())
        np.testing.assert_array_equal(first.indices.numpy(), second.indices.numpy())
        np.testing.assert_array_equal(a.hfield_bounds_size.numpy(), b.hfield_bounds_size.numpy())
        xy = np.random.default_rng(9).uniform([-2.1, -3.1], [2.1, 3.1], (400, 2))
        points = wp.array(np.column_stack([xy, np.full(len(xy), 10.)]), dtype=wp.vec3)
        results = []
        for mesh in (first, second):
            distances = wp.zeros(len(xy), dtype=float)
            normals = wp.zeros(len(xy), dtype=wp.vec3)
            wp.launch(cast, dim=len(xy), inputs=[mesh.id, points, distances, normals])
            results.append((distances.numpy(), normals.numpy()))
        np.testing.assert_array_equal(results[0][0], results[1][0])
        np.testing.assert_array_equal(results[0][1], results[1][1])
        pointer = a.hfield_bvh_id.ptr
        preload_heightfield_assets(model, a, constructor='sah', leaf_size=8, shared_assets=pool)
        assert a.hfield_bvh_id.ptr == pointer
        assert int(a.hfield_bvh_id.numpy()[0]) == second.id
        assert set(a.hfield_registry) == {second.id}


def test_leaf_layout_cache_roundtrip_and_context_pointer_stability(tmp_path):
    model = field_model()
    with wp.ScopedDevice('cpu'):
        cache = HeightfieldAssetCache(tmp_path/'mesh', constructor='sah', leaf_size=8, writable=True)
        a = context(model)
        preload_heightfield_assets(model, a, constructor='sah', leaf_size=8, shared_assets=cache)
        original_id = int(a.hfield_bvh_id.numpy()[0])
        pointer = a.hfield_bvh_id.ptr
        preload_heightfield_assets(model, a, constructor='sah', leaf_size=8, shared_assets=cache)
        assert a.hfield_bvh_id.ptr == pointer
        assert int(a.hfield_bvh_id.numpy()[0]) == original_id
        cache.release_memory()
        restored = HeightfieldAssetCache(cache.directory, constructor='sah', leaf_size=8)
        b = context(model)
        preload_heightfield_assets(model, b, constructor='sah', leaf_size=8, shared_assets=restored)
        np.testing.assert_array_equal(a.hfield_registry[original_id].indices.numpy(),
            b.hfield_registry[int(b.hfield_bvh_id.numpy()[0])].indices.numpy())
        with pytest.raises(ValueError, match='fingerprint mismatch'):
            HeightfieldAssetCache(cache.directory, constructor='sah', leaf_size=2)
        with pytest.raises(ValueError, match='leaf'):
            preload_heightfield_assets(model, b, constructor='sah', leaf_size=2, shared_assets=restored)
