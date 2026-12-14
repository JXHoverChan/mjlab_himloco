"""Exact asset persistence and refusal of corrupt/mismatched caches; CPU only."""
import json

import numpy as np
import pytest
import warp as wp

from src.terrain_asset_cache import HeightfieldAssetCache


def write_asset(tmp_path):
    cache=HeightfieldAssetCache(tmp_path/'cache',constructor='sah',writable=True)
    key=('cpu','sah','a'*64)
    points=np.array([[0,0,0],[1,0,.1],[0,1,0]],np.float32)
    indices=np.array([0,1,2],np.int32)
    with wp.ScopedDevice('cpu'):
        mesh=wp.Mesh(points=wp.array(points,dtype=wp.vec3),indices=wp.array(indices,dtype=wp.int32),bvh_constructor='sah',bvh_leaf_size=2)
        cache[key]=mesh,np.array([.5,.5,.05],np.float32)
    return cache,key,points,indices


def test_cache_roundtrip_preserves_every_vertex_and_index(tmp_path):
    cache,key,points,indices=write_asset(tmp_path)
    cache.release_memory()
    loaded=HeightfieldAssetCache(cache.directory,constructor='sah')
    assert key in loaded
    mesh,half=loaded[key]
    np.testing.assert_array_equal(mesh.points.numpy(),points)
    np.testing.assert_array_equal(mesh.indices.numpy(),indices)
    np.testing.assert_array_equal(half,np.array([.5,.5,.05],np.float32))


def test_cache_refuses_corrupt_resource_instead_of_rebaking(tmp_path):
    cache,key,_,_=write_asset(tmp_path)
    path=cache.directory/key[2]/'indices.npy'
    with path.open('ab') as stream:stream.write(b'corruption')
    cache.release_memory()
    with pytest.raises(ValueError,match='checksum mismatch'):cache[key]


def test_cache_refuses_builder_drift_and_missing_resources(tmp_path):
    cache,key,_,_=write_asset(tmp_path)
    readonly=HeightfieldAssetCache(cache.directory,constructor='sah')
    with pytest.raises(FileNotFoundError):('cpu','sah','b'*64) in readonly
    path=cache.directory/'manifest.json';data=json.loads(path.read_text());data['builder_sha256']='0'*64
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='fingerprint mismatch'):
        HeightfieldAssetCache(cache.directory,constructor='sah')


def test_allow_existing_reopens_valid_cache_populates_new_entries_and_rejects_mismatch(tmp_path):
    cache,key,points,indices=write_asset(tmp_path)
    reopened=HeightfieldAssetCache(
        cache.directory,constructor='sah',leaf_size=2,writable=True,allow_existing=True
    )
    assert key in reopened
    mesh0,half0=reopened[key]
    np.testing.assert_array_equal(mesh0.points.numpy(),points)
    np.testing.assert_array_equal(mesh0.indices.numpy(),indices)
    np.testing.assert_array_equal(half0,np.array([.5,.5,.05],np.float32))

    # Populate a second entry into the existing writable cache
    key2=('cpu','sah','c'*64)
    pts2=np.array([[0,0,0],[2,0,.2],[0,2,0]],np.float32)
    idx2=np.array([0,1,2],np.int32)
    assert key2 not in reopened
    with wp.ScopedDevice('cpu'):
        mesh2=wp.Mesh(points=wp.array(pts2,dtype=wp.vec3),indices=wp.array(idx2,dtype=wp.int32),
                      bvh_constructor='sah',bvh_leaf_size=2)
        reopened[key2]=mesh2,np.array([1.,1.,.1],np.float32)
    reopened.release_memory()
    verified=HeightfieldAssetCache(cache.directory,constructor='sah',leaf_size=2)
    assert key2 in verified
    np.testing.assert_array_equal(verified[key2][0].points.numpy(),pts2)

    with pytest.raises(ValueError,match='fingerprint mismatch'):
        HeightfieldAssetCache(
            cache.directory,constructor='sah',leaf_size=8,writable=True,allow_existing=True
        )
    manifest=cache.directory/'manifest.json'
    data=json.loads(manifest.read_text())
    data['builder_sha256']='0'*64
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='fingerprint mismatch'):
        HeightfieldAssetCache(
            cache.directory,constructor='sah',leaf_size=2,writable=True,allow_existing=True
        )
