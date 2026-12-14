"""Exact, fingerprinted heightfield-mesh assets for bounded verification runs.

Stores the already-authored float32 vertices/int32 indices, not a simplified
mesh. A source/version/content mismatch is an error. No silent stale-cache use,
rebaking on corrupt entries, or replacement of collision/raycast algorithms.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path

import numpy as np


def file_sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()


class HeightfieldAssetCache:
    def __init__(self,directory,*,constructor='cubql',leaf_size=2,writable=False,allow_existing=False):
        from mujoco_warp._src import bvh
        self.directory=Path(directory)
        self.constructor=constructor
        if type(leaf_size) is not int or leaf_size < 1:
            raise ValueError("BVH leaf size must be a positive integer")
        self.leaf_size=leaf_size
        self.writable=writable
        self.memory={}
        expected={'schema':2,'constructor':constructor,'leaf_size':leaf_size,
                  'builder_sha256':file_sha(inspect.getfile(bvh)),
                  'warp_version':importlib.metadata.version('warp-lang')}
        manifest=self.directory/'manifest.json'
        if writable:
            if not allow_existing:
                self.directory.mkdir(parents=True,exist_ok=False)
                manifest.write_text(json.dumps(expected,indent=2)+'\n')
            elif not manifest.exists():
                self.directory.mkdir(parents=True,exist_ok=True)
                tmp_manifest=self.directory/f'.manifest.{os.getpid()}.tmp'
                tmp_manifest.write_text(json.dumps(expected,indent=2)+'\n')
                os.replace(tmp_manifest,manifest)
        if json.loads(manifest.read_text())!=expected:
            raise ValueError('Heightfield asset cache builder/version/constructor fingerprint mismatch')

    def _entry(self,key):
        device,constructor,digest=key
        if constructor!=self.constructor or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError('Invalid heightfield asset identity')
        return self.directory/digest

    def __contains__(self,key):
        if key in self.memory:return True
        present=(self._entry(key)/'entry.json').exists()
        if not present and not self.writable:
            raise FileNotFoundError(f'Validated heightfield resource missing: {key[2]}')
        return present

    def __setitem__(self,key,value):
        self.memory[key]=value
        if not self.writable:return
        entry=self._entry(key)
        entry_meta=entry/'entry.json'
        if entry_meta.exists():return
        entry.mkdir(exist_ok=True)
        mesh,half=value
        values={'points':mesh.points.numpy(),'indices':mesh.indices.numpy(),
                'bounds':np.asarray(half,dtype=np.float32)}
        for name,array in values.items():
            target=entry/f'{name}.npy'
            tmp=entry/f'.{name}.{os.getpid()}.tmp'
            with tmp.open('wb') as stream:
                np.save(stream,array,allow_pickle=False)
            os.replace(tmp,target)
        metadata={'content_sha256':key[2],
                  'files_sha256':{name:file_sha(entry/f'{name}.npy') for name in values}}
        # Publish last atomically. A partial entry is not accepted as a complete cache hit.
        tmp_meta=entry/f'.entry.{os.getpid()}.tmp'
        tmp_meta.write_text(json.dumps(metadata,indent=2)+'\n')
        os.replace(tmp_meta,entry_meta)

    def __getitem__(self,key):
        import warp as wp
        if key in self.memory:return self.memory[key]
        entry=self._entry(key)
        metadata=json.loads((entry/'entry.json').read_text())
        if metadata['content_sha256']!=key[2]:raise ValueError('Heightfield resource identity mismatch')
        values={}
        for name in ('points','indices','bounds'):
            path=entry/f'{name}.npy'
            if file_sha(path)!=metadata['files_sha256'][name]:
                raise ValueError(f'Heightfield cache checksum mismatch: {path}')
            values[name]=np.load(path,mmap_mode='r',allow_pickle=False)
        p,i,b=values['points'],values['indices'],values['bounds']
        if (p.dtype!=np.float32 or p.ndim!=2 or p.shape[1]!=3 or
                i.dtype!=np.int32 or i.ndim!=1 or i.size%3 or b.dtype!=np.float32 or b.shape!=(3,)):
            raise ValueError('Invalid exact heightfield mesh layout')
        with wp.ScopedDevice(key[0]):
            mesh=wp.Mesh(points=wp.array(p,dtype=wp.vec3),indices=wp.array(i,dtype=wp.int32),
                         bvh_constructor=self.constructor,bvh_leaf_size=self.leaf_size)
        self.memory[key]=mesh,np.asarray(b).copy()
        return self.memory[key]

    def release_memory(self):
        """Keep the immutable disk entries; contexts own their active GPU meshes."""
        self.memory.clear()
