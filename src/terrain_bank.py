"""Shared terrain topology with episode-scoped per-world geometry parameters.

No geometry simplification: all difficulty resources are authored by the original
terrain functions. Only redundant physical instances are removed. Asset arrays
remain shared; each world's heightfield slot selects its original asset ID.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib

import mujoco
import numpy as np

from mjlab.managers.event_manager import requires_model_fields
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput

# Keep compiled derived quantities with the authored geometry. Updating only size
# or pos leaves collision and ray bounds stale. geom_type/contact roles are shared.
BANK_FIELDS = ("geom_pos", "geom_quat", "geom_size", "geom_aabb", "geom_rbound",
               "geom_dataid", "geom_matid", "geom_rgba")
STATIC_FIELDS = ("geom_type", "geom_contype", "geom_conaffinity", "geom_condim",
                 "geom_priority", "geom_friction", "geom_margin", "geom_gap",
                 "geom_solref", "geom_solimp", "geom_solmix")


@requires_model_fields(*BANK_FIELDS)
def validate_task_terrain_storage(env, env_ids):
    """Declare and validate the terrain bank's per-world storage requirements.

    The event manager allocates these fields together with all other per-world
    model fields before the curriculum binds to them. This event never writes
    geometry or advances a random generator.
    """
    del env_ids
    missing = set(BANK_FIELDS) - env.sim.expanded_fields
    if missing:
        raise RuntimeError(f"Terrain bank model fields were not allocated: {sorted(missing)}")


@dataclass(kw_only=True)
class BankTerrainCfg(SubTerrainCfg):
    source: SubTerrainCfg
    levels: int
    key: str
    difficulty_range: tuple[float, float] = (0., 1.)
    color_scheme: str = "height"

    def function(self, difficulty, spec, rng):
        if difficulty != self.difficulty_range[0]:
            raise ValueError("A terrain bank has one physical row; difficulty is selected per world")
        if self.levels < 2 or self.source.flat_patch_sampling is not None:
            raise ValueError("Terrain bank requires >=2 levels and no flat-patch sampler")
        if self.color_scheme not in ("height", "none"):
            raise ValueError("Bank requires deterministic height/none coloring; generator-level random recoloring changes resource RNG")
        source = deepcopy(self.source)
        source.size = self.size
        reference = mujoco.MjSpec()
        reference.worldbody.add_body(name="terrain")
        outputs = []
        for level in range(self.levels):
            t = level / (self.levels - 1)
            lo, hi = self.difficulty_range
            output = source.function(lo + (hi - lo) * t, reference, rng)
            for slot, item in enumerate(output.geometries):
                if item.geom is None:
                    raise ValueError("Bank resources must contain physical geometry")
                item.geom.name = f"level{level}_slot{slot}"
                item.geom.mass = 0
                if item.geom.material is not None:
                    if self.color_scheme == "height" and item.color is not None:
                        item.geom.rgba[:] = item.color
                    elif self.color_scheme == "none":
                        item.geom.rgba[:] = (.5, .5, .5, 1.)
            outputs.append(output)
        # Native heightfield generators use UUID asset names. Names participate
        # in raw MJB bytes and name lookup tables, despite identical geometry.
        # Author stable resource IDs only AFTER every source callback finished;
        # preserve creation order and update all aliases without touching data.
        asset_groups = {
            "hfield": list(reference.hfields),
            "texture": list(reference.textures),
            "material": list(reference.materials),
        }
        renames = {}
        for kind, assets in asset_groups.items():
            old_names = [asset.name for asset in assets]
            if any(not name for name in old_names) or len(set(old_names)) != len(old_names):
                raise ValueError(f"Bank {kind} assets require distinct authored names")
            renames[kind] = {
                name: f"{kind}_resource_{i}" for i, name in enumerate(old_names)
            }
        for geom in reference.geoms:
            if geom.hfieldname in renames["hfield"]:
                geom.hfieldname = renames["hfield"][geom.hfieldname]
            if geom.material in renames["material"]:
                geom.material = renames["material"][geom.material]
        for material in asset_groups["material"]:
            # A material may reference more than just its RGB texture role.
            for role, name in enumerate(material.textures):
                if name in renames["texture"]:
                    material.textures[role] = renames["texture"][name]
        for kind, assets in asset_groups.items():
            for asset in assets:
                asset.name = renames[kind][asset.name]
        count = len(outputs[0].geometries)
        if any(len(o.geometries) != count for o in outputs):
            raise ValueError("Terrain difficulties must have identical geometry slot topology")
        model = reference.compile()
        ids = np.array([[model.geom(f"level{l}_slot{s}").id for s in range(count)]
                        for l in range(self.levels)])
        for name in STATIC_FIELDS:
            values = getattr(model, name)[ids]
            if not np.array_equal(values, np.broadcast_to(values[:1], values.shape)):
                raise ValueError(f"Difficulty changes non-batched contact structure: {name}")
        fields = {name: getattr(model, name)[ids].copy() for name in BANK_FIELDS}
        asset_names = {}
        for name, kind in (("geom_dataid", "hfield"), ("geom_matid", "mat")):
            values = fields[name]
            names = []
            for row in values:
                names.append([None if i < 0 else getattr(model, kind)(int(i)).name for i in row])
            asset_names[name] = names
        # The original functions in this module support primitives and hfields,
        # not meshes with different data-ID namespaces.
        if np.any((model.geom_type[ids] != mujoco.mjtGeom.mjGEOM_BOX) &
                  (model.geom_type[ids] != mujoco.mjtGeom.mjGEOM_HFIELD)):
            raise ValueError("Terrain bank currently supports exact box and heightfield slots")
        fingerprint = hashlib.sha256()
        for name in (*BANK_FIELDS, *STATIC_FIELDS, "hfield_data", "hfield_size"):
            value = getattr(model, name)
            fingerprint.update(name.encode())
            fingerprint.update(np.ascontiguousarray(value).tobytes())
        self._payload = {"fields": fields, "assets": asset_names,
                         "origins": np.stack([o.origin for o in outputs]),
                         "content_sha256": fingerprint.hexdigest()}
        # Preserve all heightfield/material/texture assets, but only one physical
        # geometry slot per type. Delete before attaching (MjSpec forbids later deletion).
        for output in outputs[1:]:
            for item in output.geometries:
                reference.delete(item.geom)
        prefix = f"terrain_bank_{self.key}/"
        spec.attach(reference, prefix=prefix, frame=spec.body("terrain").add_frame())
        # Collapse the attached fixed body into a frame. Contacts must retain
        # the original common terrain body ID (sensors match that exact body).
        spec.body(f"{prefix}terrain").to_frame()
        result = []
        for s, item in enumerate(outputs[0].geometries):
            geom = spec.geom(f"{prefix}level0_slot{s}")
            result.append(TerrainGeometry(geom=geom, color=item.color))
        return TerrainOutput(origin=outputs[0].origin.copy(), geometries=result)


@dataclass
class BankTables:
    geom_ids: np.ndarray
    fields: dict[str, np.ndarray]
    origins: np.ndarray
    content_sha256: str

    def apply_cpu(self, model, level):
        """CPU inspection/replay seam; does not integrate or reset a simulation."""
        for name, values in self.fields.items():
            target = getattr(model, name)
            target[self.geom_ids] = values[level].reshape(target[self.geom_ids].shape)


def build_bank_tables(model, generator, template_origins):
    """Bind authored resources to final compiled IDs (which include robot/assets)."""
    sources = list(generator.sub_terrains.values())
    if not sources or not all(isinstance(s, BankTerrainCfg) for s in sources):
        raise ValueError("Expected only bank terrain sources")
    levels = sources[0].levels
    if any(s.levels != levels for s in sources):
        raise ValueError("Bank sources disagree on difficulty count")
    all_ids, all_fields, origins = [], {n: [] for n in BANK_FIELDS}, []
    fingerprint = hashlib.sha256()
    for typ, source in enumerate(sources):
        payload = source._payload
        fields = {n: v.copy() for n, v in payload['fields'].items()}
        prefix = f"terrain_bank_{source.key}/"
        ids = np.array([model.geom(f"{prefix}level0_slot{s}").id
                        for s in range(fields['geom_pos'].shape[1])])
        offset = model.geom_pos[ids] - fields['geom_pos'][0]
        if not np.allclose(offset, offset[:1], rtol=0, atol=1e-12):
            raise ValueError("A bank type must be placed by a single rigid translation")
        fields['geom_pos'] += offset[None]
        for name, kind in (("geom_dataid", "hfield"), ("geom_matid", "mat")):
            fields[name] = np.array([[(-1 if asset is None else
                    getattr(model, kind)(prefix + asset).id) for asset in row]
                    for row in payload['assets'][name]], dtype=np.int32)
        all_ids.append(ids)
        for name in BANK_FIELDS:
            all_fields[name].append(fields[name])
        origins.append(payload['origins'] + offset[0])
        fingerprint.update(source.key.encode())
        fingerprint.update(payload['content_sha256'].encode())
    return BankTables(np.concatenate(all_ids),
                      {n: np.concatenate(v, axis=1) for n, v in all_fields.items()},
                      np.stack(origins, axis=1), fingerprint.hexdigest())


def static_geometry_transforms(model, tables):
    """Native kinematic transform for fixed terrain, cached once per resource.

    Warp deliberately never updates world-welded geom transforms in forward().
    Updating those derived data arrays at terrain activation is therefore part
    of authoring a different static scene, not a per-physics-step correction.
    """
    ids = tables.geom_ids
    bodies = model.geom_bodyid[ids]
    if np.any(model.body_weldid[bodies] != 0):
        raise ValueError("Terrain resources must be attached to the fixed world")
    if np.any(model.body_mocapid[model.body_rootid[bodies]] >= 0):
        raise ValueError("Terrain resources cannot be descendants of mocap bodies")
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    rotations = data.xmat[bodies].reshape(-1, 3, 3)
    pos = np.einsum('gij,lgj->lgi', rotations, tables.fields['geom_pos']) + data.xpos[bodies]
    local_rotations = np.empty((*tables.fields['geom_quat'].shape[:2], 3, 3))
    for level, row in enumerate(tables.fields['geom_quat']):
        for slot, quat in enumerate(row):
            mujoco.mju_quat2Mat(local_rotations[level, slot].reshape(9), quat)
    return {'geom_xpos': pos, 'geom_xmat': rotations[None] @ local_rotations}


def heightfield_resource_key(model, hid, device, constructor, *, leaf_size=2):
    """Identity of native geometry AND its BVH layout, independent of asset name."""
    if type(leaf_size) is not int or leaf_size < 1:
        raise ValueError("BVH leaf size must be a positive integer")
    nr,nc=int(model.hfield_nrow[hid]),int(model.hfield_ncol[hid])
    adr=int(model.hfield_adr[hid])
    digest=hashlib.sha256()
    for value in (np.array([nr,nc,leaf_size],dtype=np.int64),model.hfield_size[hid],
                  model.hfield_data[adr:adr+nr*nc]):
        digest.update(np.ascontiguousarray(value).tobytes())
    return str(device),constructor,digest.hexdigest()


def preload_heightfield_assets(model, context, *, constructor="cubql", leaf_size=2, shared_assets=None):
    """Initialize every selectable BVH, optionally sharing identical resources.

    Sharing is exact content-addressed asset interning, not geometry merging or
    an alternate intersection algorithm. Context registries own mesh lifetimes.
    Arrays are updated in place, preserving CUDA-graph pointers. Use the same
    constructor as the pinned render-context authoring path. Larger leaves retain
    every original vertex/triangle while grouping more triangles per BVH leaf.
    """
    from mujoco_warp._src.bvh import build_hfield_bvh
    pool={} if shared_assets is None else shared_assets
    if type(leaf_size) is not int or leaf_size < 1:
        raise ValueError("BVH leaf size must be a positive integer")
    if getattr(pool, "leaf_size", leaf_size) != leaf_size:
        raise ValueError("Heightfield cache leaf layout differs from requested BVH leaf size")
    authored_keys = getattr(context, "_preloaded_heightfield_keys", None)
    keys = {}
    ids=context.hfield_bvh_id.numpy()
    bounds=context.hfield_bounds_size.numpy()
    for hid in range(model.nhfield):
        key=heightfield_resource_key(model,hid,context.hfield_bvh_id.device,constructor,leaf_size=leaf_size)
        keys[hid] = key
        if key in pool:
            mesh,half=pool[key]
        elif ids[hid]!=0 and ((authored_keys is None and leaf_size == 2) or
                              (authored_keys is not None and authored_keys.get(hid) == key)):
            mesh=context.hfield_registry[int(ids[hid])]
            half=bounds[hid].copy()
            pool[key]=mesh,half
        else:
            mesh,half=build_hfield_bvh(model,hid,constructor=constructor,leaf_size=leaf_size)
            half=np.asarray(half).copy()
            pool[key]=mesh,half
        context.hfield_registry[mesh.id]=mesh
        ids[hid]=mesh.id
        bounds[hid]=half
    context.hfield_bvh_id.assign(ids)
    context.hfield_bounds_size.assign(bounds)
    context._preloaded_heightfield_keys = keys
    # Graphs retain the same ID-array pointer. Only meshes no longer selected
    # anywhere in that array can be released from this context registry.
    selected = {int(i) for i in ids}
    for mesh_id in set(context.hfield_registry) - selected:
        del context.hfield_registry[mesh_id]


class TaskTerrainBank:
    """The single runtime interface: activate episode terrain and expose provenance."""
    def __init__(self, env, *, ray_bvh_leaf_size=2):
        import torch
        self.env = env
        self.ray_bvh_leaf_size = ray_bvh_leaf_size
        terrain, sim = env.scene.terrain, env.sim
        # Do not allocate late: it rebuilds the already prepared sensor context
        # and recaptures graphs. Missing declared storage is a configuration bug.
        validate_task_terrain_storage(env, None)
        cfg = terrain.cfg.terrain_generator
        tables = build_bank_tables(sim.mj_model, cfg, terrain.terrain_origins.cpu().numpy())
        self.cpu_tables = tables
        self.content_sha256 = tables.content_sha256
        self.geom_ids = torch.as_tensor(tables.geom_ids, device=env.device, dtype=torch.long)
        import warp as wp
        with wp.ScopedDevice(sim.wp_device):
            if sim._sensor_context is not None:
                preload_heightfield_assets(sim.mj_model, sim._sensor_context.render_context,
                    leaf_size=ray_bvh_leaf_size, shared_assets=getattr(env,"shared_terrain_assets",None))
                if getattr(sim.wp_device, "is_cuda", False) and wp.is_mempool_enabled(sim.wp_device):
                    # Reclaim temporary BVH construction scratch buffers held by Warp's mempool.
                    prev_thresh = wp.get_mempool_release_threshold(sim.wp_device)
                    try:
                        wp.set_mempool_release_threshold(sim.wp_device, 0)
                        _trim = wp.zeros(1, dtype=wp.int32, device=sim.wp_device)
                        del _trim
                        wp.synchronize_device(sim.wp_device)
                    finally:
                        wp.set_mempool_release_threshold(sim.wp_device, prev_thresh)
        self._stream = (wp.stream_to_torch(wp.get_stream(sim.wp_device))
                        if torch.device(env.device).type == "cuda" else None)
        self.static_transforms = {name: torch.as_tensor(values, device=env.device,
                                      dtype=getattr(sim.data, name).dtype)
                                  for name, values in static_geometry_transforms(sim.mj_model, tables).items()}
        self.fields = {}
        for name, values in tables.fields.items():
            target = getattr(sim.model, name)
            self.fields[name] = torch.as_tensor(values, device=env.device, dtype=target.dtype)
        terrain.terrain_origins = torch.as_tensor(tables.origins, device=env.device, dtype=torch.float32)
        terrain.max_terrain_level = tables.origins.shape[0]
        self.terrain = terrain
        print(f"[TerrainBank] {len(self.geom_ids)} shared geometry slots; "
              f"{tables.origins.shape[0]} difficulty resources; sha256={self.content_sha256}")

    def activate(self, env_ids, levels, types):
        # Torch selects the task; Warp consumes model parameters. Express both
        # stream dependencies without synchronizing the whole device.
        if self._stream is None:
            return self._activate(env_ids, levels, types)
        import torch
        caller = torch.cuda.current_stream(self.env.device)
        self._stream.wait_stream(caller)
        with torch.cuda.stream(self._stream):
            self._activate(env_ids, levels, types)
        caller.wait_stream(self._stream)

    def _activate(self, env_ids, levels, types):
        for name, values in self.fields.items():
            target = getattr(self.env.sim.model, name)
            selected = values[levels]
            target[env_ids[:, None], self.geom_ids[None, :]] = selected.reshape(
                len(env_ids), len(self.geom_ids), *target.shape[2:])
        for name, values in self.static_transforms.items():
            target = getattr(self.env.sim.data, name)
            target[env_ids[:, None], self.geom_ids[None, :]] = values[levels]
        self.terrain.terrain_levels[env_ids] = levels
        self.terrain.terrain_types[env_ids] = types
        self.terrain.env_origins[env_ids] = self.terrain.terrain_origins[levels, types]

    def provenance(self):
        result = {"schema": 1, "representation": "bank", "content_sha256": self.content_sha256,
                  "geometry_slots": len(self.geom_ids), "levels": self.terrain.max_terrain_level,
                  "ray_bvh_constructor": "cubql"}
        if self.ray_bvh_leaf_size != 2:
            result["ray_bvh_leaf_size"] = self.ray_bvh_leaf_size
        return result
