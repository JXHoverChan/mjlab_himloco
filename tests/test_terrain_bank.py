"""CPU authoring and task identity regressions for shared terrain resources."""
from copy import deepcopy
from dataclasses import replace

import mujoco
import numpy as np
import pytest

from src.terrain_bank import BankTerrainCfg, build_bank_tables
from mjlab.terrains.config import ROUGH_TERRAINS_CFG
from mjlab.terrains.terrain_generator import TerrainGenerator


def scene(bank, levels=3, color_scheme="height"):
    cfg = deepcopy(ROUGH_TERRAINS_CFG)
    cfg.seed, cfg.curriculum, cfg.num_rows = 17, True, levels
    cfg.color_scheme = color_scheme
    cfg.size, cfg.border_width = (8., 8.), 0.
    sources = deepcopy(cfg.sub_terrains)
    if bank:
        cfg.num_rows = 1
        cfg.sub_terrains = {name: BankTerrainCfg(source=sub, levels=levels,
            key=name, difficulty_range=cfg.difficulty_range, color_scheme=color_scheme)
            for name, sub in sources.items()}
    spec = mujoco.MjSpec()
    generator = TerrainGenerator(cfg)
    generator.compile(spec)
    return spec.compile(), cfg, generator


def test_shared_layout_reduces_geometry_without_dropping_difficulties():
    atlas, cfg_a, gen_a = scene(False)
    bank, cfg_b, gen_b = scene(True)
    tables = build_bank_tables(bank, cfg_b, gen_b.terrain_origins)
    assert atlas.ngeom == bank.ngeom * 3
    assert atlas.nhfield == bank.nhfield
    assert tables.origins.shape == gen_a.terrain_origins.shape
    # XY layout changes; difficulty-dependent height must not change.
    np.testing.assert_allclose(tables.origins[..., 2], gen_a.terrain_origins[..., 2])
    assert len(tables.content_sha256) == 64
    assert tables.fields['geom_pos'].shape == (3, bank.ngeom, 3)


def test_cpu_rays_match_every_type_and_difficulty():
    atlas, cfg_a, gen_a = scene(False)
    bank, cfg_b, gen_b = scene(True)
    tables = build_bank_tables(bank, cfg_b, gen_b.terrain_origins)
    da, db = mujoco.MjData(atlas), mujoco.MjData(bank)
    for level in range(3):
        tables.apply_cpu(bank, level)
        mujoco.mj_forward(atlas, da)
        mujoco.mj_forward(bank, db)
        for typ in range(len(cfg_a.sub_terrains)):
            for dx, dy in ((0., 0.), (1.9, .3), (-2.8, -.7)):
                distances = []
                for model, data, origin in ((atlas, da, gen_a.terrain_origins[level, typ]),
                                           (bank, db, tables.origins[level, typ])):
                    p = origin + np.array([dx, dy, 10.])
                    hit = np.zeros(1, dtype=np.int32)
                    distances.append(mujoco.mj_ray(model, data, p, np.array([0.,0.,-1.]),
                                                   None, 1, -1, hit))
                np.testing.assert_allclose(*distances, atol=2e-6, rtol=0)


def test_pure_him_unchanged_and_bank_is_explicit_in_lp_config():
    from src.tasks.velocity.config.go2.env_cfgs import HIMloco_Go2_env_cfg, HIMloco_Go2_LPACRL_env_cfg
    pure = HIMloco_Go2_env_cfg()
    assert not any(isinstance(s, BankTerrainCfg) for s in pure.scene.terrain.terrain_generator.sub_terrains.values())
    cfg = HIMloco_Go2_LPACRL_env_cfg()
    assert cfg.lp_acrl.terrain_representation == 'bank'
    assert cfg.scene.terrain.terrain_generator.num_rows == 1
    assert cfg.validate_task_geometry()['episode_duration_s'] == 20.
    old = replace(cfg, lp_acrl=replace(cfg.lp_acrl, terrain_representation='atlas'))
    assert old.scene.terrain.terrain_generator.num_rows == old.lp_acrl.levels
    assert not any(isinstance(s, BankTerrainCfg) for s in old.scene.terrain.terrain_generator.sub_terrains.values())


def test_bank_storage_is_declared_to_event_manager_only_for_bank():
    from types import SimpleNamespace

    from mjlab.managers import EventManager
    from src.tasks.velocity.config.go2.env_cfgs import HIMloco_Go2_LPACRL_env_cfg
    from src.terrain_bank import BANK_FIELDS

    bank = HIMloco_Go2_LPACRL_env_cfg()
    atlas = replace(bank, lp_acrl=replace(bank.lp_acrl, terrain_representation='atlas'))
    rebuilt_bank = replace(atlas, lp_acrl=replace(atlas.lp_acrl, terrain_representation='bank'))
    for cfg, expected in [(bank, set(BANK_FIELDS)), (atlas, set()), (rebuilt_bank, set(BANK_FIELDS))]:
        # Only the startup resource declaration: reset/randomization terms
        # belong to the real scene and are left unmodified by this contract.
        declarations = {k: v for k, v in cfg.events.items() if k == 'task_terrain_storage'}
        env = SimpleNamespace(num_envs=2, device='cpu')
        manager = EventManager(declarations, env)
        assert set(manager.domain_randomization_fields) == expected
    assert 'task_terrain_storage' in bank.events


def test_partial_reset_changes_only_selected_worlds_and_keeps_asset_data_shared():
    import torch
    from types import SimpleNamespace
    from src.terrain_bank import BANK_FIELDS, TaskTerrainBank
    model, cfg, generator = scene(True)
    arrays = {name: torch.from_numpy(getattr(model, name).copy())[None].repeat(4, *([1] * getattr(model, name).ndim))
              for name in BANK_FIELDS}
    # Warp represents each AABB as two vec3 values.
    arrays['geom_aabb'] = arrays['geom_aabb'].reshape(4, model.ngeom, 2, 3)
    terrain = SimpleNamespace(cfg=SimpleNamespace(terrain_generator=cfg),
        terrain_origins=torch.tensor(generator.terrain_origins),
        terrain_levels=torch.zeros(4, dtype=torch.long), terrain_types=torch.zeros(4, dtype=torch.long),
        env_origins=torch.zeros(4, 3))
    initial_data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, initial_data)
    cached = {name: torch.from_numpy(getattr(initial_data, name).copy()).reshape(model.ngeom, -1)
                    .repeat(4, 1, 1) for name in ('geom_xpos','geom_xmat')}
    cached['geom_xmat'] = cached['geom_xmat'].reshape(4, model.ngeom, 3, 3)
    def late_expansion(names):
        pytest.fail(f'Terrain bank must bind pre-allocated model fields, not rebuild the context: {names}')

    sim = SimpleNamespace(mj_model=model, wp_device="cpu", _sensor_context=None, model=SimpleNamespace(**arrays), data=SimpleNamespace(**cached),
                          expanded_fields=set(BANK_FIELDS), expand_model_fields=late_expansion)
    env = SimpleNamespace(scene=SimpleNamespace(terrain=terrain), sim=sim, device='cpu')
    bank = TaskTerrainBank(env)
    before = {n: a.clone() for n, a in arrays.items()}
    hfields = model.hfield_data.copy()
    bank.activate(torch.tensor([1,3]), torch.tensor([2,1]), torch.tensor([1,3]))
    for name, array in arrays.items():
        torch.testing.assert_close(array[[0,2]], before[name][[0,2]], rtol=0, atol=0)
    assert terrain.terrain_levels.tolist() == [0,2,0,1]
    assert terrain.terrain_types.tolist() == [0,1,0,3]
    torch.testing.assert_close(terrain.env_origins[1], terrain.terrain_origins[2,1])
    np.testing.assert_array_equal(model.hfield_data, hfields)
    assert bank.provenance()['geometry_slots'] == model.ngeom
    # Static terrain transforms are cached by Warp, not recomputed by forward.
    reference = build_bank_tables(model, cfg, generator.terrain_origins)
    reference.apply_cpu(model, 2)
    expected = mujoco.MjData(model)
    mujoco.mj_kinematics(model, expected)
    np.testing.assert_allclose(cached['geom_xpos'][1], expected.geom_xpos, rtol=0, atol=1e-7)
    np.testing.assert_allclose(cached['geom_xmat'][1].reshape(model.ngeom,9), expected.geom_xmat, rtol=0, atol=1e-7)


def test_latent_heightfield_assets_have_bvhs_before_any_world_selects_them():
    import warp as wp
    from types import SimpleNamespace
    from src.terrain_bank import preload_heightfield_assets
    model, cfg, generator = scene(True)
    # Warp's default render-context authoring only builds assets referenced by
    # template geoms. Selecting an unbuilt difficulty would dereference mesh ID 0.
    with wp.ScopedDevice('cpu'):
        context = SimpleNamespace(hfield_registry={},
            hfield_bvh_id=wp.zeros(model.nhfield, dtype=wp.uint64),
            hfield_bounds_size=wp.zeros(model.nhfield, dtype=wp.vec3))
        ptr = context.hfield_bvh_id.ptr
        preload_heightfield_assets(model, context, constructor="sah")
        first = context.hfield_bvh_id.numpy()
        assert np.all(first != 0)
        # Byte-identical resources may share one exact mesh. Every ID must
        # still be live; no asset is left uninitialized.
        assert set(context.hfield_registry) == {int(i) for i in first}
        preload_heightfield_assets(model, context, constructor="sah")
        assert context.hfield_bvh_id.ptr == ptr
        np.testing.assert_array_equal(first, context.hfield_bvh_id.numpy())


def test_shared_geometries_keep_original_terrain_body_contact_identity():
    atlas, _, _ = scene(False)
    bank, _, _ = scene(True)
    assert bank.nbody == atlas.nbody
    assert np.all(bank.geom_bodyid == bank.body('terrain').id)


def test_diagnostic_snapshot_replays_selected_world_geometry_and_heightfield(tmp_path):
    import json
    import mujoco_warp as mjw
    import warp as wp
    from src.nan_diagnostics import _export_struct
    from scripts.replay_nan_failure import load_snapshot
    from src.terrain_bank import BANK_FIELDS

    model, cfg, generator = scene(True)
    tables = build_bank_tables(model, cfg, generator.terrain_origins)
    # Keep host MJB at difficulty 0, capture a world using difficulty 2.
    mujoco.mj_saveModel(model, str(tmp_path / 'model.mjb'))
    with wp.ScopedDevice('cpu'):
        wm = mjw.put_model(model, batch_sizes={name: 2 for name in BANK_FIELDS})
        for name, values in tables.fields.items():
            target = getattr(wm, name)
            selected = values[[0, 2]].reshape(target.numpy().shape)
            target.assign(selected)
        arrays, layout = _export_struct(wm, [1], 2, model=True, expanded_fields=set(BANK_FIELDS))
    assert all(layout[name]['scope'] == 'selected_worlds' for name in BANK_FIELDS)
    np.savez(tmp_path / 'runtime_model.npz', **arrays)
    np.savez(tmp_path / 'pre_step.npz', qpos=np.empty((1,0)))
    (tmp_path / 'summary.json').write_text(json.dumps({'expanded_model_fields': list(BANK_FIELDS)}))
    captured, *_ = load_snapshot(tmp_path)
    tables.apply_cpu(model, 2)
    for name in BANK_FIELDS:
        # The snapshot must preserve actual Warp float32 parameters bit for bit,
        # not the original compiler's higher-precision authoring parameters.
        expected_value = getattr(model, name).astype(arrays[name].dtype)
        np.testing.assert_array_equal(getattr(captured, name), expected_value)
        getattr(model, name)[:] = expected_value
    np.testing.assert_array_equal(captured.hfield_data, model.hfield_data)
    data, expected = mujoco.MjData(captured), mujoco.MjData(model)
    mujoco.mj_forward(captured, data)
    mujoco.mj_forward(model, expected)
    for typ in range(len(cfg.sub_terrains)):
        point = tables.origins[2, typ] + np.array([2.2, 0., 10.])
        distances = [mujoco.mj_ray(m, d, point, np.array([0.,0.,-1.]), None, 1, -1,
                                  np.empty(1, dtype=np.int32))
                     for m, d in ((captured, data), (model, expected))]
        np.testing.assert_array_equal(*distances)


def test_native_viewer_model_sync_uses_selected_terrain_resource():
    import torch
    from types import SimpleNamespace
    from mjlab.viewer.model_sync import VIEWER_MODEL_FIELDS, disable_model_sameframe_shortcuts, sync_model_fields
    model, cfg, generator = scene(True)
    tables = build_bank_tables(model,cfg,generator.terrain_origins)
    current = {name:torch.from_numpy(values[[0,2]].copy()) for name,values in tables.fields.items()}
    disable_model_sameframe_shortcuts(model)
    sync_model_fields(model,SimpleNamespace(**current),set(current)&VIEWER_MODEL_FIELDS,1)
    for name in set(current)&VIEWER_MODEL_FIELDS:
        np.testing.assert_array_equal(getattr(model,name),tables.fields[name][2])
    data=mujoco.MjData(model)
    mujoco.mj_kinematics(model,data)
    np.testing.assert_array_equal(data.geom_xpos,tables.fields['geom_pos'][2])


def test_generator_random_recoloring_is_rejected_instead_of_changing_resource_rng():
    with pytest.raises(ValueError,match="random recoloring"):
        scene(True,color_scheme="random")
    model,cfg,generator=scene(True,color_scheme="none")
    table=build_bank_tables(model,cfg,generator.terrain_origins)
    np.testing.assert_array_equal(table.fields['geom_rgba'],np.broadcast_to([.5,.5,.5,1.],table.fields['geom_rgba'].shape))


def test_identical_heightfield_resources_are_shared_without_rebaking(monkeypatch):
    import warp as wp
    from types import SimpleNamespace
    from src.terrain_bank import preload_heightfield_assets
    from mujoco_warp._src import bvh
    model,_,_=scene(True)
    def context():
        return SimpleNamespace(hfield_registry={},hfield_bvh_id=wp.zeros(model.nhfield,dtype=wp.uint64),
            hfield_bounds_size=wp.zeros(model.nhfield,dtype=wp.vec3))
    with wp.ScopedDevice('cpu'):
        pool={}
        a,b=context(),context()
        preload_heightfield_assets(model,a,constructor='sah',shared_assets=pool)
        def unexpected_rebake(*args,**kwargs):
            raise AssertionError('Identical immutable resource was rebaked')
        monkeypatch.setattr(bvh,'build_hfield_bvh',unexpected_rebake)
        preload_heightfield_assets(model,b,constructor='sah',shared_assets=pool)
        np.testing.assert_array_equal(a.hfield_bvh_id.numpy(),b.hfield_bvh_id.numpy())
        np.testing.assert_array_equal(a.hfield_bounds_size.numpy(),b.hfield_bounds_size.numpy())
        assert all(b.hfield_registry[int(i)] is a.hfield_registry[int(i)] for i in a.hfield_bvh_id.numpy())


def test_bank_asset_names_and_raw_models_are_reproducible():
    """Native UUID heightfield names must not invalidate identical model bytes."""
    a, ca, ga = scene(True)
    b, cb, gb = scene(True)
    ta = build_bank_tables(a, ca, ga.terrain_origins)
    tb = build_bank_tables(b, cb, gb.terrain_origins)
    assert ta.content_sha256 == tb.content_sha256
    np.testing.assert_array_equal(a.hfield_data, b.hfield_data)
    np.testing.assert_array_equal(a.geom_dataid, b.geom_dataid)
    assert a.names == b.names
    aa = np.empty(mujoco.mj_sizeModel(a), dtype=np.uint8)
    bb = np.empty(mujoco.mj_sizeModel(b), dtype=np.uint8)
    mujoco.mj_saveModel(a, buffer=aa)
    mujoco.mj_saveModel(b, buffer=bb)
    np.testing.assert_array_equal(aa, bb)
