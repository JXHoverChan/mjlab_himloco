"""Terrain completeness is opt-in, physically compositional and resumably explicit."""
from dataclasses import replace

import mujoco
import numpy as np
import pytest

from src.tasks.velocity.config.go2.env_cfgs import HIMloco_Go2_LPACRL_env_cfg
from src.tasks.velocity.mdp.lp_acrl import LpAcrlConfig, LearningProgressSampler, TERRAIN_NAMES, COMPLETE_TERRAIN_NAMES, terrain_names
from src.training_terrains import RoughPyramidSlopedTerrainCfg
from mjlab.terrains import HfPyramidSlopedTerrainCfg, HfRandomUniformTerrainCfg


def heights(cfg,difficulty):
    spec=mujoco.MjSpec();spec.worldbody.add_body(name='terrain')
    output=cfg.function(difficulty,spec,np.random.default_rng(42))
    model=spec.compile()
    item=output.geometries[0];field=item.hfield
    return np.asarray(field.userdata).reshape(field.nrow,field.ncol)*field.size[2]+item.geom.pos[2]


def test_original_terrain_contract_and_task_population_are_not_silently_changed():
    old=LpAcrlConfig()
    sampler=LearningProgressSampler(old)
    assert terrain_names(old)==TERRAIN_NAMES and len(sampler.tasks)==854
    assert 'terrain_profile' not in sampler.contract['cfg'] and sampler.contract['version']==4
    complete=replace(old,terrain_profile='complete_v1')
    fresh=LearningProgressSampler(complete)
    assert len(fresh.tasks)==1134 and fresh.contract['version']==6
    assert {t.terrain for t in fresh.tasks}==set(COMPLETE_TERRAIN_NAMES)
    with pytest.raises(ValueError):fresh.load_state_dict(sampler.state_dict())
    fresh.load_state_dict(fresh.state_dict())


def test_profile_reconstruction_preserves_actor_and_physics_but_replaces_sources():
    original=HIMloco_Go2_LPACRL_env_cfg()
    cfg=replace(original,lp_acrl=replace(original.lp_acrl,terrain_profile='complete_v1'))
    generator=cfg.scene.terrain.terrain_generator
    assert tuple(generator.sub_terrains)==COMPLETE_TERRAIN_NAMES and generator.num_cols==9
    assert cfg.observations['actor']==original.observations['actor']
    assert cfg.sim==original.sim and cfg.terminations==original.terminations
    assert original.scene.terrain.terrain_generator.sub_terrains.keys()==dict.fromkeys(TERRAIN_NAMES).keys()
    rough=generator.sub_terrains['random_rough'].source
    assert rough.scale_with_difficulty is True
    for name in ('rough_slopes','rough_slopes_inv','discrete_obstacles'):
        assert generator.sub_terrains[name].source.size==(128.,128.)
    assert generator.sub_terrains['discrete_obstacles'].source.num_obstacles==3277
    twice=replace(cfg)
    assert tuple(twice.scene.terrain.terrain_generator.sub_terrains)==COMPLETE_TERRAIN_NAMES
    assert twice.scene.terrain.terrain_generator.sub_terrains['discrete_obstacles'].source.num_obstacles==3277


@pytest.mark.parametrize('inverted',[False,True])
def test_composite_noise_is_true_height_addition_and_has_a_valid_zero_level(inverted):
    cfg=RoughPyramidSlopedTerrainCfg(size=(8.,8.),slope_range=(0.,.5),inverted=inverted)
    low=heights(cfg,0.)
    native=HfPyramidSlopedTerrainCfg(size=(8.,8.),slope_range=(0.,.5),inverted=inverted)
    np.testing.assert_array_equal(low,heights(native,0.))
    noisy=heights(cfg,1.)
    base=heights(replace(cfg,noise_range=(0.,0.)),1.)
    delta=noisy-base
    expected=heights(HfRandomUniformTerrainCfg(size=(8.,8.),noise_range=(-.04,.04),
        downsampled_scale=.2,scale_with_difficulty=True),1.)
    np.testing.assert_allclose(delta,expected,rtol=0,atol=3e-7)
    assert np.ptp(delta)>.03
    assert np.isfinite(noisy).all()
    assert bool(np.median(noisy)<0)==inverted
