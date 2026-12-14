"""Explicit, difficulty-indexed training surfaces; no evaluation-seed reuse.

Composite rough slopes sum the two native physical height functions before
normalization. They are not smoothed, flattened or substituted after a failure.
"""
from copy import deepcopy
from dataclasses import dataclass

import mujoco
import numpy as np
from mjlab.terrains import HfDiscreteObstaclesTerrainCfg, HfPyramidSlopedTerrainCfg, HfRandomUniformTerrainCfg


@dataclass(kw_only=True)
class RoughPyramidSlopedTerrainCfg(HfPyramidSlopedTerrainCfg):
    noise_range: tuple[float, float] = (-.04, .04)
    downsampled_scale: float = .2

    def function(self, difficulty, spec, rng):
        output = super().function(difficulty, spec, rng)
        noise_spec = mujoco.MjSpec()
        noise_spec.worldbody.add_body(name='terrain')
        noise_cfg = HfRandomUniformTerrainCfg(size=self.size, noise_range=self.noise_range,
            horizontal_scale=self.horizontal_scale, vertical_scale=self.vertical_scale,
            downsampled_scale=self.downsampled_scale, scale_with_difficulty=True)
        perturbation = noise_cfg.function(difficulty, noise_spec, rng).geometries[0]
        surface = output.geometries[0]
        field, other = surface.hfield, perturbation.hfield
        shape = field.nrow, field.ncol
        if shape != (other.nrow, other.ncol):
            raise ValueError('Composite native surfaces must have identical grids')
        noise_heights = np.asarray(other.userdata).reshape(shape)*other.size[2]+perturbation.geom.pos[2]
        if not noise_heights.any():
            # Exact identity for difficulty zero, not a numerical/dynamics repair.
            return output
        heights = np.asarray(field.userdata).reshape(shape)*field.size[2]+surface.geom.pos[2]+noise_heights
        low, high = float(heights.min()), float(heights.max())
        if not np.isfinite(heights).all() or high <= low:
            raise ValueError('Composite surface needs finite nonconstant native heights')
        field.size = [self.size[0]/2, self.size[1]/2, high-low, field.size[3]]
        field.userdata = ((heights-low)/(high-low)).astype(np.float32).ravel().tolist()
        surface.geom.pos[2] = low
        center = np.array(shape)//2
        output.origin[2] = float(heights[center[0]-4:center[0]+5,center[1]-4:center[1]+5].max())
        return output


def complete_training_sources(sources, names):
    """Replace wave-only coverage with both rough slope signs and obstacles.

    Preserve the six existing flat/stair/smooth-slope/rough-flat classes. The
    extra three native sources are independent of frozen benchmark layouts.
    Repeated dataclass reconstruction is idempotent, with no shared mutation.
    """
    result = {name:deepcopy(sub) for name,sub in sources.items() if name != 'wave_terrain'}
    for target, source in (('rough_slopes','hf_pyramid_slope'),('rough_slopes_inv','hf_pyramid_slope_inv')):
        slope = result[source]
        result[target] = RoughPyramidSlopedTerrainCfg(**vars(slope),noise_range=(-.04,.04),downsampled_scale=.2)
    rough = result['random_rough']
    rough.scale_with_difficulty = True
    size = result['hf_pyramid_slope'].size
    result['discrete_obstacles'] = HfDiscreteObstaclesTerrainCfg(size=size,
        obstacle_width_range=(1.,2.),obstacle_height_range=(0.,.20),
        num_obstacles=round(20*size[0]*size[1]/100),platform_width=1.)
    if set(result) != set(names):
        raise ValueError('Complete terrain source set differs from the declared catalogue')
    return {name:result[name] for name in names}
