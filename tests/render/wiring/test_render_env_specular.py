"""Prefiltered cubemap specular switched on as a render term: its specular RGB is added to the frame."""

import numpy as np

from neuron_sim import ops
from tests.render.wiring.test_area_lighting import check, lit
from tests.render.wiring.test_camera_distortion import attached

_RNG = np.random.default_rng(13)
SPECULAR = dict(levels=(_RNG.uniform(0, 2, (6, 4, 4, 3)).astype(np.float32),
                        _RNG.uniform(0, 2, (6, 2, 2, 3)).astype(np.float32)),
                roughness=np.array((.3, .6), np.float32), metallic=np.array((0, .8), np.float32))


def per_pixel(values, geomid):
    return np.append(values, np.float32(0))[geomid]


def test_render_env_specular_term():
    sim = attached(ops.Use('render_env_specular', **SPECULAR))
    for _ in range(2):
        sim.step()
        images, hit = lit(sim)
        geomid = images['raster_geomid']
        result = ops.reference('render_env_specular')(
            images['raster_normal'], hit.view, per_pixel(SPECULAR['roughness'], geomid),
            per_pixel(SPECULAR['metallic'], geomid), hit.base_rgb, hit.valid, SPECULAR['levels'])
        assert result.sampled.any()
        check(sim, result.specular, images)
