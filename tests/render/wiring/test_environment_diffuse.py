"""Diffuse cubemap light switched on as a render term: surface colour times its irradiance is added to the frame."""

import numpy as np
from numpy.testing import assert_array_equal as equal

from neuron_sim import ops
from tests.render.wiring.test_area_lighting import EMITTER, area, check, lit
from tests.render.wiring.test_camera_distortion import attached, state

CUBE = dict(cubemap=np.random.default_rng(3).uniform(.1, 1.5, (6, 4, 4, 3)).astype(np.float32),
            face_valid=np.ones(6, bool), env_xmat=np.eye(3, dtype=np.float32))


def added(sim):
    images, hit = lit(sim)
    _, irradiance, _ = ops.reference('environment_diffuse')(CUBE['cubemap'], CUBE['face_valid'], CUBE['env_xmat'],
                                                            images['raster_normal'], hit.valid)
    return images, hit.base_rgb * irradiance


def test_environment_diffuse_term():
    sim = attached(ops.Use('environment_diffuse', **CUBE))
    for _ in range(2):
        sim.step()
        images, light = added(sim)
        check(sim, light, images)


def test_light_terms_add_in_order():
    sim = attached(ops.Use('area_lighting', **EMITTER), ops.Use('environment_diffuse', **CUBE))
    sim.step()
    images, light = added(sim)
    _, hit = lit(sim)
    direct = area(images, hit)
    assert np.any(direct > 0) and np.any(light > 0)
    equal(state(sim, 'render_rgb')['render_rgb'], images['raster_rgb'] + direct + light)
