"""Rectangular area light switched on as a render term: its direct light is added to the frame after every step."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim import ops
from neuron_sim.render.wiring import frame
from tests.render.wiring.test_camera_distortion import COEFFICIENTS, attached, published, state

EMITTER = dict(
    light_xpos=np.array([[.2, -.1, 2.2]], np.float32), light_u=np.array([[.6, 0, 0]], np.float32),
    light_v=np.array([[0, -.4, 0]], np.float32), light_diffuse=np.array([[1.5, 1.2, .8]], np.float32),
    light_specular=np.array([[.4, .4, .4]], np.float32),
    pattern=np.array([[-.5, -.5], [.5, -.5], [-.5, .5], [.5, .5]], np.float32),
)


def lit(sim):
    """The published images of the last step and the surface they show."""
    images = published(sim)
    hit = frame.surface(sim._model, images['raster_depth'], images['raster_geomid'], images['cam_xpos'],
                        images['cam_xmat'])
    return images, hit


def check(sim, added, images):
    """The frame is the published RGB plus ``added``; depth and ids are the published ones."""
    actual = state(sim, 'render_rgb', 'render_depth', 'render_geomid')
    assert np.any(added > 0)
    equal(actual['render_rgb'], images['raster_rgb'] + added)
    equal(actual['render_depth'], images['raster_depth'])
    equal(actual['render_geomid'], images['raster_geomid'])


def area(images, hit):
    """Direct light of ``EMITTER`` on the surface ``hit``, every sample unoccluded."""
    nenv = hit.valid.shape[0]
    poses = {name: np.broadcast_to(EMITTER[name], (nenv, 1, 3)) for name in ('light_xpos', 'light_u', 'light_v')}
    visibility = np.ones((*hit.valid.shape, 1, len(EMITTER['pattern'])), np.float32)
    return ops.reference('area_lighting')(
        hit.position, images['raster_normal'], hit.view, hit.valid, hit.base_rgb, hit.specular, hit.shininess,
        **poses, light_diffuse=EMITTER['light_diffuse'], light_specular=EMITTER['light_specular'],
        pattern=EMITTER['pattern'], visibility=visibility).rgb


def test_area_lighting_term():
    sim = attached(ops.Use('area_lighting', **EMITTER))
    for _ in range(2):
        sim.step()
        images, hit = lit(sim)
        check(sim, area(images, hit), images)


def test_light_terms_go_before_the_lens_warp():
    with pytest.raises(ValueError, match='pinhole'):
        attached(ops.Use('camera_distortion', coefficients=COEFFICIENTS), ops.Use('area_lighting', **EMITTER))
