"""Lens warp switched on as a render term: the warped frame is render state after every step."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim import ops
from neuron_sim.render.solver import Options
from neuron_sim.render.wiring import frame
from neuron_sim.sim import Sim
from tests.support.cases import light_sequence

SOURCE = light_sequence.SCENE.replace('<worldbody>', '''
<option gravity="0 0 0" timestep="0.01"><flag contact="disable"/></option>
<worldbody>''', 1)
COEFFICIENTS = np.array((-.12, .03, .001, -.002, .004), np.float32)
FOG = dict(density=.3, fog_rgb=(.5, .55, .6), background_rgb=(.1, .1, .12), far=8., falloff=.4, height=.5)


def attached(*terms, nenv=2, moving=True, **options):
    """A lit two-camera Sim with the render terms ``terms`` attached; joints turn when ``moving``."""
    sim = Sim(SOURCE, nenv=nenv)
    if moving:
        speed = np.linspace(.4, 1.2, sim._model.nv, dtype=np.float32)
        sim.write(qvel=np.tile(speed, (nenv, 1)))
    sim.attach(Options(lighting=True, terms=terms, **options))
    return sim


def published(sim):
    """The published images and camera poses of the last step."""
    return sim.read('raster_rgb', 'raster_depth', 'raster_geomid', 'raster_normal', 'cam_xpos', 'cam_xmat',
                    'geom_xpos', 'geom_xmat', 'time')


def state(sim, *names):
    return sim.solver('render').read(*names)


def lens(sim, height, width):
    """Pinhole intrinsics (fx, fy, cx, cy) of the model's cameras: focal length H / (2 tan(fovy / 2))."""
    fovy = np.deg2rad(np.asarray(sim._model.cam_fovy, np.float64))
    focal = height / (2 * np.tan(fovy / 2))
    return np.stack((focal, focal, np.full_like(focal, width / 2), np.full_like(focal, height / 2)), -1)


def test_camera_distortion_term():
    sim = attached(ops.Use('camera_distortion', coefficients=COEFFICIENTS))
    for _ in range(2):
        sim.step()
        images = published(sim)
        height, width = images['raster_depth'].shape[2:]
        expected = ops.reference('camera_distortion')(
            images['raster_rgb'], images['raster_depth'], images['raster_geomid'], images['raster_geomid'] >= 0,
            lens(sim, height, width).astype(np.float32), np.broadcast_to(COEFFICIENTS, (sim._model.ncam, 5)))
        actual = state(sim, 'render_rgb', 'render_depth', 'render_geomid')
        assert np.any(expected.valid) and not np.all(expected.valid)
        equal(actual['render_rgb'], expected.rgb)
        equal(actual['render_depth'], expected.depth)
        equal(actual['render_geomid'], expected.geomid)


def test_frame_terms_compose_in_order():
    sim = attached(ops.Use('depth_fog', **FOG), ops.Use('camera_distortion', coefficients=COEFFICIENTS))
    sim.step()
    images = published(sim)
    rays = frame.rays(sim._model.cast(np.float32))
    fogged = ops.reference('depth_fog')(images['cam_xpos'], images['cam_xmat'], rays, images['raster_depth'],
                                        images['raster_geomid'], images['raster_rgb'], **FOG)
    height, width = images['raster_depth'].shape[2:]
    expected = ops.reference('camera_distortion')(
        fogged.linear_rgb, images['raster_depth'], images['raster_geomid'], images['raster_geomid'] >= 0,
        lens(sim, height, width).astype(np.float32), np.broadcast_to(COEFFICIENTS, (sim._model.ncam, 5)))
    equal(state(sim, 'render_rgb')['render_rgb'], expected.rgb)


def test_lens_warp_goes_after_pinhole_terms():
    with pytest.raises(ValueError, match='pinhole'):
        attached(ops.Use('camera_distortion', coefficients=COEFFICIENTS), ops.Use('depth_fog', **FOG))


def test_terms_need_the_published_frame():
    sim = Sim(SOURCE)
    with pytest.raises(ValueError, match='lighting or texture'):
        sim.attach(Options(terms=(ops.Use('camera_distortion', coefficients=COEFFICIENTS),)))
