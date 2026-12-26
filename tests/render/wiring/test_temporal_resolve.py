"""Temporal resolve switched on as a render term: the resolved frame and its history are render state."""

import numpy as np
from numpy.testing import assert_array_equal as equal

from neuron_sim import ops
from neuron_sim.render.texture.temporal_resolve.reference import TemporalFrame
from neuron_sim.render.wiring import temporal_resolve as wiring
from tests.render.wiring.test_camera_distortion import attached, published, state

BLEND = dict(depth_tolerance=.02, history_weight=.75)
POSES = ('geom_xpos', 'geom_xmat', 'cam_xpos', 'cam_xmat')


def current(images):
    camera = np.broadcast_to(np.arange(images['raster_depth'].shape[1], dtype=np.int32),
                             images['raster_depth'].shape[:2])
    return TemporalFrame(images['raster_rgb'], images['raster_depth'], images['raster_geomid'],
                         images['raster_geomid'] >= 0, camera)


def history(sim):
    values = state(sim, 'render_history_rgb', 'render_history_depth', 'render_history_geomid')
    geomid = values['render_history_geomid']
    camera = np.broadcast_to(np.arange(geomid.shape[1], dtype=np.int32), geomid.shape[:2])
    return TemporalFrame(values['render_history_rgb'], values['render_history_depth'], geomid, geomid >= 0, camera)


def check(sim, expected, images):
    actual = state(sim, 'render_rgb', 'render_depth', 'render_geomid', 'render_history_time',
                   'render_previous_cam_xpos')
    equal(actual['render_rgb'], expected.history.rgb)
    equal(actual['render_depth'], expected.history.depth)
    equal(actual['render_geomid'], expected.history.instance_id)
    equal(actual['render_history_time'], images['time'])
    equal(actual['render_previous_cam_xpos'], images['cam_xpos'])


def test_still_scene_keeps_its_history():
    sim = attached(ops.Use('temporal_resolve', **BLEND), moving=False)
    resolve = ops.reference('temporal_resolve')
    sim.step()
    images = published(sim)
    first = resolve(current(images), None, np.zeros((*images['raster_depth'].shape, 2), np.float32),
                    np.zeros(images['raster_depth'].shape, bool), **BLEND)
    check(sim, first, images)
    previous = history(sim)
    sim.step()
    images = published(sim)
    still = images['raster_geomid'] >= 0
    expected = resolve(current(images), previous, np.zeros((*still.shape, 2), np.float32), still, **BLEND)
    assert expected.history_valid.any()
    check(sim, expected, images)


def test_moving_scene_reprojects_by_render_motion():
    sim = attached(ops.Use('temporal_resolve', **BLEND))
    sim.step()
    before = published(sim)
    previous = history(sim)
    sim.step()
    images = published(sim)
    reset = np.zeros(images['time'].shape, bool)
    displacement, valid = wiring.motion(sim._model, images['raster_depth'], images['raster_geomid'], reset,
                                        tuple(images[name] for name in POSES),
                                        tuple(before[name] for name in POSES), sim._model.stat['extent'], 'reference')
    assert np.any(displacement != 0)
    expected = ops.reference('temporal_resolve')(current(images), previous, displacement, valid, reset, **BLEND)
    check(sim, expected, images)


def test_history_restarts_after_a_reset():
    sim = attached(ops.Use('temporal_resolve', **BLEND))
    sim.step(2)
    sim.reset()
    sim.step()
    images = published(sim)
    expected = ops.reference('temporal_resolve')(current(images), None,
                                                 np.zeros((*images['raster_depth'].shape, 2), np.float32),
                                                 np.zeros(images['raster_depth'].shape, bool), **BLEND)
    assert not np.any(expected.history_valid)
    check(sim, expected, images)
