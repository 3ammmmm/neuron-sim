"""Auto-exposure switched on as a render term: the adapted camera gains are render state after every step."""

import numpy as np
from numpy.testing import assert_array_equal as equal

from neuron_sim import ops
from tests.render.wiring.test_camera_distortion import attached, published, state

METERING = dict(low=.05, high=.95, min_exposure=1 / 32, max_exposure=32, tau_bright=.2, tau_dark=.8)


def test_auto_exposure_term():
    sim = attached(ops.Use('auto_exposure', **METERING), exposure=2.0)
    initial = state(sim, 'render_exposure')['render_exposure']
    equal(initial, np.full(initial.shape, 2, np.float32))
    adapt = ops.reference('auto_exposure')
    previous, reset = initial, True
    for _ in range(3):
        sim.step()
        images = published(sim)
        expected = adapt(images['raster_rgb'], images['raster_geomid'] >= 0, previous,
                         dt=sim._model.opt.timestep, reset=np.full(previous.shape, reset), **METERING)
        actual = state(sim, 'render_exposure', 'render_exposure_time')
        equal(actual['render_exposure'], expected.exposure)
        equal(actual['render_exposure_time'], images['time'])
        previous, reset = expected.exposure, False


def test_history_restarts_after_a_reset():
    sim = attached(ops.Use('auto_exposure', **METERING))
    sim.step(3)
    sim.reset()
    sim.step()
    images = published(sim)
    expected = ops.reference('auto_exposure')(images['raster_rgb'], images['raster_geomid'] >= 0,
                                               np.ones(images['raster_depth'].shape[:2], np.float32),
                                               dt=sim._model.opt.timestep, reset=True, **METERING)
    equal(state(sim, 'render_exposure')['render_exposure'], expected.exposure)
    sim.solver('render').reset()
    equal(state(sim, 'render_exposure_time')['render_exposure_time'], -1)
