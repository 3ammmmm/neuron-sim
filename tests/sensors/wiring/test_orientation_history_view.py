"""orientation_history_view as a query: body attitudes on the shortest arc between a timed read and now."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.sensors.wiring.test_depth_point_view import camera_sim, same


def test_orientation_history_view_between_two_reads():
    """The interval is the time between the two reads; every body of every environment is interpolated."""
    model, sim = camera_sim(lighting=False)
    start = sim.read('xquat', 'time')
    sim.step(3)
    fraction = np.linspace(0, 1, model.nbody, dtype=np.float32)
    result = sim.query('orientation_history_view', start=start, fraction=fraction)
    current = sim.read('xquat', 'time')
    shape = current['xquat'].shape[:2]
    dt = np.broadcast_to((current['time'] - start['time'])[:, None], shape)
    expected = ops.reference('orientation_history_view')(start['xquat'], current['xquat'],
                                                         np.broadcast_to(fraction, shape), dt)
    same(result, expected)
    assert result.valid.all()
    assert np.any(result.angvel_world != 0)


def test_orientation_history_view_selected_bodies():
    model, sim = camera_sim(lighting=False)
    start = sim.read('xquat', 'time')
    sim.step(2)
    bodies = np.array([model.body('amber').id, model.body('rig').id])
    valid = np.array([[True, False]] * 3)
    result = sim.query('orientation_history_view', start=start, bodies=bodies, valid=valid)
    current = sim.read('xquat', 'time')
    dt = np.broadcast_to((current['time'] - start['time'])[:, None], (3, 2))
    expected = ops.reference('orientation_history_view')(start['xquat'][:, bodies], current['xquat'][:, bodies],
                                                         np.ones((3, 2), np.float32), dt, valid=valid)
    same(result, expected)
    assert_array_equal(result.valid, valid)
