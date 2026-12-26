"""view_imu_preintegration as a query: the IMU readings of each step integrated into one delta."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.sensors.wiring.test_observation_stats import ACCELEROMETER, GYRO, TIMESTEP, frame, same, stepped


def test_view_imu_preintegration_one_interval_per_step():
    sim = stepped(steps=1)
    reference = ops.reference('view_imu_preintegration')
    edges = np.tile(np.array([0, TIMESTEP], np.float32), (3, 1))
    state = expected = None
    for _ in range(4):
        result = sim.query('view_imu_preintegration', state=state)
        readings = frame(sim)
        expected = reference(edges, readings[:, None, GYRO], readings[:, None, ACCELEROMETER], expected)
        same(result, expected)
        state = result
        sim.step()
    assert (result.elapsed > 3 * TIMESTEP).all()


@pytest.mark.parametrize('device', ('reference', pytest.param('simulator', marks=pytest.mark.simulator)))
def test_view_imu_preintegration_holds_an_environment_with_a_nan_reading(device):
    """A NaN gyro reading in one environment holds that environment's delta (its elapsed does not grow);
    the other environments integrate as the operator does, and nothing raises."""
    from neuron_sim.sensors.wiring import view_imu_preintegration as wiring

    sim = stepped(steps=1)
    model = sim._model
    table = (model.sensor_type, model.sensor_adr, model.name_sensoradr, model.names, model.opt)
    start = sim.query('view_imu_preintegration')
    readings = frame(sim).copy()
    readings[1, GYRO.start] = np.nan
    result = wiring.run(readings, *table, device, state=start)
    edges = np.tile(np.array([0, TIMESTEP], np.float32), (3, 1))
    expected = ops.reference('view_imu_preintegration')(
        edges, readings[:, None, GYRO], readings[:, None, ACCELEROMETER], start, length=np.array([1, 0, 1]))
    if device == 'reference':
        same(result, expected)
    for field, held in zip(result, start, strict=True):
        assert_array_equal(field[1], held[1])
    assert (result.elapsed[[0, 2]] > start.elapsed[[0, 2]]).all()
