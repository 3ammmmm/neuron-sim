"""gravity_attitude_fusion as a query: attitude of the IMU site from its gyro and accelerometer readings."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.sensors.wiring.test_observation_stats import (ACCELEROMETER, ATTITUDE, GYRO, TIMESTEP, frame, same,
                                                         stepped)

GRAVITY = np.array([0, 0, -9.81])


def test_gravity_attitude_fusion_tracks_the_site_attitude():
    """Starting from the framequat reading, each call advances the estimate as the operator does."""
    sim = stepped()
    reference = ops.reference('gravity_attitude_fusion')
    gravity = np.broadcast_to(GRAVITY.astype(np.float32), (3, 3)).copy()
    quat = frame(sim)[:, ATTITUDE]
    bias = np.zeros((3, 3), np.float32)
    for _ in range(3):
        sim.step()
        result = sim.query('gravity_attitude_fusion', quat=quat, bias=bias, kp=1.0)
        readings = frame(sim)
        same(result, reference(quat, bias, readings[:, GYRO], readings[:, ACCELEROMETER], gravity, TIMESTEP,
                               kp=1.0))
        quat, bias = result.quat, result.bias
    assert result.gyro_used.all()


def test_gravity_attitude_fusion_selects_sensors_by_name_or_id():
    sim = stepped()
    default = sim.query('gravity_attitude_fusion')
    same(sim.query('gravity_attitude_fusion', gyro_sensor='gyro', accelerometer_sensor=1), default)
    with pytest.raises(ValueError, match='not a gyro'):
        sim.query('gravity_attitude_fusion', gyro_sensor='accelerometer')
    with pytest.raises(ValueError, match='no sensor named'):
        sim.query('gravity_attitude_fusion', gyro_sensor='missing')
