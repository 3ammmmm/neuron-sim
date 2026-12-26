"""sensor_digitizer switched on with Options: the step's sensordata against the operator on the raw readings."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops, sensors
from tests.sensors.wiring.test_observation_noise import NENV, STEPS, paired, raw


def test_sensor_digitizer_step():
    plain, digital = paired(sensors.Options(sensor_digitizer=dict(bounds=(-1, 1), levels=256, hysteresis=.25)))
    sensor_digitizer = ops.reference('sensor_digitizer')
    nchannel = raw(plain).shape[1]
    history = np.full((NENV, nchannel), -1, np.int32)
    for _ in range(STEPS):
        plain.step()
        digital.step()
        result = sensor_digitizer(raw(plain), history, np.tile((-1., 1.), (nchannel, 1)), np.full(nchannel, 256),
                                  np.full(nchannel, .25), np.zeros((NENV, nchannel), np.bool_),
                                  np.zeros(NENV, np.bool_))
        history = result.next_history
        state = digital.solver('sensors').read('sensor_raw', 'sensor_digitizer_history', 'sensor_digitizer_code',
                                               'sensor_digitizer_saturated')
        assert_array_equal(state['sensor_digitizer_history'], result.next_history)
        assert_array_equal(state['sensor_digitizer_code'], result.code)
        assert_array_equal(state['sensor_digitizer_saturated'], result.saturated)
        assert_array_equal(state['sensor_raw'], result.value.astype(np.float32))
        assert_array_equal(digital.read('sensordata')['sensordata'], result.value.astype(np.float32))
