"""sensor_drift_process switched on with Options: the step's sensordata against the operator on the raw readings."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops, sensors
from tests.sensors.wiring.test_observation_noise import NENV, STEPS, paired, raw


def test_sensor_drift_process_step():
    plain, drifting = paired(sensors.Options(sensor_drift_process=dict(correlation_time=.05,
                                                                      stationary_variance=.01)))
    sensor_drift_process = ops.reference('sensor_drift_process')
    rng = np.random.default_rng(1)
    nchannel = raw(plain).shape[1]
    drift = np.zeros((NENV, nchannel), np.float32)
    published = np.zeros_like(drift)
    every = np.ones((NENV, nchannel), np.bool_)
    for _ in range(STEPS):
        sample = rng.standard_normal((NENV, nchannel)).astype(np.float32)
        drifting.solver('sensors').write(sensor_drift_sample=sample)
        plain.step()
        drifting.step()
        drift, published = sensor_drift_process(raw(plain), drift, published, np.full(nchannel, .05),
                                                np.full(nchannel, .01), plain._model.opt.timestep, sample,
                                                every, ~every, ~every, np.zeros(NENV, np.bool_))
        state = drifting.solver('sensors').read('sensor_raw', 'sensor_drift', 'sensor_drift_published')
        assert_array_equal(state['sensor_drift'], drift)
        assert_array_equal(state['sensor_drift_published'], published)
        assert_array_equal(state['sensor_raw'], published)
        assert_array_equal(drifting.read('sensordata')['sensordata'], published)
