"""sensor_crosstalk_randomization switched on with Options: the step's sensordata against the operator."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops, sensors
from tests.sensors.wiring.test_observation_noise import NENV, STEPS, paired, raw


def test_sensor_crosstalk_randomization_step():
    plain, _ = paired(sensors.Options(schedule=True))
    nchannel = raw(plain).shape[1]
    groups = np.full((nchannel, nchannel), -1)
    groups[1, 0], groups[2, nchannel - 1], groups[0, 2] = 0, 1, 1
    limits = np.array([[0., .1], [-.2, .2]])
    options = sensors.Options(sensor_crosstalk_randomization=dict(groups=groups, limits=limits, bounds=(-10, 10)))
    plain, mixed = paired(options)
    run = ops.reference('sensor_crosstalk_randomization')
    solver = mixed.solver('sensors')
    rng = np.random.default_rng(5)
    bounds = np.tile(np.float32((-10, 10)), (nchannel, 1))
    gains = np.zeros((NENV, 2), np.float32)
    resample = np.ones((NENV, 2), np.bool_)
    for step in range(STEPS):
        samples = rng.uniform(0, 1, (NENV, 2)).astype(np.float32)
        solver.write(sensor_crosstalk_samples=samples)
        if step == 2:
            resample = np.array([[False, True]] * NENV)
            solver.write(sensor_crosstalk_resample=resample)
        plain.step()
        mixed.step()
        reading, saturated, valid, _, gains = run(raw(plain), groups, limits.astype(np.float32), samples, bounds,
                                                  enabled=np.ones(groups.shape, np.bool_), state=gains,
                                                  resample=resample)
        resample = np.zeros((NENV, 2), np.bool_)
        state = solver.read('sensor_raw', 'sensor_crosstalk_gains', 'sensor_crosstalk_saturated',
                            'sensor_crosstalk_valid', 'sensor_crosstalk_resample')
        assert_array_equal(state['sensor_crosstalk_gains'], gains)
        assert_array_equal(state['sensor_crosstalk_saturated'], saturated)
        assert_array_equal(state['sensor_crosstalk_valid'], valid)
        assert not state['sensor_crosstalk_resample'].any()
        assert_array_equal(state['sensor_raw'], reading)
        assert_array_equal(mixed.read('sensordata')['sensordata'], reading)
    solver.reset([0])
    assert solver.read('sensor_crosstalk_resample', env_ids=[0])['sensor_crosstalk_resample'].all()
