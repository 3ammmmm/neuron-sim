"""sensor_availability switched on with Options: outages and failover against the operator on the raw readings."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops, sensors
from tests.sensors.wiring.test_observation_noise import NENV, paired, raw

STEPS = 12


def test_sensor_availability_step():
    plain, _ = paired(sensors.Options(schedule=True))
    nchannel = raw(plain).shape[1]
    groups = np.minimum(np.arange(nchannel) // 3, 1)
    priority = np.stack([np.arange(nchannel), np.where(groups == 0, nchannel - 1, 0)], axis=1)
    probability, bounds, recovery = np.array([.3, .5]), np.array([[1, 3], [2, 2]]), np.array([1, 2])
    parameters = dict(groups=groups, probability=probability, bounds=bounds, recovery=recovery, seed=7, channel=3,
                      priority=priority)
    plain, outages = paired(sensors.Options(sensor_availability=parameters))
    run = ops.reference('sensor_availability')
    episodes = np.arange(NENV, dtype=np.uint32) + 4
    outages.solver('sensors').write(sensor_availability_episodes=episodes)
    state = None
    for _ in range(STEPS):
        plain.step()
        outages.step()
        result = run(raw(plain), groups, priority, probability, bounds, recovery, seed=7,
                     env_ids=np.arange(NENV, dtype=np.uint32), episodes=episodes, channel=3, state=state)
        state = result.state
        read = outages.solver('sensors').read()
        assert_array_equal(read['sensor_availability_phase'], state.phase)
        assert_array_equal(read['sensor_availability_remaining'], state.remaining)
        assert_array_equal(read['sensor_availability_counts'], state.counts)
        assert_array_equal(read['sensor_availability_source'], result.source)
        assert_array_equal(read['sensor_availability_valid'], result.valid)
        assert_array_equal(read['sensor_raw'], result.observation)
        assert_array_equal(outages.read('sensordata')['sensordata'], result.observation)
