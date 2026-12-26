"""observation_decimator switched on with Options: filtered, decimated and held sensordata against the operator."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops, sensors
from tests.sensors.wiring.test_observation_noise import NENV, paired, raw

STEPS = 7
COEFF = (.2, .3, .1, -.5, .1)


def test_observation_decimator_step():
    plain, decimated = paired(sensors.Options(observation_decimator=dict(coeff=COEFF, period=3, emit_phase=1)))
    run = ops.reference('observation_decimator')
    nchannel = raw(plain).shape[1]
    coeff = np.tile(np.float32(COEFF), (nchannel, 1))
    period, emit = np.full(nchannel, 3), np.full(nchannel, 1)
    history, phase = np.zeros((NENV, nchannel, 4), np.float32), np.zeros((NENV, nchannel), np.int64)
    held = np.zeros((NENV, nchannel), np.float32)
    for _ in range(STEPS):
        plain.step()
        decimated.step()
        result = run(raw(plain), coeff, period, np.ones((NENV, nchannel), np.bool_), history, phase,
                     emit_phase=emit)
        history, phase = result.history, result.phase
        held = np.where(result.valid, result.value, held)
        state = decimated.solver('sensors').read('sensor_raw', 'sensor_decimator_history', 'sensor_decimator_phase',
                                                 'sensor_decimator_valid', 'sensor_clock_held')
        assert_array_equal(state['sensor_decimator_history'], history)
        assert_array_equal(state['sensor_decimator_phase'], phase)
        assert_array_equal(state['sensor_decimator_valid'], result.valid)
        assert_array_equal(state['sensor_clock_held'], held)
        assert_array_equal(state['sensor_raw'], held)
        assert_array_equal(decimated.read('sensordata')['sensordata'], held)


def test_observation_decimator_replaces_the_interval():
    decimator = dict(coeff=COEFF, period=2)
    with pytest.raises(ValueError, match='interval'):
        sensors.Options(observation_decimator=decimator, interval=.01)
    with pytest.raises(ValueError, match='sample clock'):
        sensors.Options(observation_decimator=decimator, sensor_clock_randomization=dict(frequency=100, groups=0))


@pytest.mark.parametrize('value', (1e39, np.nan))
def test_observation_decimator_refuses_a_coefficient_not_finite_in_the_sim_precision(value):
    """1e39 is finite in float64 but overflows a float32 Sim; it and NaN are refused when the options attach,
    naming coeff, instead of making every delivered value NaN."""
    from neuron_sim.sim import Sim
    from tests.sensors.wiring.test_observation_noise import SCENE

    coeff = (value, *COEFF[1:])
    with pytest.raises(ValueError, match='coeff'):
        Sim(SCENE, NENV, 'reference', np.float32,
            options=(sensors.Options(observation_decimator=dict(coeff=coeff, period=3)),))
    with pytest.raises(ValueError, match='coeff'):
        ops.reference('observation_decimator')(np.zeros((1, 2), np.float32), np.tile(coeff, (2, 1)), 1,
                                               np.ones((1, 2), np.bool_))
