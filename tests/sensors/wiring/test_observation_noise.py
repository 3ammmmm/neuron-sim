"""observation_noise switched on with Options: the step's sensordata against the operator on the raw readings."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops, sensors
from neuron_sim.runtime import launcher
from neuron_sim.sim import Sim
from tests.runtime.test_touch_plan import XML

SCENE = XML.replace('</sensor>', '<framepos objtype="site" objname="pad"/><jointvel joint="slide"/></sensor>')
NENV = 3
STEPS = 4


def paired(options, scene=SCENE, nenv=NENV):
    """The plain sensor schedule and the given sensors options on one scene, side by side."""
    plain = Sim(scene, nenv, 'reference', options=(sensors.Options(schedule=True),))
    selected = Sim(scene, nenv, 'reference', options=(options,))
    return plain, selected


def raw(sim):
    """The readings of the last step before the schedule, as the plain schedule keeps them."""
    return sim.solver('sensors').read('sensor_raw')['sensor_raw']


def test_observation_noise_step():
    parameters = dict(noise_scale=.01, drift_scale=.001, retention=.9, bounds=(-4, 4))
    plain, noisy = paired(sensors.Options(observation_noise=parameters))
    observation_noise = ops.reference('observation_noise')
    rng = np.random.default_rng(0)
    nchannel = raw(plain).shape[1]
    channel = np.ones(nchannel)
    bias = np.zeros((NENV, nchannel), np.float32)
    for _ in range(STEPS):
        noise, drift = (rng.standard_normal((NENV, nchannel)).astype(np.float32) for _ in range(2))
        noisy.solver('sensors').write(sensor_noise_sample=noise, sensor_noise_drift_sample=drift)
        plain.step()
        noisy.step()
        reading, bias = observation_noise(raw(plain), bias, noise, drift, .01 * channel, .001 * channel,
                                          .9 * channel, np.tile((-4., 4.), (nchannel, 1)),
                                          np.ones(nchannel, np.bool_), np.zeros(NENV, np.bool_))
        state = noisy.solver('sensors').read('sensor_raw', 'sensor_noise_bias')
        assert_array_equal(state['sensor_noise_bias'], bias)
        assert_array_equal(state['sensor_raw'], reading)
        assert_array_equal(noisy.read('sensordata')['sensordata'], reading)
    noisy.solver('sensors').reset([0])
    assert_array_equal(noisy.solver('sensors').read('sensor_noise_bias', env_ids=[0])['sensor_noise_bias'], 0)


@pytest.mark.simulator
def test_observation_noise_on_the_simulator_runs_on_host():
    sim = Sim(SCENE, 1, 'sim')
    sim.attach(sensors.Options(observation_noise=dict(noise_scale=0, drift_scale=0, retention=1, bounds=(-1, 1))))
    sim.step()
    records = [record for record in launcher.last_run()['steps'] if record['segment'] == 'sensor_terms']
    assert [(record['execution'], record['kernel']) for record in records] == [
        ('host', ops.label('sensor_terms', 'host'))]


def test_schedule_write_refuses_a_broadcast_or_cast_array():
    parameters = dict(noise_scale=.01, drift_scale=.001, retention=.9, bounds=(-4, 4))
    _, noisy = paired(sensors.Options(observation_noise=parameters))
    solver = noisy.solver('sensors')
    nchannel = raw(noisy).shape[1]
    before = solver.read('sensor_noise_sample')['sensor_noise_sample']
    rng = np.random.default_rng(4)
    for value in (rng.standard_normal(nchannel).astype(np.float32),
                  rng.standard_normal((1, nchannel)).astype(np.float32),
                  rng.standard_normal((NENV, nchannel)),
                  rng.standard_normal((NENV, nchannel)).astype(np.float32).tolist()):
        with pytest.raises(ValueError, match='sensor_noise_sample'):
            solver.write(sensor_noise_sample=value)
    with pytest.raises(ValueError, match='sensor_noise_sample'):
        solver.write(env_ids=[0, 2], sensor_noise_sample=rng.standard_normal((NENV, nchannel)).astype(np.float32))
    assert_array_equal(solver.read('sensor_noise_sample')['sensor_noise_sample'], before)
    chosen = rng.standard_normal((2, nchannel)).astype(np.float32)
    solver.write(env_ids=[0, 2], sensor_noise_sample=chosen)
    assert_array_equal(solver.read('sensor_noise_sample', env_ids=[0, 2])['sensor_noise_sample'], chosen)


@pytest.mark.parametrize('name, value', (('noise_scale', 1e39), ('drift_scale', np.nan), ('retention', np.inf)))
def test_observation_noise_refuses_a_parameter_not_finite_in_the_sim_precision(name, value):
    """1e39 is finite in float64 but overflows a float32 Sim; it and NaN or inf are refused when the options
    attach, naming the parameter, instead of turning every reading into NaN."""
    parameters = dict(noise_scale=.01, drift_scale=.001, retention=.9, bounds=(-4, 4))
    parameters[name] = value
    with pytest.raises(ValueError, match=name):
        Sim(SCENE, NENV, 'reference', np.float32, options=(sensors.Options(observation_noise=parameters),))


def test_observation_noise_operator_refuses_a_nonfinite_scale():
    frame = np.zeros((1, 2), np.float32)
    channel = np.ones(2)
    with pytest.raises(ValueError, match='noise_scale'):
        ops.reference('observation_noise')(frame, frame, frame, frame, 1e39 * channel, channel, channel,
                                           np.tile((-1., 1.), (2, 1)), np.ones(2, np.bool_), np.zeros(1, np.bool_))
