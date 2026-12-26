import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.actuation.pd.pd_async_measurement.reference import Samples
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case
from tests.actuation.wiring.test_implicit_pd import joint_inputs, law, start


def test_pd_async_measurement_fuses_packets_and_adds_force_in_step():
    name = 'pd_async_measurement'
    rng = np.random.default_rng(29)
    inputs = joint_inputs(name, enabled=[True, True])
    packets = {}
    for stream in ('position', 'velocity'):
        packets[f'{name}_{stream}_value'] = rng.uniform(-.3, .3, (NENV, 2, 2, 2)).astype(np.float32)
        packets[f'{name}_{stream}_time'] = rng.choice(np.array([-.03, -.01, 0, .02], np.float32), (NENV, 2, 2, 2))
        packets[f'{name}_{stream}_confidence'] = rng.uniform(.2, 1, (NENV, 2, 2, 2)).astype(np.float32)
        packets[f'{name}_{stream}_valid'] = rng.uniform(size=(NENV, 2, 2, 2)) > .2
    inputs.update(packets)
    constants = dict(sources=2, packets=2, position_max_age=np.float32(.02), velocity_max_age=np.float32(.05),
                     force_min=np.float32(-3), force_max=np.float32(3))
    before = start()
    sim = case(law(name, inputs, **constants))
    sim.step()
    streams = [Samples(*(packets[f'{name}_{stream}_{field}'] for field in ('value', 'time', 'confidence', 'valid')),
                       constants[f'{stream}_max_age']) for stream in ('position', 'velocity')]
    result = ops.reference(name)(
        before['M'], *streams, before['time'], inputs[f'{name}_target_qpos'], inputs[f'{name}_target_qvel'],
        inputs[f'{name}_kp'], inputs[f'{name}_kd'], before['qfrc_applied'] + before['qfrc_actuator'], TIMESTEP,
        constants['force_min'], constants['force_max'], inputs[f'{name}_enabled'])
    state = sim.solver('actuation').read()
    for field in ('qpos', 'qvel', 'qpos_valid', 'qvel_valid', 'unlimited_force'):
        assert_array_equal(state[f'{name}_{field}'], getattr(result, field))
    assert_array_equal(state[f'{name}_force'], result.actuator_force)
    for stream, held in zip(('position', 'velocity'), result.state, strict=True):
        for field in ('value', 'time', 'confidence'):
            assert_array_equal(state[f'{name}_{stream}_held_{field}'], getattr(held, field))
    assert_array_equal(sim.read('qfrc_actuator')['qfrc_actuator'], before['qfrc_actuator'] + result.actuator_force)
