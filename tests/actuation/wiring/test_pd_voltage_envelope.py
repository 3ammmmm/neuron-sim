import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case
from tests.actuation.wiring.test_implicit_pd import joint_inputs, law, start


def test_pd_voltage_envelope_limits_force_by_winding_in_step():
    name = 'pd_voltage_envelope'
    inputs = joint_inputs(name)
    current = np.random.default_rng(97).uniform(-.5, .5, (NENV, 2)).astype(np.float32)
    inputs[f'{name}_current'] = current
    constants = dict(resistance=np.float32(2), inductance=np.array([.001, 0], np.float32),
                     torque_constant=np.float32(.8), voltage_limit=np.float32(6), current_limit=np.float32(1.5))
    before = start()
    sim = case(law(name, inputs, **constants))
    sim.step()
    result = ops.reference(name)(
        before['M'], before['qpos'], before['qvel'], inputs[f'{name}_target_qpos'], inputs[f'{name}_target_qvel'],
        inputs[f'{name}_kp'], inputs[f'{name}_kd'], before['qfrc_applied'] + before['qfrc_actuator'], TIMESTEP,
        current, **constants)
    state = sim.solver('actuation').read()
    for field in ('back_emf', 'voltage', 'force_min', 'force_max', 'electrical_power', 'electrical_work', 'current'):
        assert_array_equal(state[f'{name}_{field}'], getattr(result, field))
    assert_array_equal(state[f'{name}_force'], result.actuator_force)
    assert_array_equal(sim.read('qfrc_actuator')['qfrc_actuator'], before['qfrc_actuator'] + result.actuator_force)
