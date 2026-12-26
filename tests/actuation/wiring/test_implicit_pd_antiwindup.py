import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case
from tests.actuation.wiring.test_implicit_pd import joint_inputs, law, start


def test_implicit_pd_antiwindup_adds_force_and_carries_integral_in_step():
    name = 'implicit_pd_antiwindup'
    inputs = joint_inputs(name, enabled=[True, True])
    integral = np.array([[.5, -.2], [-1.5, .3], [0, 1]], np.float32)[:NENV]
    inputs[f'{name}_ki'] = np.full((NENV, 2), 3, np.float32)
    inputs[f'{name}_integral'] = integral
    constants = dict(integral_min=np.float32(-1), integral_max=np.float32(1), backcalc=np.float32(2),
                     force_min=np.float32(-3), force_max=np.float32(3))
    before = start()
    sim = case(law(name, inputs, **constants))
    sim.step()
    result = ops.reference(name)(
        before['M'], before['qpos'], before['qvel'], inputs[f'{name}_target_qpos'], inputs[f'{name}_target_qvel'],
        inputs[f'{name}_kp'], inputs[f'{name}_kd'], before['qfrc_applied'] + before['qfrc_actuator'], TIMESTEP,
        integral, inputs[f'{name}_ki'], constants['integral_min'], constants['integral_max'],
        backcalc=constants['backcalc'], force_min=constants['force_min'], force_max=constants['force_max'],
        enabled=inputs[f'{name}_enabled'])
    state = sim.solver('actuation').read()
    assert_array_equal(state[f'{name}_integral'], result.next_integral)
    assert_array_equal(state[f'{name}_force'], result.actuator_force)
    assert_array_equal(state[f'{name}_unlimited_force'], result.unlimited_force)
    assert_array_equal(state[f'{name}_saturated'], result.saturated)
    assert_array_equal(sim.read('qfrc_actuator')['qfrc_actuator'], before['qfrc_actuator'] + result.actuator_force)
