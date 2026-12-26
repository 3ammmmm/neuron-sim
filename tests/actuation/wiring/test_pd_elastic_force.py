import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case
from tests.actuation.wiring.test_implicit_pd import law, start


def test_pd_elastic_force_adds_spring_force_and_carries_rotors_in_step():
    name = 'pd_elastic_force'
    rng = np.random.default_rng(31)
    rotors = (NENV, 3)
    inputs = {f'{name}_target_force': rng.uniform(-2, 2, rotors).astype(np.float32),
              f'{name}_kp': rng.uniform(0, 2, rotors).astype(np.float32),
              f'{name}_kd': rng.uniform(0, .5, rotors).astype(np.float32),
              f'{name}_rotor_velocity': rng.uniform(-1, 1, rotors).astype(np.float32),
              f'{name}_deflection': rng.uniform(-.05, .05, rotors).astype(np.float32)}
    constants = dict(axis=np.array([0, 1, 0]), gear=np.array([2, -1, 1.5], np.float32),
                     rotor_inertia=np.array([.1, .05, .2], np.float32), stiffness=np.array([50, 30, 40], np.float32),
                     damping=np.array([1, .5, 2], np.float32), torque_min=np.float32(-3), torque_max=np.float32(3),
                     ki=np.float32(.5), integral_min=np.float32(-1), integral_max=np.float32(1))
    before = start()
    sim = case(law(name, inputs, **constants))
    sim.step()
    result = ops.reference(name)(
        before['M'], before['qvel'], before['qfrc_applied'] + before['qfrc_actuator'],
        inputs[f'{name}_rotor_velocity'], inputs[f'{name}_deflection'], constants['axis'], constants['gear'],
        constants['rotor_inertia'], constants['stiffness'], constants['damping'], inputs[f'{name}_target_force'],
        inputs[f'{name}_kp'], inputs[f'{name}_kd'], TIMESTEP, torque_min=constants['torque_min'],
        torque_max=constants['torque_max'], integral=np.zeros(rotors, np.float32), ki=constants['ki'],
        integral_min=constants['integral_min'], integral_max=constants['integral_max'])
    state = sim.solver('actuation').read()
    assert_array_equal(state[f'{name}_rotor_velocity'], result.rotor_velocity)
    assert_array_equal(state[f'{name}_deflection'], result.deflection)
    assert_array_equal(state[f'{name}_integral'], result.next_integral)
    assert_array_equal(state[f'{name}_motor_torque'], result.motor_torque)
    assert_array_equal(state[f'{name}_saturated'], result.saturated)
    assert_array_equal(state[f'{name}_force'], result.qfrc_actuator)
    assert_array_equal(sim.read('qfrc_actuator')['qfrc_actuator'], before['qfrc_actuator'] + result.qfrc_actuator)
