import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case, entry, projected

MOTOR = dict(resistance=np.array([1.5, 2, 1], np.float32), inductance=np.array([.02, 0, .005], np.float32),
             torque_constant=np.array([.5, .3, .4], np.float32))


def test_motor_current_drives_winding_from_law_voltage_in_step():
    constants = dict(MOTOR, voltage_limit=np.array([2, 3, 2], np.float32),
                     current_limit=np.array([1.5, 1, 2], np.float32))
    previous = np.random.default_rng(3).uniform(-.5, .5, (NENV, 3)).astype(np.float32)
    before = entry()
    sim = case(actuation.Options(inserts=(ops.Use('motor_current', **constants),),
                                 initial={'motor_current_current': previous}))
    sim.step()
    expected = ops.reference('motor_current')(before['actuator_moment'], before['qvel'], before['actuator_force'],
                                              previous, TIMESTEP, *constants.values())
    solver = sim.solver('actuation')
    state = solver.read()
    assert_array_equal(state['motor_current_current'], expected.history)
    assert_array_equal(state['motor_current_power'], expected.electrical_power)
    assert_array_equal(state['motor_current_loss'], expected.copper_loss)
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], expected.actuator_force)
    assert_array_equal(after['qfrc_actuator'], projected(before, expected.actuator_force))
    solver.reset()
    assert_array_equal(solver.read('motor_current_current')['motor_current_current'], previous)
