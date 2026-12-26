import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case, entry, projected
from tests.actuation.wiring.test_motor_current import MOTOR


def test_motor_power_off_brakes_or_opens_switched_off_windings_in_step():
    constants = dict(MOTOR, bus_voltage=np.float32(2), terminal_mode=np.array([0, 1, 1]))
    previous = np.random.default_rng(5).uniform(-.5, .5, (NENV, 3)).astype(np.float32)
    off = np.array([[False, False, False], [True, True, False], [True, False, True]])
    before = entry()
    sim = case(actuation.Options(inserts=(ops.Use('motor_power_off', **constants),),
                                 initial={'motor_power_off_current': previous}))
    solver = sim.solver('actuation')
    solver.write(motor_power_off_off=off)
    sim.step()
    expected = ops.reference('motor_power_off')(
        before['actuator_moment'], before['qvel'], before['actuator_force'], previous, TIMESTEP,
        constants['resistance'], constants['inductance'], constants['torque_constant'], constants['bus_voltage'],
        ~off, constants['terminal_mode'])
    state = solver.read()
    assert_array_equal(state['motor_power_off_current'], expected.history)
    assert_array_equal(state['motor_power_off_mechanical_work'], expected.mechanical_work)
    assert_array_equal(state['motor_power_off_copper_loss'], expected.copper_loss)
    assert_array_equal(state['motor_power_off_supplied_energy'], expected.supplied_energy)
    assert_array_equal(state['motor_power_off_returned_energy'], expected.returned_energy)
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], expected.actuator_force)
    assert_array_equal(after['qfrc_actuator'], projected(before, expected.actuator_force))
