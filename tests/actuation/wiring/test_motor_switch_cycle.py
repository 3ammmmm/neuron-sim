import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case, entry, projected
from tests.actuation.wiring.test_motor_current import MOTOR


def test_motor_switch_cycle_averages_pwm_torque_in_step():
    constants = dict(MOTOR, period=np.float32(.004), duty=np.array([.25, .5, .9], np.float32))
    rng = np.random.default_rng(9)
    previous = rng.uniform(-.5, .5, (NENV, 3)).astype(np.float32)
    phase = rng.uniform(0, .004, (NENV, 3)).astype(np.float32)
    before = entry()
    sim = case(actuation.Options(inserts=(ops.Use('motor_switch_cycle', **constants),),
                                 initial={'motor_switch_cycle_current': previous, 'motor_switch_cycle_phase': phase}))
    sim.step()
    shape = (NENV, 3)
    expected = ops.reference('motor_switch_cycle')(
        before['actuator_moment'], before['qvel'], before['actuator_force'], previous, TIMESTEP,
        constants['resistance'], constants['inductance'], constants['torque_constant'],
        np.full(shape, constants['period'], np.float32), phase, np.array(np.broadcast_to(constants['duty'], shape)))
    state = sim.solver('actuation').read()
    assert_array_equal(state['motor_switch_cycle_current'], expected.current)
    assert_array_equal(state['motor_switch_cycle_phase'], expected.phase)
    assert_array_equal(state['motor_switch_cycle_electrical_work'], expected.electrical_work)
    assert_array_equal(state['motor_switch_cycle_copper_loss'], expected.copper_loss)
    assert_array_equal(state['motor_switch_cycle_over_budget'], expected.over_budget)
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], expected.actuator_force)
    assert_array_equal(after['qfrc_actuator'], projected(before, expected.actuator_force))
