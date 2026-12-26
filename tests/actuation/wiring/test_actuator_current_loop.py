import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case, entry, projected
from tests.actuation.wiring.test_motor_current import MOTOR


def test_actuator_current_loop_tracks_law_current_in_step():
    limits = dict(voltage_limit=np.array([2, 3, 2], np.float32), current_limit=np.array([1.5, 1, 2], np.float32))
    gains = dict(bus_voltage=np.float32(2.5), kp=np.float32(4), ki=np.float32(50), backcalc=np.float32(10))
    rng = np.random.default_rng(13)
    current = rng.uniform(-.5, .5, (NENV, 3)).astype(np.float32)
    integral = rng.uniform(-.2, .2, (NENV, 3)).astype(np.float32)
    before = entry()
    sim = case(actuation.Options(inserts=(ops.Use('actuator_current_loop', **MOTOR, **limits, **gains),),
                                 initial={'actuator_current_loop_current': current,
                                          'actuator_current_loop_integral': integral}))
    sim.step()
    target = before['actuator_force'] / MOTOR['torque_constant']
    expected = ops.reference('actuator_current_loop')(
        before['actuator_moment'], before['qvel'], target, current, integral, TIMESTEP, MOTOR['resistance'],
        MOTOR['inductance'], MOTOR['torque_constant'], limits['voltage_limit'], limits['current_limit'],
        gains['bus_voltage'], gains['kp'], gains['ki'], gains['backcalc'], np.asarray(True))
    state = sim.solver('actuation').read()
    assert_array_equal(state['actuator_current_loop_current'], expected.current)
    assert_array_equal(state['actuator_current_loop_integral'], expected.next_integral)
    assert_array_equal(state['actuator_current_loop_voltage'], expected.voltage)
    assert_array_equal(state['actuator_current_loop_saturated'], expected.saturated)
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], expected.actuator_force)
    assert_array_equal(after['qfrc_actuator'], projected(before, expected.actuator_force))
