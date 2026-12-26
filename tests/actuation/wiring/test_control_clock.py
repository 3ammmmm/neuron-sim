import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from neuron_sim.actuation.core.control_clock.reference import ClockState
from tests.actuation.wiring.test_drive_lag import NENV, case, entry


def test_control_clock_holds_ctrl_in_step():
    period = np.array([1, 2, 3], np.int32)
    phase = np.array([[0], [1], [0]], np.int32)
    last = np.full((NENV, 3), .4, np.float32)
    valid = np.ones((NENV, 1), bool)
    before = entry()
    sim = case(actuation.Options(inserts=(ops.Use('control_clock', period=period),),
                                 initial={'control_clock_period': period[:, None], 'control_clock_phase': phase,
                                          'control_clock_last': last, 'control_clock_valid': valid}))
    solver = sim.solver('actuation')
    solver.write(control_clock_terminated=np.array([[False], [False], [True]]))
    sim.step()
    clock = ClockState(period, phase[:, 0], last, valid[:, 0], np.zeros(NENV, bool))
    expected = ops.reference('control_clock')(before['ctrl'], clock, period=period, active=np.ones(NENV, bool),
                                              terminated=np.array([False, False, True]))
    state = solver.read()
    assert_array_equal(state['control_clock_phase'][:, 0], expected.state.phase)
    assert_array_equal(state['control_clock_last'], expected.state.last)
    assert_array_equal(state['control_clock_frozen'][:, 0], expected.state.frozen)
    assert_array_equal(state['control_clock_accepted'][:, 0], expected.accepted)
    assert_array_equal(sim.read('ctrl')['ctrl'], before['ctrl'])
    plain = case()
    plain.write(ctrl=expected.ctrl)
    plain.forward()
    assert_array_equal(sim.read('actuator_force')['actuator_force'], plain.read('actuator_force')['actuator_force'])
