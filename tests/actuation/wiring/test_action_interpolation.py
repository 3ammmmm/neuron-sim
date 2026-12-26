import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from neuron_sim.actuation.core.action_interpolation.reference import InterpolationHistory
from tests.actuation.wiring.test_drive_lag import NENV, case, entry


def test_action_interpolation_ramps_ctrl_in_step():
    current = np.full((NENV, 3), .25, np.float32)
    start = np.full((NENV, 1), -.02, np.float32)
    end = np.full((NENV, 1), .03, np.float32)
    before = entry()
    sim = case(actuation.Options(inserts=(ops.Use('action_interpolation', mode='smooth'),),
                                 initial={'action_interpolation_current': current}))
    solver = sim.solver('actuation')
    solver.write(action_interpolation_start=start, action_interpolation_end=end)
    time = sim.read('time')['time'].astype(np.float32)
    sim.step()
    zero, row = np.zeros((NENV, 3), np.float32), np.zeros(NENV, np.float32)
    expected = ops.reference('action_interpolation')(
        current, before['ctrl'], time, start[:, 0], end[:, 0], mode='smooth',
        history=InterpolationHistory(zero, zero, row, row, row))
    state = solver.read()
    assert_array_equal(state['action_interpolation_current'], expected.ctrl)
    assert_array_equal(state['action_interpolation_origin'], expected.history.origin)
    assert_array_equal(state['action_interpolation_segment_end'][:, 0], expected.history.end)
    assert_array_equal(state['action_interpolation_phase'][:, 0], expected.phase)
    assert_array_equal(sim.read('ctrl')['ctrl'], before['ctrl'])
    plain = case()
    plain.write(ctrl=expected.ctrl)
    plain.forward()
    assert_array_equal(sim.read('actuator_force')['actuator_force'], plain.read('actuator_force')['actuator_force'])
