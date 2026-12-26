import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_drive_lag import NENV, RANGES, TIMESTEP, case, entry


def test_action_slew_profile_limits_ctrl_in_step():
    constants = dict(max_rate=np.float32(20), max_accel=np.float32(500))
    history = np.zeros((NENV, 2, 3), np.float32)
    history[:, 1] = .2
    previous_dt = np.full((NENV, 1), TIMESTEP, np.float32)
    before = entry()
    sim = case(actuation.Options(inserts=(ops.Use('action_slew_profile', **constants),),
                                 initial={'action_slew_profile_history': history,
                                          'action_slew_profile_previous_dt': previous_dt}))
    sim.step()
    expected = ops.reference('action_slew_profile')(before['ctrl'], np.full(NENV, TIMESTEP), history,
                                                    previous_dt[:, 0], RANGES, **constants)
    state = sim.solver('actuation').read()
    assert_array_equal(state['action_slew_profile_history'], expected.history)
    assert_array_equal(state['action_slew_profile_previous_dt'][:, 0], expected.previous_dt)
    assert_array_equal(state['action_slew_profile_flags'], expected.flags.astype(np.int32))
    assert_array_equal(sim.read('ctrl')['ctrl'], before['ctrl'])
    plain = case()
    plain.write(ctrl=expected.ctrl)
    plain.forward()
    assert_array_equal(sim.read('actuator_force')['actuator_force'], plain.read('actuator_force')['actuator_force'])
