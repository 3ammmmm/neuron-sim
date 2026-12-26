import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_drive_lag import NENV, case, entry


def test_control_packet_state_selects_ctrl_in_step():
    constants = dict(timeout=np.float32(.5), safe_ctrl=np.array([0, .1, -.1], np.float32))
    held = np.full((NENV, 3), .3, np.float32)
    received = np.array([[0], [3], [3]], np.int32)
    seq = np.array([[0], [4], [2]], np.int32)
    before = entry()
    sim = case(actuation.Options(inserts=(ops.Use('control_packet_state', **constants),),
                                 initial={'control_packet_state_last_ctrl': held,
                                          'control_packet_state_received': received}))
    solver = sim.solver('actuation')
    solver.write(control_packet_state_seq=seq, control_packet_state_arrival=np.zeros((NENV, 1), np.float32),
                 control_packet_state_dropped=np.zeros((NENV, 1), bool))
    time = sim.read('time')['time'].astype(np.float32)
    sim.step()
    expected = ops.reference('control_packet_state')(
        before['ctrl'], seq[:, 0], np.zeros(NENV, np.float32), np.zeros(NENV, bool), time, constants['timeout'],
        np.broadcast_to(constants['safe_ctrl'], (NENV, 3)).copy(), held, received[:, 0] - 1,
        np.zeros(NENV, np.float32))
    state = solver.read()
    assert_array_equal(state['control_packet_state_last_ctrl'], expected.last_ctrl)
    assert_array_equal(state['control_packet_state_received'][:, 0], expected.last_seq + 1)
    assert_array_equal(state['control_packet_state_accepted'][:, 0], expected.accepted)
    assert_array_equal(state['control_packet_state_timed_out'][:, 0], expected.timed_out)
    assert_array_equal(sim.read('ctrl')['ctrl'], before['ctrl'])
    plain = case()
    plain.write(ctrl=expected.ctrl)
    plain.forward()
    assert_array_equal(sim.read('actuator_force')['actuator_force'], plain.read('actuator_force')['actuator_force'])
