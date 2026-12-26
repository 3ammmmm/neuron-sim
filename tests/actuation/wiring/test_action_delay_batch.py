import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_drive_lag import NENV, RANGES, case, entry


def test_action_delay_batch_delays_ctrl_in_step():
    delay = np.array([0, 1, 2], np.int32)
    gain = np.random.default_rng(9).uniform(.8, 1.2, (NENV, 3)).astype(np.float32)
    bias = np.array([.1, 0, -.1], np.float32)
    queue = np.random.default_rng(10).uniform(-1, 1, (NENV, 3, 3)).astype(np.float32)
    before = entry()
    sim = case(actuation.Options(drive=ops.Use('action_delay_batch', capacity=3, delay=delay, gain=gain, bias=bias),
                                 initial={'action_delay_batch_queue': queue}))
    sim.step()
    effective, history, cursor, bad = ops.reference('action_delay_batch')(
        before['ctrl'], queue, np.zeros(NENV, np.int32), delay, gain, np.broadcast_to(bias, (NENV, 3)), RANGES)
    state = sim.solver('actuation').read()
    assert_array_equal(state['action_delay_batch_queue'], history)
    assert_array_equal(state['action_delay_batch_cursor'][:, 0], cursor)
    assert_array_equal(state['action_delay_batch_bad'][:, 0], bad)
    assert_array_equal(sim.read('ctrl')['ctrl'], before['ctrl'])
    plain = case()
    plain.write(ctrl=effective)
    plain.forward()
    loads = plain.read('actuator_force', 'qfrc_actuator')
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], loads['actuator_force'])
    assert_array_equal(after['qfrc_actuator'], loads['qfrc_actuator'])
