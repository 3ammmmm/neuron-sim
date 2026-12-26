import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_drive_lag import NENV, RANGES, TIMESTEP, case, entry, projected


def test_actuator_second_order_replaces_actuation():
    omega, damping = np.array([30, 20, 50], np.float32), np.array([.5, 1, 2], np.float32)
    gain, bias = np.array([4, 2, 3], np.float32), np.array([0, 0, .5], np.float32)
    act_dot = np.array([[.1, 0, -.2]] * NENV, np.float32)
    before = entry()
    sim = case(actuation.Options(drive=ops.Use('actuator_second_order', omega=omega, damping=damping, gain=gain,
                                               bias=bias),
                                 initial={'actuator_second_order_act_dot': act_dot}))
    sim.step()
    expected = ops.reference('actuator_second_order')(before['act'], act_dot, before['ctrl'], TIMESTEP, omega,
                                                      damping, RANGES, gain, bias, before['actuator_moment'])
    after = sim.read('act', 'ctrl', 'actuator_force', 'qfrc_actuator')
    assert_array_equal(after['act'], expected.act)
    assert_array_equal(after['actuator_force'], expected.actuator_force)
    assert_array_equal(after['qfrc_actuator'], projected(before, expected.actuator_force))
    np.testing.assert_allclose(after['qfrc_actuator'], expected.qfrc_actuator, rtol=1e-6, atol=1e-6)
    assert_array_equal(sim.solver('actuation').read()['actuator_second_order_act_dot'], expected.act_dot)
    assert_array_equal(after['ctrl'], before['ctrl'])
