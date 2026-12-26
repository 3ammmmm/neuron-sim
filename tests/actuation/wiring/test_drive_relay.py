import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case, entry, projected


def test_drive_relay_replaces_actuation():
    constants = dict(engage=np.array([.2, .1, .3], np.float32), release=np.array([.1, .05, .1], np.float32),
                     min_dwell=np.array([0, .02, 0], np.float32), tau=np.array([.05, 0, .1], np.float32),
                     gain=np.array([4, 2, 3], np.float32))
    mode = np.array([[1, 0, -1]] * NENV, np.int32)
    elapsed = np.full((NENV, 3), .01, np.float32)
    before = entry()
    sim = case(actuation.Options(drive=ops.Use('drive_relay', **constants),
                                 initial={'drive_relay_mode': mode, 'drive_relay_elapsed': elapsed}))
    sim.step()
    expected = ops.reference('drive_relay')(mode.astype(np.int8), elapsed, before['act'], before['ctrl'],
                                            before['actuator_length'], before['actuator_moment'], TIMESTEP,
                                            *constants.values())
    state = sim.solver('actuation').read()
    after = sim.read('act', 'actuator_force', 'qfrc_actuator')
    assert_array_equal(after['act'], expected.act)
    assert_array_equal(after['actuator_force'], expected.actuator_force)
    assert_array_equal(after['qfrc_actuator'], projected(before, expected.actuator_force))
    np.testing.assert_allclose(after['qfrc_actuator'], expected.qfrc_actuator, rtol=1e-6, atol=1e-6)
    assert_array_equal(state['drive_relay_mode'], expected.mode.astype(np.int32))
    assert_array_equal(state['drive_relay_elapsed'], expected.elapsed)
