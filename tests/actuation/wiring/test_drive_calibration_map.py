import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_drive_lag import case, entry, projected


def test_drive_calibration_map_replaces_force_law():
    tables = dict(speed_axis=np.array([[-5, 0, 5]], np.float32), command_axis=np.array([[-2, 2]], np.float32),
                  torque=np.array([[[-3, 3], [-2, 2], [-1, 1]]], np.float32),
                  loss=np.array([[[.5, .5], [0, 0], [.4, .6]]], np.float32))
    before = entry()
    sim = case(actuation.Options(drive=ops.Use('drive_calibration_map', map_id=np.int32(0), **tables)))
    sim.step()
    expected = ops.reference('drive_calibration_map')(before['actuator_moment'], before['qvel'], before['ctrl'],
                                                      np.int32(0), *tables.values())
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], expected.actuator_force)
    assert_array_equal(after['qfrc_actuator'], projected(before, expected.actuator_force))
    np.testing.assert_allclose(after['qfrc_actuator'], expected.qfrc_actuator, rtol=1e-6, atol=1e-6)
    assert_array_equal(sim.solver('actuation').read()['drive_calibration_map_loss'], expected.loss_power)
