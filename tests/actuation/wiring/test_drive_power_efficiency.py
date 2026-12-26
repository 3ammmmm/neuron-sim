import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_drive_lag import case, entry, projected


def test_drive_power_efficiency_in_step():
    constants = dict(drive_efficiency=np.float32(.8), regen_efficiency=np.float32(.9))
    before = entry()
    sim = case(actuation.Options(inserts=(ops.Use('drive_power_efficiency', **constants),)))
    sim.step()
    expected = ops.reference('drive_power_efficiency')(before['actuator_moment'], before['qvel'],
                                                       before['actuator_force'], **constants)
    assert_array_equal(sim.solver('actuation').read()['drive_power_efficiency_loss_power'], expected.loss_power)
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], expected.actuator_force)
    assert_array_equal(after['qfrc_actuator'], projected(before, expected.actuator_force))
