import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_drive_lag import case, entry, projected


def test_drive_end_cushion_in_step():
    constants = dict(onset=np.array([[-.05, .05]] * 3, np.float32), stiffness=np.full((3, 2), 100, np.float32),
                     cubic=np.full((3, 2), 10, np.float32), compression=np.full((3, 2), 2, np.float32),
                     rebound=np.ones((3, 2), np.float32))
    before = entry()
    sim = case(actuation.Options(inserts=(ops.Use('drive_end_cushion', **constants),)))
    sim.step()
    expected = ops.reference('drive_end_cushion')(before['actuator_moment'], before['qvel'],
                                                  before['actuator_length'], before['actuator_force'], **constants)
    state = sim.solver('actuation').read()
    assert_array_equal(state['drive_end_cushion_stored_energy'], expected.stored_energy)
    assert_array_equal(state['drive_end_cushion_dissipated_power'], expected.dissipated_power)
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], expected.actuator_force)
    assert_array_equal(after['qfrc_actuator'], projected(before, expected.actuator_force))
