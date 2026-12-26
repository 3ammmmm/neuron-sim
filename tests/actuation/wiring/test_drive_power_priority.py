import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_drive_lag import case, entry, projected


def test_drive_power_priority_allocates_group_power_in_step():
    constants = dict(group_slots=np.array([[0, 2], [1, -1]]), drive_budget=np.float32(.05),
                     minimum_power=np.float32(.01), priority=np.array([2, 1, 1]))
    before = entry()
    sim = case(actuation.Options(inserts=(ops.Use('drive_power_priority', **constants),)))
    sim.step()
    expected = ops.reference('drive_power_priority')(before['actuator_moment'], before['qvel'],
                                                     before['actuator_force'], **constants)
    state = sim.solver('actuation').read()
    assert_array_equal(state['drive_power_priority_allocated_power'], expected.allocated_power)
    assert_array_equal(state['drive_power_priority_unmet_power'], expected.unmet_power)
    assert_array_equal(state['drive_power_priority_group_used'], expected.group_used)
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], expected.actuator_force)
    assert_array_equal(after['qfrc_actuator'], projected(before, expected.actuator_force))
