import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_drive_lag import case, entry, projected


def test_shared_current_limit_projects_currents_in_step():
    constants = dict(lower=np.float32(-3), upper=np.float32(3), torque_constant=np.array([.5, .4, .5], np.float32),
                     group_slots=np.array([[0, 2], [1, -1]]), budget=np.float32(.5))
    before = entry()
    sim = case(actuation.Options(inserts=(ops.Use('shared_current_limit', **constants),)))
    sim.step()
    target = before['actuator_force'] / constants['torque_constant']
    expected = ops.reference('shared_current_limit')(
        before['actuator_moment'], target, constants['lower'], constants['upper'], 1, constants['torque_constant'],
        constants['group_slots'], constants['budget'])
    state = sim.solver('actuation').read()
    assert_array_equal(state['shared_current_limit_current'], expected.current)
    assert_array_equal(state['shared_current_limit_limited'], expected.limited)
    assert_array_equal(state['shared_current_limit_group_load'], expected.group_load)
    assert_array_equal(state['shared_current_limit_group_limited'], expected.group_limited)
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], expected.actuator_force)
    assert_array_equal(after['qfrc_actuator'], projected(before, expected.actuator_force))
