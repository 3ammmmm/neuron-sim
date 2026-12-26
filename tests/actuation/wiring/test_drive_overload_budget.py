import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case, entry, projected
from tests.actuation.wiring.test_motor_current import MOTOR


def test_drive_overload_budget_limits_current_above_rating_in_step():
    constant = MOTOR['torque_constant']
    capacity = np.array([1, .5, 2], np.float32)
    constants = dict(rated_current=np.array([.5, 1, .8], np.float32), peak_current=np.array([2, 3, 2.5], np.float32),
                     recovery=np.float32(.5))
    spent = np.random.default_rng(59).uniform(0, 1, (NENV, 3)).astype(np.float32) * capacity
    before = entry()
    sim = case(actuation.Options(inserts=(ops.Use('drive_overload_budget', capacity=capacity,
                                                  torque_constant=constant, **constants),),
                                 initial={'drive_overload_budget_spent': spent}))
    solver = sim.solver('actuation')
    sim.step()
    expected = ops.reference('drive_overload_budget')(
        capacity - spent, before['actuator_force'] / constant, TIMESTEP, capacity=capacity,
        torque_constant=constant, enabled=np.asarray(True), **constants)
    state = solver.read()
    assert_array_equal(state['drive_overload_budget_spent'], capacity - expected.budget)
    assert_array_equal(state['drive_overload_budget_current_limit'], expected.current_limit)
    assert_array_equal(state['drive_overload_budget_current'], expected.current)
    assert_array_equal(state['drive_overload_budget_limited'], expected.limited)
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], expected.actuator_force)
    assert_array_equal(after['qfrc_actuator'], projected(before, expected.actuator_force))
    solver.reset()
    assert_array_equal(solver.read('drive_overload_budget_spent')['drive_overload_budget_spent'], spent)
