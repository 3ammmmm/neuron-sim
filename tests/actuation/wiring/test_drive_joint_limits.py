import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case, entry, projected


def test_drive_joint_limits_projects_force_requests_in_step():
    slots = np.array([[0, 2], [1, -1]])
    constants = dict(rise=np.float32(40), fall=np.float32(60), drive_budget=np.array([.4, 2], np.float32),
                     regen_budget=np.array([.2, 2], np.float32))
    previous = np.random.default_rng(103).uniform(-.5, .5, (NENV, 3)).astype(np.float32)
    before = entry()
    sim = case(actuation.Options(inserts=(ops.Use('drive_joint_limits', group_slots=slots, **constants),),
                                 initial={'drive_joint_limits_previous': previous}))
    sim.step()
    c = constants
    expected = ops.reference('drive_joint_limits')(
        before['actuator_moment'], before['qvel'], previous, before['actuator_force'], TIMESTEP, c['rise'], c['fall'],
        slots, c['drive_budget'], c['regen_budget'])
    state = sim.solver('actuation').read()
    assert_array_equal(state['drive_joint_limits_previous'], expected.history)
    assert_array_equal(state['drive_joint_limits_drive_used'], expected.drive_used)
    assert_array_equal(state['drive_joint_limits_regen_used'], expected.regen_used)
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], expected.actuator_force)
    assert_array_equal(after['qfrc_actuator'], projected(before, expected.actuator_force))
