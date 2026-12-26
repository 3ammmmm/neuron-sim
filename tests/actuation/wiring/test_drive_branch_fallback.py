import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_drive_lag import NENV, case, entry, projected


def test_drive_branch_fallback_shares_torque_among_branches_in_step():
    actuators = np.array([0, 2])
    constants = dict(branches=2, positive_capacity=np.array([.6, .4], np.float32),
                     negative_capacity=np.array([.5, .5], np.float32), weight=np.array([2, 1], np.float32),
                     recovery_step=np.float32(.25))
    rng = np.random.default_rng(101)
    lost = rng.choice(np.array([0, .5, 1], np.float32), (NENV, 2, 2))
    failed = np.zeros((NENV, 2, 2), dtype=bool)
    failed[1, 0, 1] = failed[2, 1, 0] = True
    before = entry()
    sim = case(actuation.Options(inserts=(ops.Use('drive_branch_fallback', actuators=actuators, **constants),),
                                 initial={'drive_branch_fallback_lost': lost}))
    solver = sim.solver('actuation')
    solver.write(drive_branch_fallback_failed=failed)
    sim.step()
    c = constants
    expected = ops.reference('drive_branch_fallback')(
        before['actuator_force'][:, actuators], ~failed, c['positive_capacity'], c['negative_capacity'], c['weight'],
        recovery=1 - lost, recovery_step=c['recovery_step'])
    state = solver.read()
    assert_array_equal(state['drive_branch_fallback_lost'], 1 - expected.recovery)
    assert_array_equal(state['drive_branch_fallback_branch_torque'], expected.branch_torque)
    assert_array_equal(state['drive_branch_fallback_unmet'], expected.unmet)
    force = before['actuator_force'].copy()
    force[:, actuators] = expected.shaft_torque
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], force)
    assert_array_equal(after['qfrc_actuator'], projected(before, force))
