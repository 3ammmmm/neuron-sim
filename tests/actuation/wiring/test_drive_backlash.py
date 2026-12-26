import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_actuator_antagonistic import loads
from tests.actuation.wiring.test_drive_lag import NENV, case, entry, projected


def test_drive_backlash_transmits_flank_force_in_step():
    constants = dict(gap=np.array([.01, .02, 0], np.float32), stiffness=np.array([300, 200, 100], np.float32),
                     damping=np.array([2, 1, .5], np.float32),
                     forcerange=np.array([[-5, 5], [-4, 4], [-3, 3]], np.float32))
    rng = np.random.default_rng(7)
    input_pos = rng.uniform(-.2, .2, (NENV, 3)).astype(np.float32)
    input_vel = rng.uniform(-1, 1, (NENV, 3)).astype(np.float32)
    before, extra = entry(), loads()
    sim = case(actuation.Options(inserts=(ops.Use('drive_backlash', **constants),)))
    solver = sim.solver('actuation')
    solver.write(drive_backlash_input_pos=input_pos, drive_backlash_input_vel=input_vel)
    sim.step()
    expected = ops.reference('drive_backlash')(
        input_pos, before['actuator_length'], input_vel, extra['actuator_velocity'], np.zeros((NENV, 3), np.int32),
        constants['gap'], constants['stiffness'], constants['damping'], constants['forcerange'],
        before['actuator_moment'])
    state = solver.read()
    assert_array_equal(state['drive_backlash_side'], expected.side.astype(np.int32))
    assert_array_equal(state['drive_backlash_deflection'], expected.deflection)
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], expected.actuator_force)
    assert_array_equal(after['qfrc_actuator'], projected(before, expected.actuator_force))
