import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case, entry, projected


def test_drive_torque_ripple_in_step():
    constants = dict(pole_pairs=np.array([4, 4, 2]), initial_phase=np.float32(.3), orders=np.array([[1, 6]] * 3),
                     cogging_amplitude=np.full((3, 2), .05, np.float32), cogging_phase=np.zeros((3, 2), np.float32),
                     current_amplitude=np.full((3, 2), .02, np.float32),
                     current_phase=np.full((3, 2), .1, np.float32))
    current = np.full((NENV, 3), 1.5, np.float32)
    before = entry()
    sim = case(actuation.Options(inserts=(ops.Use('drive_torque_ripple', **constants),)))
    solver = sim.solver('actuation')
    solver.write(drive_torque_ripple_current=current)
    sim.step()
    expected = ops.reference('drive_torque_ripple')(
        before['actuator_moment'], before['qvel'], before['actuator_length'], current, before['actuator_force'],
        timestep=TIMESTEP, **constants)
    state = solver.read()
    assert_array_equal(state['drive_torque_ripple_work'], expected.mechanical_work)
    assert_array_equal(state['drive_torque_ripple_current'], current)
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], expected.actuator_force)
    assert_array_equal(after['qfrc_actuator'], projected(before, expected.actuator_force))
