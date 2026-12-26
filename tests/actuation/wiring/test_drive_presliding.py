import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case, entry, projected


def test_drive_presliding_subtracts_friction_in_step():
    constants = dict(stiffness=np.array([200, 150, 300], np.float32),
                     static_friction=np.array([.4, .3, .5], np.float32),
                     dynamic_friction=np.array([.3, .2, .4], np.float32),
                     stribeck_velocity=np.array([.1, .2, .1], np.float32),
                     viscous=np.array([.05, .02, .01], np.float32))
    displacement = np.full((NENV, 3), 1e-3, np.float32)
    before = entry()
    sim = case(actuation.Options(inserts=(ops.Use('drive_presliding', **constants),),
                                 initial={'drive_presliding_displacement': displacement}))
    sim.step()
    expected = ops.reference('drive_presliding')(before['actuator_moment'], before['qvel'], before['actuator_force'],
                                                 displacement, TIMESTEP, *constants.values())
    solver = sim.solver('actuation')
    state = solver.read()
    assert_array_equal(state['drive_presliding_displacement'], expected.displacement)
    assert_array_equal(state['drive_presliding_friction_force'], expected.friction_force)
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], expected.actuator_force)
    assert_array_equal(after['qfrc_actuator'], projected(before, expected.actuator_force))
    solver.reset()
    assert_array_equal(solver.read('drive_presliding_displacement')['drive_presliding_displacement'], displacement)
