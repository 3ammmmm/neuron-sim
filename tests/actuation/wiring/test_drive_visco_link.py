import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_actuator_antagonistic import loads
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case, entry, projected


def test_drive_visco_link_transmits_maxwell_force_in_step():
    stiffness = np.array([20, 10, 30], np.float32)
    branch = np.array([[40, 5], [30, 0], [50, 15]], np.float32)
    relaxation = np.array([[.05, .5], [.1, 1], [.02, .2]], np.float32)
    constants = dict(stiffness=stiffness, branch_stiffness=branch, relaxation_time=relaxation)
    rng = np.random.default_rng(57)
    strain = rng.uniform(-.01, .01, (NENV, 3, 2)).astype(np.float32)
    position = rng.uniform(-.2, .2, (NENV, 3)).astype(np.float32)
    velocity = rng.uniform(-1, 1, (NENV, 3)).astype(np.float32)
    before, extra = entry(), loads()
    sim = case(actuation.Options(inserts=(ops.Use('drive_visco_link', **constants),),
                                 initial={'drive_visco_link_branch_strain': strain}))
    solver = sim.solver('actuation')
    solver.write(drive_visco_link_drive_position=position, drive_visco_link_drive_velocity=velocity)
    sim.step()
    expected = ops.reference('drive_visco_link')(
        position, before['actuator_length'], velocity, extra['actuator_velocity'], stiffness, branch, relaxation,
        TIMESTEP, strain)
    state = solver.read()
    for field in ('branch_strain', 'stored_energy', 'dissipated_energy'):
        assert_array_equal(state[f'drive_visco_link_{field}'], getattr(expected, field))
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], expected.load_force)
    assert_array_equal(after['qfrc_actuator'], projected(before, expected.load_force))
