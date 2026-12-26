import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case, entry, projected


def test_drive_mutual_inductance_couples_winding_currents_in_step():
    windings = np.array([[0, 2]])
    constants = dict(windings=windings, resistance=np.float32(1.5),
                     inductance=np.array([[.02, .005], [.005, .03]], np.float32), emf_constant=np.float32(.4),
                     torque_constant=np.float32(.4))
    current = np.random.default_rng(23).uniform(-.5, .5, (NENV, 1, 2)).astype(np.float32)
    before = entry()
    sim = case(actuation.Options(inserts=(ops.Use('drive_mutual_inductance', current_limit=np.float32(1.5),
                                                  **constants),),
                                 initial={'drive_mutual_inductance_current': current}))
    sim.step()
    expected = ops.reference('drive_mutual_inductance')(
        before['actuator_moment'][:, windings], before['qvel'], current, before['actuator_force'][:, windings],
        constants['resistance'], constants['inductance'], TIMESTEP, constants['emf_constant'],
        constants['torque_constant'], current_limit=np.float32(1.5))
    state = sim.solver('actuation').read()
    assert_array_equal(state['drive_mutual_inductance_current'], expected.current)
    assert_array_equal(state['drive_mutual_inductance_copper_loss'], expected.copper_loss)
    assert_array_equal(state['drive_mutual_inductance_bad'][:, 0], expected.bad_env)
    force = before['actuator_force'].copy()
    force[:, windings] = expected.actuator_force
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], force)
    assert_array_equal(after['qfrc_actuator'], projected(before, force))
