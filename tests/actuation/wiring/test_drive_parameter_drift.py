import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case, entry, projected


def test_drive_parameter_drift_drifts_motor_parameters_in_step():
    baseline = np.array([[1.5, .5, .01], [2, .3, .02], [1, .4, 0]], np.float32)
    bounds = np.stack([baseline * .5, baseline * 2], axis=-1)
    constants = dict(baseline=baseline, bounds=bounds, tau=np.full((3, 3), .5, np.float32),
                     sigma=np.full((3, 3), .05, np.float32), inductance=np.array([.02, 0, .005], np.float32),
                     voltage_limit=np.array([2, 3, 2], np.float32), current_limit=np.array([1.5, 1, 2], np.float32))
    innovation = np.random.default_rng(37).standard_normal((NENV, 3, 3)).astype(np.float32)
    before = entry()
    sim = case(actuation.Options(inserts=(ops.Use('drive_parameter_drift', **constants),)))
    solver = sim.solver('actuation')
    solver.write(drive_parameter_drift_innovation=innovation)
    sim.step()
    expected = ops.reference('drive_parameter_drift')(
        before['actuator_moment'], before['qvel'], before['actuator_force'], TIMESTEP, constants['baseline'],
        constants['bounds'], constants['tau'], constants['sigma'], constants['inductance'],
        constants['voltage_limit'], constants['current_limit'], innovation.reshape(NENV, 9))
    state = solver.read()
    assert_array_equal(state['drive_parameter_drift_parameters'], expected.history.parameters)
    assert_array_equal(state['drive_parameter_drift_current'], expected.history.current)
    assert_array_equal(state['drive_parameter_drift_primed'], np.ones((NENV, 1), bool))
    assert_array_equal(state['drive_parameter_drift_copper_loss'], expected.copper_loss)
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], expected.actuator_force)
    assert_array_equal(after['qfrc_actuator'], projected(before, expected.actuator_force))
