import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case, entry, projected
from tests.actuation.wiring.test_motor_current import MOTOR


def test_actuator_flux_feedback_derates_flux_with_temperature_in_step():
    nu = 3
    motor = dict(resistance=MOTOR['resistance'], inductance=MOTOR['inductance'],
                 voltage_limit=np.full(nu, 3, np.float32), current_limit=np.full(nu, 2, np.float32),
                 nominal_flux=np.array([.5, .3, .4], np.float32), reference_temperature=np.full(nu, 20, np.float32),
                 temperature_coeff=np.full(nu, -.001, np.float32), demag_onset=np.full(nu, 120, np.float32),
                 demag_coeff=np.full(nu, .004, np.float32))
    flux_range = np.array([[0, .6], [0, .4], [.1, .5]], np.float32)
    temperature = np.array([[25, 60, 130], [100, 140, 20], [20, 20, 160]], np.float32)
    previous = np.random.default_rng(17).uniform(-.5, .5, (NENV, nu)).astype(np.float32)
    before = entry()
    sim = case(actuation.Options(inserts=(ops.Use('actuator_flux_feedback', flux_range=flux_range, **motor),),
                                 initial={'actuator_flux_feedback_current': previous}))
    solver = sim.solver('actuation')
    solver.write(actuator_flux_feedback_temperature=temperature)
    sim.step()
    expected = ops.reference('actuator_flux_feedback')(
        before['actuator_moment'], before['qvel'], before['actuator_force'], previous, temperature,
        np.ones((NENV, nu), np.float32), TIMESTEP, flux_range=flux_range, **motor)
    state = solver.read()
    assert_array_equal(state['actuator_flux_feedback_current'], expected.history)
    assert_array_equal(state['actuator_flux_feedback_flux_loss'], np.float32(1) - expected.retention)
    assert_array_equal(state['actuator_flux_feedback_flux'], expected.flux)
    assert_array_equal(state['actuator_flux_feedback_shaft_power'], expected.shaft_power)
    assert_array_equal(state['actuator_flux_feedback_copper_loss'], expected.copper_loss)
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], expected.actuator_force)
    assert_array_equal(after['qfrc_actuator'], projected(before, expected.actuator_force))
