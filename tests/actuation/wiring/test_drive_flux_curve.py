import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case, entry, projected


def test_drive_flux_curve_advances_saturating_flux_in_step():
    constants = dict(resistance=np.float32(1.5), current_table=np.array([-4, -1, 1, 4], np.float32),
                     flux_table=np.array([-.08, -.05, .05, .08], np.float32), emf_constant=np.float32(.05),
                     torque_constant=np.float32(.05))
    flux = np.random.default_rng(29).uniform(-.04, .04, (NENV, 3)).astype(np.float32)
    before = entry()
    sim = case(actuation.Options(inserts=(ops.Use('drive_flux_curve', **constants),),
                                 initial={'drive_flux_curve_flux': flux}))
    sim.step()
    expected = ops.reference('drive_flux_curve')(
        before['actuator_moment'], before['qvel'], flux, before['actuator_force'], constants['resistance'],
        constants['current_table'], constants['flux_table'], TIMESTEP, constants['emf_constant'],
        constants['torque_constant'])
    state = sim.solver('actuation').read()
    assert_array_equal(state['drive_flux_curve_flux'], expected.flux)
    assert_array_equal(state['drive_flux_curve_current'], expected.current)
    assert_array_equal(state['drive_flux_curve_magnetic_energy'], expected.magnetic_energy)
    assert_array_equal(state['drive_flux_curve_bad'][:, 0], expected.bad_env)
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], expected.actuator_force)
    assert_array_equal(after['qfrc_actuator'], projected(before, expected.actuator_force))
