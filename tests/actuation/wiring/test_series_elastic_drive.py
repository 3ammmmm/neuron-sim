import numpy as np

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_actuator_antagonistic import loads
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case, entry, projected
from tests.actuation.wiring.test_drive_notch_response import DAMPING, GEAR, MOTOR, ROTOR, STIFFNESS, load_side


def test_series_elastic_drive_transmits_spring_force_in_step():
    constants = dict(gear=GEAR, rotor_inertia=ROTOR, stiffness=STIFFNESS, damping=DAMPING, motor_range=MOTOR)
    rotor = np.full((NENV, 3), .3, np.float32)
    deflection = np.full((NENV, 3), -.02, np.float32)
    before, extra = entry(), loads()
    sim = case(actuation.Options(inserts=(ops.Use('series_elastic_drive', **constants),),
                                 initial={'series_elastic_drive_rotor_velocity': rotor,
                                          'series_elastic_drive_deflection': deflection}))
    sim.step()
    invweight, applied = load_side(before, extra)
    expected = ops.reference('series_elastic_drive')(
        rotor, deflection, extra['actuator_velocity'], before['actuator_force'], applied, invweight, TIMESTEP,
        GEAR, ROTOR, STIFFNESS, DAMPING, MOTOR)
    state = sim.solver('actuation').read()
    for field, value in (('rotor_velocity', expected.rotor_velocity), ('deflection', expected.deflection),
                         ('motor_torque', expected.motor_torque), ('load_velocity', expected.qvel)):
        np.testing.assert_allclose(state[f'series_elastic_drive_{field}'], value, rtol=1e-5, atol=1e-6)
    after = sim.read('actuator_force', 'qfrc_actuator')
    np.testing.assert_allclose(after['actuator_force'], expected.qfrc_actuator, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(after['qfrc_actuator'], projected(before, after['actuator_force']), rtol=1e-6,
                               atol=1e-6)
