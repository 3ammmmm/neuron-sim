import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_actuator_antagonistic import loads
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case, entry, projected

GEAR = np.array([2, 1, -1.5], np.float32)
ROTOR = np.array([.05, .1, .08], np.float32)
STIFFNESS = np.array([40, 30, 50], np.float32)
DAMPING = np.array([.5, .4, .6], np.float32)
MOTOR = np.array([[-3, 3], [-2, 2], [-4, 4]], np.float32)


def load_side(before, extra):
    """Actuator-coordinate load: inverse inertia J M^-1 J^T (diagonal) and the applied force of equal acceleration."""
    moment = before['actuator_moment']
    inverse = np.linalg.inv(extra['M'])
    invweight = np.maximum(np.einsum('eav,evw,eaw->ea', moment, inverse, moment), 0).astype(np.float32)
    drift = np.einsum('eav,evw,ew->ea', moment, inverse, extra['qfrc_applied'])
    applied = np.divide(drift, invweight, out=np.zeros_like(drift), where=invweight > 0).astype(np.float32)
    return invweight, applied


def test_drive_notch_response_drives_series_elastic_force_in_step():
    constants = dict(gear=GEAR, rotor_inertia=ROTOR, stiffness=STIFFNESS, damping=DAMPING, motor_range=MOTOR,
                     center_hz=np.float32(8), bandwidth_hz=np.float32(3))
    rotor = np.full((NENV, 3), .2, np.float32)
    deflection = np.full((NENV, 3), .01, np.float32)
    history = np.full((NENV, 3, 4), .1, np.float32)
    before, extra = entry(), loads()
    sim = case(actuation.Options(inserts=(ops.Use('drive_notch_response', **constants),),
                                 initial={'drive_notch_response_rotor_velocity': rotor,
                                          'drive_notch_response_deflection': deflection,
                                          'drive_notch_response_history': history}))
    sim.step()
    invweight, applied = load_side(before, extra)
    expected = ops.reference('drive_notch_response')(
        rotor, deflection, extra['actuator_velocity'], before['actuator_force'], applied, invweight, TIMESTEP,
        GEAR, ROTOR, STIFFNESS, DAMPING, MOTOR, center_hz=constants['center_hz'],
        bandwidth_hz=constants['bandwidth_hz'], history=history)
    state = sim.solver('actuation').read()
    np.testing.assert_allclose(state['drive_notch_response_rotor_velocity'], expected.rotor_velocity, rtol=1e-5,
                               atol=1e-6)
    np.testing.assert_allclose(state['drive_notch_response_deflection'], expected.deflection, rtol=1e-5, atol=1e-6)
    assert_array_equal(state['drive_notch_response_history'], expected.history)
    assert_array_equal(state['drive_notch_response_filtered'], expected.filtered_ctrl)
    after = sim.read('actuator_force', 'qfrc_actuator')
    np.testing.assert_allclose(after['actuator_force'], expected.qfrc_actuator, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(after['qfrc_actuator'], projected(before, after['actuator_force']), rtol=1e-6,
                               atol=1e-6)
