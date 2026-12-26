import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from neuron_sim.actuation.drives.dual_encoder_elastic.reference import EncoderState
from tests.actuation.wiring.test_actuator_antagonistic import loads
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case, entry, projected
from tests.actuation.wiring.test_drive_notch_response import DAMPING, GEAR, MOTOR, ROTOR, STIFFNESS, load_side


def test_dual_encoder_elastic_feeds_back_load_in_step():
    zero = np.zeros((3, 2), np.float32)
    gain = np.array([.5, .3, .4], np.float32)
    constants = dict(zero=zero, gain=gain, gear=GEAR, rotor_inertia=ROTOR, stiffness=STIFFNESS, damping=DAMPING,
                     motor_range=MOTOR)
    previous_angle = np.full((NENV, 3, 2), .1, np.float32)
    previous_time = np.zeros((NENV, 3, 2), np.float32)
    inputs = dict(dual_encoder_elastic_angle=np.full((NENV, 3, 2), .12, np.float32),
                  dual_encoder_elastic_stamp=np.full((NENV, 3, 2), .01, np.float32),
                  dual_encoder_elastic_fresh=np.ones((NENV, 3, 2), bool),
                  dual_encoder_elastic_target_load=np.full((NENV, 3), .7, np.float32))
    before, extra = entry(), loads()
    sim = case(actuation.Options(
        inserts=(ops.Use('dual_encoder_elastic', **constants),),
        initial={'dual_encoder_elastic_encoder_angle': previous_angle,
                 'dual_encoder_elastic_encoder_time': previous_time,
                 'dual_encoder_elastic_encoder_paired': np.ones((NENV, 3), bool),
                 'dual_encoder_elastic_started': np.ones((NENV, 1), bool)}))
    solver = sim.solver('actuation')
    solver.write(**inputs)
    sim.step()
    invweight, applied = load_side(before, extra)
    zeros = np.zeros((NENV, 3), np.float32)
    expected = ops.reference('dual_encoder_elastic')(
        inputs['dual_encoder_elastic_angle'], inputs['dual_encoder_elastic_stamp'],
        inputs['dual_encoder_elastic_fresh'], zero, zeros, zeros, extra['actuator_velocity'],
        before['actuator_force'], inputs['dual_encoder_elastic_target_load'], gain, applied, invweight, TIMESTEP,
        GEAR, ROTOR, STIFFNESS, DAMPING, MOTOR, EncoderState(previous_angle, previous_time, np.ones((NENV, 3), bool)))
    state = solver.read()
    assert_array_equal(state['dual_encoder_elastic_encoder_angle'], expected.observation.state.angle)
    assert_array_equal(state['dual_encoder_elastic_observed_valid'], expected.observation.valid)
    np.testing.assert_allclose(state['dual_encoder_elastic_unlimited'], expected.unlimited, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(state['dual_encoder_elastic_deflection'], expected.response.deflection, rtol=1e-5,
                               atol=1e-6)
    after = sim.read('actuator_force', 'qfrc_actuator')
    np.testing.assert_allclose(after['actuator_force'], expected.response.qfrc_actuator, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(after['qfrc_actuator'], projected(before, after['actuator_force']), rtol=1e-6,
                               atol=1e-6)
