import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_actuator_antagonistic import loads
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case, entry, projected
from tests.actuation.wiring.test_motor_current import MOTOR


def test_current_feedback_range_samples_and_drives_windings_in_step():
    settings = dict(thresholds=np.array([[1, 2], [.75, 1.75], [1, 2]], np.float32),
                    zero=np.array([[13, 16], [17, 12], [13, 16]]),
                    gain=np.array([[[6, 8], [2, 3]], [[8, 6], [3, 2]], [[6, 8], [2, 3]]], np.float32),
                    max_code=np.array([31, 29, 31]), kp=np.array([1.25, .875, 1], np.float32),
                    ki=np.array([2, 3, 2], np.float32), voltage_limit=np.array([7, 6, 7], np.float32),
                    resistance=np.array([1, 1.5, 1], np.float32), inductance=np.array([.25, .375, .25], np.float32))
    constant = MOTOR['torque_constant']
    rng = np.random.default_rng(29)
    current = rng.uniform(-2.5, 2.5, (NENV, 3)).astype(np.float32)
    wide = rng.uniform(size=(NENV, 3)) < .5
    integral = rng.uniform(-.5, .5, (NENV, 3)).astype(np.float32)
    before, extra = entry(), loads()
    sim = case(actuation.Options(
        inserts=(ops.Use('current_feedback_range', torque_constant=constant, **settings),),
        initial={'current_feedback_range_current': current, 'current_feedback_range_wide': wide,
                 'current_feedback_range_integral': integral}))
    sim.step()
    expected = ops.reference('current_feedback_range')(
        current, wide, integral, before['actuator_force'] / constant, constant * extra['actuator_velocity'],
        TIMESTEP, **settings)
    state = sim.solver('actuation').read()
    assert_array_equal(state['current_feedback_range_current'], expected.current)
    assert_array_equal(state['current_feedback_range_wide'], expected.wide)
    assert_array_equal(state['current_feedback_range_integral'], expected.integral)
    assert_array_equal(state['current_feedback_range_code'], expected.code)
    assert_array_equal(state['current_feedback_range_voltage'], expected.voltage)
    assert_array_equal(state['current_feedback_range_valid'][:, 0], expected.valid)
    force = constant * expected.current
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], force)
    assert_array_equal(after['qfrc_actuator'], projected(before, force))
