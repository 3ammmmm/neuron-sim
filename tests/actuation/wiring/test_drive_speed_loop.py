import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_drive_lag import TIMESTEP, case, entry, projected
from tests.actuation.wiring.test_motor_current import MOTOR


def test_drive_speed_loop_samples_speed_error_and_drives_winding_in_step():
    constants = dict(MOTOR, period=np.array([1, 2, 3]), kp=np.array([2, 1, 3], np.float32),
                     ki=np.array([10, 0, 5], np.float32), backcalc=np.float32(4), integral_limit=np.float32(1),
                     speed_limit=np.array([5, 4, 6], np.float32), voltage_limit=np.array([3, 2, 3], np.float32),
                     current_limit=np.array([1.5, 1, 2], np.float32))
    before = entry()
    sim = case(actuation.Options(inserts=(ops.Use('drive_speed_loop', **constants),)))
    sim.step()
    expected = ops.reference('drive_speed_loop')(
        before['actuator_moment'], before['qvel'], before['actuator_force'], TIMESTEP, enabled=np.asarray(True),
        **constants)
    state = sim.solver('actuation').read()
    for field, value in expected.state._asdict().items():
        assert_array_equal(state[f'drive_speed_loop_{field}'], value)
    assert_array_equal(state['drive_speed_loop_sampled'], expected.sampled)
    assert_array_equal(state['drive_speed_loop_voltage'], expected.voltage)
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], expected.actuator_force)
    assert_array_equal(after['qfrc_actuator'], projected(before, expected.actuator_force))
