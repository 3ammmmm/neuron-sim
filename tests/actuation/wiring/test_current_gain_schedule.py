import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from neuron_sim.actuation.drives.current_gain_schedule.reference import CurrentHistory
from tests.actuation.wiring.test_actuator_antagonistic import loads
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case, entry, projected
from tests.actuation.wiring.test_motor_current import MOTOR


def test_current_gain_schedule_controls_winding_current_in_step():
    constants = dict(MOTOR, speed_grid=np.array([0, 1, 4], np.float32),
                     temperature_grid=np.array([20, 120], np.float32),
                     kp_table=np.array([[4, 3], [3, 2], [2, 1]], np.float32),
                     ki_table=np.array([[40, 30], [30, 20], [20, 10]], np.float32),
                     voltage_limit=np.array([3, 2, 3], np.float32))
    temperature = np.array([[25, 60, 130], [100, 20, 40], [20, 80, 160]], np.float32)
    rng = np.random.default_rng(31)
    current = rng.uniform(-.5, .5, (NENV, 3)).astype(np.float32)
    bias = rng.uniform(-.2, .2, (NENV, 3)).astype(np.float32)
    before, extra = entry(), loads()
    sim = case(actuation.Options(inserts=(ops.Use('current_gain_schedule', **constants),),
                                 initial={'current_gain_schedule_current': current,
                                          'current_gain_schedule_bias': bias}))
    solver = sim.solver('actuation')
    solver.write(current_gain_schedule_temperature=temperature)
    sim.step()
    cold = CurrentHistory(current, bias, np.full((NENV, 3), -1, np.float32))
    expected = ops.reference('current_gain_schedule')(
        before['actuator_force'] / MOTOR['torque_constant'], extra['actuator_velocity'], temperature, cold,
        TIMESTEP, enabled=np.asarray(True), **constants)
    state = solver.read()
    assert_array_equal(state['current_gain_schedule_current'], expected.history.current)
    assert_array_equal(state['current_gain_schedule_bias'], expected.history.bias)
    assert_array_equal(state['current_gain_schedule_kp'], expected.history.kp)
    assert_array_equal(state['current_gain_schedule_primed'], expected.history.kp != -1)
    assert_array_equal(state['current_gain_schedule_voltage'], expected.voltage)
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], expected.actuator_force)
    assert_array_equal(after['qfrc_actuator'], projected(before, expected.actuator_force))
