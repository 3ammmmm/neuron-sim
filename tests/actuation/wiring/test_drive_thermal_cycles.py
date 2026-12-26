import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from neuron_sim.actuation.drives.drive_thermal_cycles.reference import CycleHistory
from tests.actuation.wiring.test_drive_lag import NENV, case, entry, projected
from tests.actuation.wiring.test_motor_current import MOTOR


def test_drive_thermal_cycles_derates_current_limit_in_step():
    constants = dict(damage_curve=np.array([[0, 0], [10, .2], [50, 1]], np.float32),
                     current_curve=np.array([[0, 1], [1, .5], [2, 0]], np.float32),
                     current_limit=np.array([2, 1.5, 1], np.float32), torque_constant=MOTOR['torque_constant'])
    initial = {'drive_thermal_cycles_initialized': np.ones((NENV, 3), bool),
               'drive_thermal_cycles_sample': np.array([[40, 60, 80], [30, 50, 70], [90, 20, 45]], np.float32),
               'drive_thermal_cycles_trend': np.array([[1, -1, 1], [-1, 1, 0], [1, 1, -1]], np.int32),
               'drive_thermal_cycles_turning_point': np.array([[20, 95, 30], [60, 25, 70], [35, 10, 80]],
                                                              np.float32),
               'drive_thermal_cycles_reversals': np.array([[3, 0, 1], [2, 5, 0], [0, 1, 4]], np.int32),
               'drive_thermal_cycles_damage': np.array([[.5, 0, .9], [1.2, .3, 0], [0, .1, 1.6]], np.float32)}
    temperature = np.array([[35, 70, 75], [40, 45, 71], [80, 25, 50]], np.float32)
    before = entry()
    sim = case(actuation.Options(inserts=(ops.Use('drive_thermal_cycles', **constants),), initial=initial))
    solver = sim.solver('actuation')
    solver.write(drive_thermal_cycles_temperature=temperature)
    sim.step()
    previous = CycleHistory(*(initial[f'drive_thermal_cycles_{name}'] for name in
                              ('initialized', 'sample', 'trend', 'turning_point', 'reversals', 'damage')))
    previous = previous._replace(trend=previous.trend.astype(np.int8), reversals=previous.reversals.astype(np.int64))
    expected = ops.reference('drive_thermal_cycles')(temperature, constants['damage_curve'],
                                                     constants['current_curve'], previous, enabled=np.asarray(True))
    state = solver.read()
    assert_array_equal(state['drive_thermal_cycles_sample'], expected.history.temperature)
    assert_array_equal(state['drive_thermal_cycles_trend'], expected.history.trend)
    assert_array_equal(state['drive_thermal_cycles_turning_point'], expected.history.turning_point)
    assert_array_equal(state['drive_thermal_cycles_reversals'], expected.history.reversals)
    assert_array_equal(state['drive_thermal_cycles_damage'], expected.history.damage)
    assert_array_equal(state['drive_thermal_cycles_current_ratio'], expected.current_ratio)
    assert_array_equal(state['drive_thermal_cycles_reversal'], expected.reversal)
    limit = np.abs(MOTOR['torque_constant']) * constants['current_limit'] * expected.current_ratio
    force = np.clip(before['actuator_force'], -limit, limit)
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], force)
    assert_array_equal(after['qfrc_actuator'], projected(before, force))
