import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case, entry, projected


def test_variable_ratio_drive_limits_motor_through_ratio_in_step():
    tables = dict(speed=np.array([[0, 1, 3, 6], [0, 2, 4, 8], [0, 1.5, 3, 7]], np.float32),
                  drive=np.array([[6, 5, 2, 0], [5, 4, 3, 0], [7, 6, 4, 0]], np.float32),
                  brake=np.array([[3, 4, 5, 6], [4, 5, 5, 7], [2, 3, 4, 5]], np.float32))
    constants = dict(rise=np.float32(2), fall=np.float32(3), lower=np.float32(.5), upper=np.float32(4),
                     drive_efficiency=np.float32(.9), regen_efficiency=np.float32(.8), **tables)
    ratio = np.full((NENV, 3), 1.5, np.float32)
    target = np.array([[3, 1, 1.5], [.5, 4, 2], [1.5, 1.5, 1.5]], np.float32)
    before = entry()
    sim = case(actuation.Options(inserts=(ops.Use('variable_ratio_drive', **constants),),
                                 initial={'variable_ratio_drive_ratio': ratio}))
    solver = sim.solver('actuation')
    solver.write(variable_ratio_drive_target=target)
    sim.step()
    c = constants
    expected = ops.reference('variable_ratio_drive')(
        before['actuator_length'], before['actuator_moment'], before['qvel'], before['actuator_force'], ratio,
        target, TIMESTEP, c['rise'], c['fall'], c['lower'], c['upper'], c['speed'], c['drive'], c['brake'],
        c['drive_efficiency'], c['regen_efficiency'])
    state = solver.read()
    assert_array_equal(state['variable_ratio_drive_ratio'], expected.history)
    assert_array_equal(state['variable_ratio_drive_saturated'], expected.saturated)
    for field in ('motor_torque', 'shaft_power', 'load_power', 'adjustment_power', 'loss_power'):
        assert_array_equal(state[f'variable_ratio_drive_{field}'], getattr(expected, field))
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], expected.actuator_force)
    assert_array_equal(after['qfrc_actuator'], projected(before, expected.actuator_force))
