import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_actuator_antagonistic import loads
from tests.actuation.wiring.test_drive_lag import case, entry, projected


def test_drive_loss_dispatch_delivers_shaft_load_in_step():
    constants = dict(actuator=0, torque_knots=np.array([[-2, 0, 2], [-1, 0, 1]], np.float32),
                     loss_knots=np.array([[.4, 0, .4], [.1, 0, .1]], np.float32),
                     drive_efficiency=np.float32(.9), regen_efficiency=np.float32(.8),
                     lower=np.array([-2, -1], np.float32), upper=np.array([2, 1], np.float32))
    before, extra = entry(), loads()
    sim = case(actuation.Options(inserts=(ops.Use('drive_loss_dispatch', **constants),)))
    sim.step()
    expected = ops.reference('drive_loss_dispatch')(
        before['actuator_force'][:, 0], extra['actuator_velocity'][:, 0], constants['torque_knots'],
        constants['loss_knots'], constants['drive_efficiency'], constants['regen_efficiency'], constants['lower'],
        constants['upper'], np.asarray(True))
    state = sim.solver('actuation').read()
    assert_array_equal(state['drive_loss_dispatch_motor_torque'], expected.drive_torque)
    assert_array_equal(state['drive_loss_dispatch_loss'][:, 0], expected.total_loss)
    assert_array_equal(state['drive_loss_dispatch_unmet'][:, 0], expected.unmet)
    force = before['actuator_force'].copy()
    force[:, 0] = expected.delivered
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], force)
    assert_array_equal(after['qfrc_actuator'], projected(before, force))
