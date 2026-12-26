import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_actuator_antagonistic import loads
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case, entry

SPEED = np.tile(np.array([-2, 0, 2], np.float32), (3, 1))
COMMAND = np.tile(np.array([-2, 0, 2], np.float32), (3, 1))
TORQUE = np.stack([np.outer([1.2, 1, .8], [-3, 0, 3]).astype(np.float32)] * 3)


def test_drive_inverse_map_picks_ctrl_in_step():
    constants = dict(speed=SPEED, command=COMMAND, torque=TORQUE, rise=np.float32(50), fall=np.float32(50))
    before = entry()
    velocity = loads()['actuator_velocity']
    sim = case(actuation.Options(inserts=(ops.Use('drive_inverse_map', **constants),)))
    sim.step()
    expected = ops.reference('drive_inverse_map')(velocity, before['ctrl'], np.zeros((NENV, 3), np.float32),
                                                  SPEED, COMMAND, TORQUE, dt=TIMESTEP, rise=constants['rise'],
                                                  fall=constants['fall'])
    state = sim.solver('actuation').read()
    assert_array_equal(state['drive_inverse_map_previous'], expected.ctrl)
    assert_array_equal(state['drive_inverse_map_torque'], expected.actuator_force)
    assert_array_equal(state['drive_inverse_map_error'], expected.residual)
    assert_array_equal(sim.read('ctrl')['ctrl'], before['ctrl'])
    plain = case()
    plain.write(ctrl=expected.ctrl)
    plain.forward()
    assert_array_equal(sim.read('actuator_force')['actuator_force'], plain.read('actuator_force')['actuator_force'])
