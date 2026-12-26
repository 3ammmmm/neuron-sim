import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_actuator_antagonistic import loads
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case, entry


def test_drive_path_timing_commands_ctrl_in_step():
    constants = dict(velocity_min=np.float32(-1), velocity_max=np.float32(1), force_min=np.float32(-50),
                     force_max=np.float32(50), dofs=np.array([0, 1]), actuators=np.array([0, 1]))
    path = dict(drive_path_timing_path_qpos=np.zeros((NENV, 2), np.float32),
                drive_path_timing_tangent=np.tile(np.array([1, .5], np.float32), (NENV, 1)),
                drive_path_timing_curvature=np.tile(np.array([0, .1], np.float32), (NENV, 1)),
                drive_path_timing_endpoint=np.ones((NENV, 1), np.float32))
    before, extra = entry(), loads()
    plain = case()
    plain.forward()
    bias = plain.read('qfrc_bias')['qfrc_bias']
    sim = case(actuation.Options(inserts=(ops.Use('drive_path_timing', **constants),)))
    solver = sim.solver('actuation')
    solver.write(**path)
    sim.step()
    zero = np.zeros(NENV, np.float32)
    expected = ops.reference('drive_path_timing')(
        extra['M'], path['drive_path_timing_path_qpos'], path['drive_path_timing_tangent'],
        path['drive_path_timing_curvature'], bias, zero, zero, path['drive_path_timing_endpoint'][:, 0], TIMESTEP,
        constants['velocity_min'], constants['velocity_max'], constants['force_min'], constants['force_max'])
    state = solver.read()
    assert_array_equal(state['drive_path_timing_phase'][:, 0], expected.phase)
    assert_array_equal(state['drive_path_timing_speed'][:, 0], expected.speed)
    assert_array_equal(state['drive_path_timing_feasible'][:, 0], expected.feasible)
    assert_array_equal(state['drive_path_timing_qfrc_inverse'], expected.qfrc_inverse)
    assert_array_equal(state['drive_path_timing_target_qpos'], expected.target_qpos)
    assert_array_equal(sim.read('ctrl')['ctrl'], before['ctrl'])
    ctrl = before['ctrl'].copy()
    ctrl[:, :2] = expected.qfrc_inverse
    commanded = case()
    commanded.write(ctrl=ctrl)
    commanded.forward()
    assert_array_equal(sim.read('actuator_force')['actuator_force'],
                       commanded.read('actuator_force')['actuator_force'])
