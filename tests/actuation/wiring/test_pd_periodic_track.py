import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case
from tests.actuation.wiring.test_implicit_pd import joint_inputs, law, start


def test_pd_periodic_track_drives_on_lifted_phases_in_step():
    name = 'pd_periodic_track'
    shape = (NENV, 2)
    inputs = joint_inputs(name, enabled=[True, True])
    inputs.update({f'{name}_shortest': np.broadcast_to(np.array([True, False]), shape).copy(),
                   f'{name}_turns': np.broadcast_to(np.array([0, 1], np.int32), shape).copy()})
    constants = dict(period=np.float32(.25), force_min=np.float32(-3), force_max=np.float32(3))
    before = start()
    sim = case(law(name, inputs, **constants))
    sim.step()
    result = ops.reference(name)(
        before['M'], before['qpos'], before['qvel'], inputs[f'{name}_target_qpos'], inputs[f'{name}_target_qvel'],
        inputs[f'{name}_kp'], inputs[f'{name}_kd'], before['qfrc_applied'] + before['qfrc_actuator'], TIMESTEP,
        shortest=inputs[f'{name}_shortest'], turns=inputs[f'{name}_turns'], enabled=inputs[f'{name}_enabled'],
        **constants)
    state = sim.solver('actuation').read()
    assert_array_equal(state[f'{name}_qpos'], result.qpos)
    assert_array_equal(state[f'{name}_target'], result.target_qpos)
    assert_array_equal(state[f'{name}_target_turns'], result.target_turns)
    assert_array_equal(state[f'{name}_measured_turns'], result.history.measured.turns)
    assert_array_equal(state[f'{name}_command_angle'], result.history.command.angle)
    assert_array_equal(state[f'{name}_valid'], np.ones(shape, bool))
    assert_array_equal(state[f'{name}_force'], result.actuator_force)
    assert_array_equal(sim.read('qfrc_actuator')['qfrc_actuator'], before['qfrc_actuator'] + result.actuator_force)
