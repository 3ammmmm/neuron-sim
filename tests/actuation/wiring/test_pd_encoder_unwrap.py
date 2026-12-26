import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.actuation.pd.pd_encoder_unwrap.reference import EncoderState
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case
from tests.actuation.wiring.test_implicit_pd import joint_inputs, law, start


def test_pd_encoder_unwrap_drives_on_unwrapped_counts_in_step():
    name = 'pd_encoder_unwrap'
    inputs = joint_inputs(name, enabled=[True, True])
    shape = (NENV, 2)
    last_count = np.broadcast_to(np.array([4090, 10], np.int32), shape).copy()
    turns = np.broadcast_to(np.array([0, 1], np.int32), shape).copy()
    origin = np.full(shape, 100, np.int32)
    inputs.update({f'{name}_count': np.broadcast_to(np.array([5, 40], np.int32), shape).copy(),
                   f'{name}_time': np.full((NENV, 1), .01, np.float32),
                   f'{name}_last_count': last_count, f'{name}_turns': turns, f'{name}_origin': origin,
                   f'{name}_anchored': np.ones(shape, bool), f'{name}_started': np.ones((NENV, 1), bool)})
    constants = dict(modulus=4096, direction=np.array([1, -1]), zero=100, speed_min=np.float32(-2),
                     speed_max=np.float32(2), force_min=np.float32(-3), force_max=np.float32(3))
    before = start()
    sim = case(law(name, inputs, **constants))
    sim.step()
    history = EncoderState(last_count.astype(np.int64), turns.astype(np.int64), origin.astype(np.int64),
                           np.zeros(shape, np.float32), np.ones(shape, bool), np.zeros(shape, bool))
    result = ops.reference(name)(
        inputs[f'{name}_count'], inputs[f'{name}_time'][:, 0], constants['modulus'], constants['direction'],
        constants['zero'], constants['speed_min'], constants['speed_max'], inertia=before['M'],
        target_qpos=inputs[f'{name}_target_qpos'], target_qvel=inputs[f'{name}_target_qvel'],
        kp=inputs[f'{name}_kp'], kd=inputs[f'{name}_kd'],
        qfrc_applied=before['qfrc_applied'] + before['qfrc_actuator'], timestep=TIMESTEP,
        force_min=constants['force_min'], force_max=constants['force_max'], state=history,
        missing=np.zeros(shape, bool), rezero=np.zeros(shape, bool), enabled=inputs[f'{name}_enabled'])
    state = sim.solver('actuation').read()
    assert result.velocity_valid.all()
    assert_array_equal(state[f'{name}_qpos'], result.qpos)
    assert_array_equal(state[f'{name}_qvel'], result.qvel)
    assert_array_equal(state[f'{name}_turns'], result.state.turns)
    assert_array_equal(state[f'{name}_last_count'], result.state.count)
    assert_array_equal(state[f'{name}_last_time'], result.state.time)
    assert_array_equal(state[f'{name}_force'], result.actuator_force)
    assert_array_equal(sim.read('qfrc_actuator')['qfrc_actuator'], before['qfrc_actuator'] + result.actuator_force)
