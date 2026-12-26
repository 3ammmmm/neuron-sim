import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP
from tests.actuation.wiring.test_implicit_pd import start
from tests.actuation.wiring.test_implicit_pd_ball import ball_case
from tests.actuation.wiring.test_pose_implicit_pd import unit


def test_pd_rotation_slew_advances_limited_reference_in_step():
    name = 'pd_rotation_slew'
    rng = np.random.default_rng(79)
    inputs = {f'{name}_command': unit(rng, (NENV,))[:, None],
              f'{name}_kp': rng.uniform(5, 40, (NENV, 1, 3)).astype(np.float32),
              f'{name}_kd': rng.uniform(.5, 4, (NENV, 1, 3)).astype(np.float32),
              f'{name}_enabled': np.ones((NENV, 1, 3), bool),
              f'{name}_previous_qpos': unit(rng, (NENV,))[:, None],
              f'{name}_previous_qvel': rng.uniform(-.5, .5, (NENV, 1, 3)).astype(np.float32),
              f'{name}_started': np.ones((NENV, 1), bool)}
    constants = dict(velocity_max=np.float32(2), acceleration_max=np.float32(30), force_min=np.float32(-6),
                     force_max=np.float32(6))
    response = np.broadcast_to(np.eye(4, dtype=np.float32), (NENV, 4, 4)).copy()
    before = start(ball_case)
    sim = ball_case(actuation.Options(implicit_pd=actuation.ImplicitPD(mass_response=response, initial=inputs),
                                      pd_law=ops.Use(name, **constants)))
    sim.step()
    load = before['qfrc_applied'] + before['qfrc_actuator']
    result = ops.reference(name)(
        np.ascontiguousarray(before['M'][:, :3, :3]), before['qpos'][:, :4], before['qvel'][:, :3],
        inputs[f'{name}_command'][:, 0], inputs[f'{name}_previous_qpos'][:, 0], inputs[f'{name}_previous_qvel'][:, 0],
        inputs[f'{name}_kp'][:, 0], inputs[f'{name}_kd'][:, 0], TIMESTEP, reset=np.zeros(NENV, bool),
        enabled=inputs[f'{name}_enabled'][:, 0], qfrc_applied=load[:, :3], **constants)
    state = sim.solver('actuation').read()
    assert_array_equal(state[f'{name}_previous_qpos'][:, 0], result.history[0])
    assert_array_equal(state[f'{name}_previous_qvel'][:, 0], result.history[1])
    assert_array_equal(state[f'{name}_rotation_error'][:, 0], result.rotation_error)
    assert_array_equal(state[f'{name}_force'][:, 0], result.actuator_force)
    assert_array_equal(state[f'{name}_valid'][:, 0], result.valid)
    expected = before['qfrc_actuator'].copy()
    expected[:, :3] += result.actuator_force
    assert_array_equal(sim.read('qfrc_actuator')['qfrc_actuator'], expected)
