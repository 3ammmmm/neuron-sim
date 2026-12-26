import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP
from tests.actuation.wiring.test_implicit_pd import start
from tests.actuation.wiring.test_implicit_pd_ball import ball_case
from tests.actuation.wiring.test_pose_implicit_pd import unit


def test_pd_rotation_curve_tracks_rotation_segment_at_simulation_time_in_step():
    name = 'pd_rotation_curve'
    rng = np.random.default_rng(73)
    inputs = {f'{name}_start_time': np.zeros((NENV, 1), np.float32),
              f'{name}_end_time': np.ones((NENV, 1), np.float32),
              f'{name}_start_qpos': unit(rng, (NENV,))[:, None],
              f'{name}_end_qpos': unit(rng, (NENV,))[:, None],
              f'{name}_start_qvel': rng.uniform(-.5, .5, (NENV, 1, 3)).astype(np.float32),
              f'{name}_end_qvel': rng.uniform(-.5, .5, (NENV, 1, 3)).astype(np.float32),
              f'{name}_kp': rng.uniform(5, 40, (NENV, 1, 3)).astype(np.float32),
              f'{name}_kd': rng.uniform(.5, 4, (NENV, 1, 3)).astype(np.float32),
              f'{name}_enabled': np.ones((NENV, 1, 3), bool)}
    bounds = dict(force_min=np.float32(-6), force_max=np.float32(6))
    time = np.array([.2, .5, 1.3], np.float32)[:NENV]
    response = np.broadcast_to(np.eye(4, dtype=np.float32), (NENV, 4, 4)).copy()
    before = start(ball_case, time=time)
    sim = ball_case(actuation.Options(implicit_pd=actuation.ImplicitPD(mass_response=response, initial=inputs),
                                      pd_law=ops.Use(name, **bounds)))
    sim.write(time=time)
    sim.step()
    load = before['qfrc_applied'] + before['qfrc_actuator']
    result = ops.reference(name)(
        np.ascontiguousarray(before['M'][:, :3, :3]), before['qpos'][:, :4], before['qvel'][:, :3], before['time'],
        *(inputs[f'{name}_{field}'][:, 0] for field in ('start_time', 'end_time', 'start_qpos', 'end_qpos',
                                                       'start_qvel', 'end_qvel', 'kp', 'kd')),
        TIMESTEP, enabled=inputs[f'{name}_enabled'][:, 0], qfrc_applied=load[:, :3], **bounds)
    state = sim.solver('actuation').read()
    assert_array_equal(state[f'{name}_target_qpos'][:, 0], result.target_qpos)
    assert_array_equal(state[f'{name}_target_qvel'][:, 0], result.target_qvel)
    assert_array_equal(state[f'{name}_rotation_error'][:, 0], result.rotation_error)
    assert_array_equal(state[f'{name}_force'][:, 0], result.actuator_force)
    assert_array_equal(state[f'{name}_valid'][:, 0], result.valid)
    expected = before['qfrc_actuator'].copy()
    expected[:, :3] += result.actuator_force
    assert_array_equal(sim.read('qfrc_actuator')['qfrc_actuator'], expected)
