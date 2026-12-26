import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP
from tests.actuation.wiring.test_pose_implicit_pd import HANDS, arm_case, arm_start, unit


def test_pd_bimanual_adds_common_and_relative_task_force_in_step():
    name = 'pd_bimanual'
    rng = np.random.default_rng(9)
    before = arm_start()
    target = before['xpos'][:, HANDS] + rng.uniform(-.05, .05, (NENV, 2, 3))
    inputs = {f'{name}_target_xpos': target.astype(np.float32),
              f'{name}_target_xquat': unit(rng, (NENV, 2)),
              f'{name}_target_vel': rng.uniform(-.2, .2, (NENV, 2, 6)).astype(np.float32),
              f'{name}_kp': rng.uniform(10, 80, (NENV, 2, 6)).astype(np.float32),
              f'{name}_kd': rng.uniform(1, 6, (NENV, 2, 6)).astype(np.float32),
              f'{name}_enabled': np.array([[True, True], [True, False], [False, True]])[:NENV]}
    constants = dict(force_min=np.full((2, 6), -10, np.float32), force_max=np.full((2, 6), 10, np.float32),
                     weight=np.array([1, .5], np.float32))
    sim = arm_case(actuation.Options(
        implicit_pd=actuation.ImplicitPD(mass_response=before['response'], initial=inputs),
        pd_law=ops.Use(name, bodies=HANDS, **constants)))
    sim.step()
    result = ops.reference(name)(
        before['xpos'][:, HANDS], before['xquat'][:, HANDS], before['jac'], before['qvel'], before['response'],
        inputs[f'{name}_target_xpos'], inputs[f'{name}_target_xquat'], inputs[f'{name}_target_vel'],
        inputs[f'{name}_kp'], inputs[f'{name}_kd'], TIMESTEP, enabled=inputs[f'{name}_enabled'], **constants)
    state = sim.solver('actuation').read()
    assert_array_equal(state[f'{name}_error'], result.error)
    assert_array_equal(state[f'{name}_feedback'], result.feedback)
    assert_array_equal(state[f'{name}_endpoint_force'], result.endpoint_force)
    assert_array_equal(state[f'{name}_force'], result.qfrc_actuator)
    assert_array_equal(state[f'{name}_valid'], result.valid)
    assert_array_equal(sim.read('qfrc_actuator')['qfrc_actuator'], before['qfrc_actuator'] + result.qfrc_actuator)
