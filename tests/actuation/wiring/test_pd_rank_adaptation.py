import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP
from tests.actuation.wiring.test_implicit_pd import law
from tests.actuation.wiring.test_pose_implicit_pd import HANDS, arm_case, arm_start


def test_pd_rank_adaptation_adds_rank_adaptive_task_force_in_step():
    name = 'pd_rank_adaptation'
    rng = np.random.default_rng(61)
    before = arm_start()
    ntask = 3 * HANDS.size
    xpos = before['xpos'][:, HANDS].reshape(NENV, ntask)
    inputs = {f'{name}_target_xpos': (xpos + rng.uniform(-.05, .05, (NENV, ntask))).astype(np.float32),
              f'{name}_target_vel': rng.uniform(-.2, .2, (NENV, ntask)).astype(np.float32),
              f'{name}_kp': rng.uniform(10, 80, (NENV, 1)).astype(np.float32),
              f'{name}_kd': rng.uniform(1, 6, (NENV, 1)).astype(np.float32)}
    constants = dict(cutoff=np.float32(.05), damping_start=np.float32(.5), extra_damping=np.float32(2),
                     force_min=np.float32(-8), force_max=np.float32(8))
    sim = arm_case(law(name, inputs, response=before['response'], bodies=HANDS, **constants))
    sim.step()
    jac = before['jac'][..., :3].transpose(0, 1, 3, 2).reshape(NENV, ntask, -1)
    result = ops.reference(name)(
        before['M'], jac, xpos, before['qvel'], inputs[f'{name}_target_xpos'], inputs[f'{name}_target_vel'],
        inputs[f'{name}_kp'][:, 0], inputs[f'{name}_kd'][:, 0], TIMESTEP, **constants)
    state = sim.solver('actuation').read()
    assert_array_equal(state[f'{name}_rank'], result.rank[:, None])
    assert_array_equal(state[f'{name}_spectrum'], result.spectrum)
    assert_array_equal(state[f'{name}_valid'], result.valid)
    assert_array_equal(state[f'{name}_projector'], result.projector)
    assert_array_equal(state[f'{name}_unreachable'], result.unreachable)
    assert_array_equal(state[f'{name}_feedback'], result.feedback)
    assert_array_equal(state[f'{name}_force'], result.qfrc_actuator)
    assert_array_equal(sim.read('qfrc_actuator')['qfrc_actuator'], before['qfrc_actuator'] + result.qfrc_actuator)
