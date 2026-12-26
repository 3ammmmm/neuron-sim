import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP
from tests.actuation.wiring.test_implicit_pd import law
from tests.actuation.wiring.test_pose_implicit_pd import HANDS, arm_case, arm_start


def test_pd_modal_gain_tunes_modes_and_adds_task_force_in_step():
    name = 'pd_modal_gain'
    rng = np.random.default_rng(43)
    before = arm_start()
    basis = rng.uniform(-1, 1, (6, 4)).astype(np.float32)
    position = before['xpos'][:, HANDS].reshape(NENV, 6)
    inputs = {f'{name}_target_xpos': (position + rng.uniform(-.05, .05, (NENV, 6))).astype(np.float32),
              f'{name}_target_vel': rng.uniform(-.2, .2, (NENV, 6)).astype(np.float32),
              f'{name}_frequency_hz': rng.uniform(1, 5, (NENV, 4)).astype(np.float32),
              f'{name}_damping_ratio': np.full((NENV, 4), .7, np.float32),
              f'{name}_enabled': np.array([True, True, False, True])[None].repeat(NENV, 0)}
    bounds = dict(force_min=np.float32(-6), force_max=np.float32(6))
    sim = arm_case(law(name, inputs, response=before['response'], bodies=HANDS, basis=basis, **bounds))
    sim.step()
    jac = before['jac'][..., :3].transpose(0, 2, 1, 3).reshape(NENV, 6, 6)
    result = ops.reference(name)(
        position, jac, before['qvel'], before['response'], inputs[f'{name}_target_xpos'], inputs[f'{name}_target_vel'],
        basis, inputs[f'{name}_frequency_hz'], inputs[f'{name}_damping_ratio'], TIMESTEP,
        enabled=inputs[f'{name}_enabled'], **bounds)
    state = sim.solver('actuation').read()
    assert_array_equal(state[f'{name}_kp'], result.kp)
    assert_array_equal(state[f'{name}_kd'], result.kd)
    assert_array_equal(state[f'{name}_effective_inertia'], result.effective_inertia)
    assert_array_equal(state[f'{name}_modal_force'], result.modal_force)
    assert_array_equal(state[f'{name}_valid'], result.valid)
    assert_array_equal(state[f'{name}_force'], result.qfrc_actuator)
    assert_array_equal(sim.read('qfrc_actuator')['qfrc_actuator'], before['qfrc_actuator'] + result.qfrc_actuator)
