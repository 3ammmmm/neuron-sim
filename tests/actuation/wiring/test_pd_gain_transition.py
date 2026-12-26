import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.actuation.pd.pd_gain_transition.reference import History
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case
from tests.actuation.wiring.test_implicit_pd import joint_inputs, law, start


def test_pd_gain_transition_blends_changed_gains_in_step():
    name = 'pd_gain_transition'
    rng = np.random.default_rng(13)
    shape = (NENV, 2)
    inputs = joint_inputs(name, enabled=[True, True])
    history = History(rng.uniform(5, 40, shape).astype(np.float32), rng.uniform(.5, 4, shape).astype(np.float32),
                      np.ones(shape, bool), rng.uniform(-2, 2, shape).astype(np.float32),
                      np.zeros(shape, np.float32), np.zeros(shape, np.float32))
    inputs.update({f'{name}_duration': np.full(shape, .05, np.float32), f'{name}_last_kp': history.kp,
                   f'{name}_last_kd': history.kd, f'{name}_last_enabled': history.enabled,
                   f'{name}_last_force': history.actuator_force, f'{name}_started': np.ones((NENV, 1), bool)})
    bounds = dict(force_min=np.float32(-3), force_max=np.float32(3))
    before = start()
    sim = case(law(name, inputs, **bounds))
    sim.step()
    result = ops.reference(name)(
        before['M'], before['qpos'], before['qvel'], inputs[f'{name}_target_qpos'], inputs[f'{name}_target_qvel'],
        inputs[f'{name}_kp'], inputs[f'{name}_kd'], before['qfrc_applied'] + before['qfrc_actuator'], TIMESTEP,
        inputs[f'{name}_duration'], history, enabled=inputs[f'{name}_enabled'], **bounds)
    state = sim.solver('actuation').read()
    assert_array_equal(state[f'{name}_applied_bias'], result.bias)
    assert_array_equal(state[f'{name}_bias'], result.history.bias)
    assert_array_equal(state[f'{name}_remaining'], result.history.remaining)
    assert_array_equal(state[f'{name}_last_force'], result.history.actuator_force)
    assert_array_equal(state[f'{name}_force'], result.actuator_force)
    assert_array_equal(sim.read('qfrc_actuator')['qfrc_actuator'], before['qfrc_actuator'] + result.actuator_force)
