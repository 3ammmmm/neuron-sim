import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.actuation.pd.pd_observation_gap.reference import ObservationState
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case
from tests.actuation.wiring.test_implicit_pd import joint_inputs, law, start


def test_pd_observation_gap_extrapolates_missing_readings_in_step():
    name = 'pd_observation_gap'
    rng = np.random.default_rng(31)
    shape = (NENV, 2)
    real = {field: rng.uniform(-.2, .2, shape).astype(np.float32)
            for field in ('last_qpos', 'last_qvel', 'qpos', 'qvel')}
    age = np.broadcast_to(np.array([0, 2], np.int32), shape).copy()
    elapsed = np.where(age > 0, 2 * TIMESTEP, 0).astype(np.float32)
    remaining = np.zeros(shape, np.int32)
    inputs = joint_inputs(name)
    inputs.update({f'{name}_{field}': value for field, value in real.items()})
    inputs.update({f'{name}_missing': np.broadcast_to(np.array([False, True]), shape).copy(), f'{name}_age': age,
                   f'{name}_elapsed': elapsed, f'{name}_remaining': remaining,
                   f'{name}_started': np.ones((NENV, 1), bool)})
    constants = dict(max_age=3, recovery_frames=2, force_min=np.float32(-3), force_max=np.float32(3))
    before = start()
    sim = case(law(name, inputs, **constants))
    sim.step()
    history = ObservationState(real['last_qpos'], real['last_qvel'], age.astype(np.int64), elapsed, real['qpos'],
                               real['qvel'], remaining.astype(np.int64))
    result = ops.reference(name)(
        before['M'], before['qpos'], before['qvel'], inputs[f'{name}_target_qpos'], inputs[f'{name}_target_qvel'],
        inputs[f'{name}_kp'], inputs[f'{name}_kd'], TIMESTEP, valid=~inputs[f'{name}_missing'], state=history,
        qfrc_applied=before['qfrc_applied'] + before['qfrc_actuator'], **constants)
    state = sim.solver('actuation').read()
    for field in ObservationState._fields:
        assert_array_equal(state[f'{name}_{field}'], getattr(result.state, field))
    assert_array_equal(state[f'{name}_predicted'], result.predicted)
    assert_array_equal(state[f'{name}_enabled'], result.enabled)
    assert_array_equal(state[f'{name}_force'], result.actuator_force)
    assert_array_equal(sim.read('qfrc_actuator')['qfrc_actuator'], before['qfrc_actuator'] + result.actuator_force)
