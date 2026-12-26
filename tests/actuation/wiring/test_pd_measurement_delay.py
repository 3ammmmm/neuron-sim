import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.actuation.pd.pd_measurement_delay.reference import History
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case
from tests.actuation.wiring.test_implicit_pd import joint_inputs, law, start


def test_pd_measurement_delay_records_and_drives_from_delayed_frame_in_step():
    name = 'pd_measurement_delay'
    inputs = joint_inputs(name, enabled=[True, True])
    capacity = 4
    ring = np.zeros((NENV, capacity, 5), np.float32)
    ring[:, 0] = [-.02, .1, -.1, .5, -.5]
    ring[:, 1] = [-.01, .12, -.11, .4, -.6]
    inputs.update({f'{name}_ring': ring, f'{name}_cursor': np.full((NENV, 1), 2, np.int32),
                   f'{name}_length': np.full((NENV, 1), 2, np.int32)})
    constants = dict(capacity=capacity, delay=np.array([.005, .015], np.float32), max_age=np.float32(.05),
                     force_min=np.float32(-3), force_max=np.float32(3))
    before = start()
    sim = case(law(name, inputs, **constants))
    sim.step()
    result = ops.reference(name)(
        before['M'], before['qpos'], before['qvel'], inputs[f'{name}_target_qpos'], inputs[f'{name}_target_qvel'],
        inputs[f'{name}_kp'], inputs[f'{name}_kd'], before['qfrc_applied'] + before['qfrc_actuator'], TIMESTEP,
        before['time'], constants['delay'], History(ring, np.full(NENV, 2, np.int32), np.full(NENV, 2, np.int32)),
        max_age=constants['max_age'], force_min=constants['force_min'], force_max=constants['force_max'],
        enabled=inputs[f'{name}_enabled'])
    state = sim.solver('actuation').read()
    assert_array_equal(state[f'{name}_ring'], result.history.ring)
    assert_array_equal(state[f'{name}_cursor'][:, 0], result.history.cursor)
    assert_array_equal(state[f'{name}_length'][:, 0], result.history.length)
    for field in ('index', 'measurement_time', 'measured_qpos', 'measured_qvel', 'stale', 'valid', 'feedback_qpos',
                  'feedback_qvel', 'unlimited_force'):
        assert_array_equal(state[f'{name}_{field}'], getattr(result, field))
    assert_array_equal(state[f'{name}_force'], result.actuator_force)
    assert_array_equal(sim.read('qfrc_actuator')['qfrc_actuator'], before['qfrc_actuator'] + result.actuator_force)
