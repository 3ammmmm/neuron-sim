import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.actuation.pd.pd_momentum_observer.reference import History
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP
from tests.actuation.wiring.test_implicit_pd import law
from tests.actuation.wiring.test_pd_inverse_feedforward import arm_before, arm_joint_inputs
from tests.actuation.wiring.test_pose_implicit_pd import arm_case


def test_pd_momentum_observer_compensates_the_estimate_in_step():
    name = 'pd_momentum_observer'
    inputs = arm_joint_inputs(name, 'prediction', 'estimate')
    history = History(inputs[f'{name}_prediction'], np.full((NENV, 1), TIMESTEP, np.float32),
                      inputs[f'{name}_estimate'], np.ones((NENV, 6), bool))
    inputs.update({f'{name}_elapsed': history.timestep, f'{name}_observed': history.valid})
    constants = dict(time_constant=np.float32(.05), compensation_limit=np.float32(.5), force_min=np.float32(-4),
                     force_max=np.float32(4))
    before = arm_before('qfrc_bias')
    sim = arm_case(law(name, inputs, response=before['response'], **constants))
    sim.step()
    optional = {key: value for key, value in constants.items() if key != 'time_constant'}
    result = ops.reference(name)(
        before['M'], before['qpos'], before['qvel'], inputs[f'{name}_target_qpos'], inputs[f'{name}_target_qvel'],
        inputs[f'{name}_kp'], inputs[f'{name}_kd'], TIMESTEP, constants['time_constant'], history,
        qfrc_applied=before['qfrc_applied'] + before['qfrc_actuator'], qfrc_bias=before['qfrc_bias'],
        enabled=inputs[f'{name}_enabled'], **optional)
    state = sim.solver('actuation').read()
    assert_array_equal(state[f'{name}_residual'], result.residual)
    assert_array_equal(state[f'{name}_estimate'], result.history.estimate)
    assert_array_equal(state[f'{name}_prediction'], result.history.prediction)
    assert_array_equal(state[f'{name}_compensation'], result.compensation)
    assert_array_equal(state[f'{name}_force'], result.qfrc_actuator)
    assert_array_equal(sim.read('qfrc_actuator')['qfrc_actuator'], before['qfrc_actuator'] + result.qfrc_actuator)
