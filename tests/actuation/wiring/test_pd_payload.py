import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP
from tests.actuation.wiring.test_implicit_pd import law
from tests.actuation.wiring.test_pd_inverse_feedforward import arm_before, arm_joint_inputs
from tests.actuation.wiring.test_pose_implicit_pd import HANDS, arm_case


def test_pd_payload_accounts_for_the_selected_tool_in_step():
    name = 'pd_payload'
    body = int(HANDS[1])
    inputs = arm_joint_inputs(name, 'target_qacc')
    inputs[f'{name}_tool_id'] = np.array([[0], [1], [-1]], np.int32)[:NENV]
    constants = dict(body=body, body_mass=np.array([.5, .2], np.float32),
                     body_ipos=np.array([[.05, 0, 0], [0, .02, .01]], np.float32),
                     body_inertia=np.array([np.diag([1e-3, 2e-3, 2e-3]), np.diag([5e-4, 5e-4, 1e-3])], np.float32),
                     feedforward=True, force_min=np.float32(-4), force_max=np.float32(4))
    before = arm_before('qfrc_bias', 'xmat')
    sim = arm_case(law(name, inputs, response=before['response'], **constants))
    sim.step()
    tables = {key: constants[key] for key in ('body_mass', 'body_ipos', 'body_inertia')}
    result = ops.reference(name)(
        before['M'], before['qpos'], before['qvel'], inputs[f'{name}_target_qpos'], inputs[f'{name}_target_qvel'],
        inputs[f'{name}_kp'], inputs[f'{name}_kd'], TIMESTEP, jac=before['jac'][:, 1], xmat=before['xmat'][:, body],
        gravity=np.asarray(sim._model.opt.gravity), tool_id=inputs[f'{name}_tool_id'][:, 0],
        qfrc_bias=before['qfrc_bias'], qfrc_applied=before['qfrc_applied'] + before['qfrc_actuator'],
        target_qacc=inputs[f'{name}_target_qacc'], feedforward=True, force_min=constants['force_min'],
        force_max=constants['force_max'], enabled=inputs[f'{name}_enabled'], **tables)
    state = sim.solver('actuation').read()
    assert np.any(state[f'{name}_added_inertia'][0] != 0)
    assert_array_equal(state[f'{name}_added_inertia'], result.added_inertia)
    assert_array_equal(state[f'{name}_qfrc_gravity'], result.qfrc_gravity)
    assert_array_equal(state[f'{name}_feedforward_force'], result.feedforward_force)
    assert_array_equal(state[f'{name}_force'], result.qfrc_actuator)
    assert_array_equal(sim.read('qfrc_actuator')['qfrc_actuator'], before['qfrc_actuator'] + result.qfrc_actuator)
