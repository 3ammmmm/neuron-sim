import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.actuation.wiring.test_drive_lag import TIMESTEP, case
from tests.actuation.wiring.test_implicit_pd import joint_inputs, law, start


def test_implicit_pd_coupled_adds_clipped_joint_force_in_step():
    name = 'implicit_pd_coupled'
    inputs = joint_inputs(name, enabled=[True, False])
    bounds = dict(force_min=np.float32(-3), force_max=np.float32(3))
    before = start()
    sim = case(law(name, inputs, **bounds))
    sim.step()
    unlimited, force, _ = ops.reference(name)(
        before['M'], before['qpos'], before['qvel'], inputs[f'{name}_target_qpos'], inputs[f'{name}_target_qvel'],
        inputs[f'{name}_kp'], inputs[f'{name}_kd'], before['qfrc_applied'] + before['qfrc_actuator'], TIMESTEP,
        enabled=inputs[f'{name}_enabled'], **bounds)
    state = sim.solver('actuation').read(f'{name}_force', f'{name}_unlimited_force')
    assert_array_equal(state[f'{name}_force'], force)
    assert_array_equal(state[f'{name}_unlimited_force'], unlimited)
    assert_array_equal(sim.read('qfrc_actuator')['qfrc_actuator'], before['qfrc_actuator'] + force)
