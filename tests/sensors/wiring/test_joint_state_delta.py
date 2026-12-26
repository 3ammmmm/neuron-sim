"""joint_state_delta as a query: joint differences from an earlier frame to the state of a stepped batch."""

import numpy as np

from neuron_sim import ops
from tests.sensors.wiring.test_actuator_work_view import matches, stepped

STEPS = 3


def test_joint_state_delta_query():
    sim = stepped()
    model = sim._model.cast(np.float64)
    earlier = sim.read('qpos', 'qvel')
    sim.step(STEPS)
    dt = STEPS * model.opt.timestep
    result = sim.query('joint_state_delta', qpos0=earlier['qpos'], dt=dt, qvel0=earlier['qvel'])
    expected = ops.reference('joint_state_delta')(model, earlier['qpos'], sim.read('qpos')['qpos'], dt,
                                                  qvel0=earlier['qvel'])
    matches(result, expected)
    assert np.any(result[0] != 0)
