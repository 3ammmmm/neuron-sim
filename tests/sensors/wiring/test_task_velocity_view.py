"""task_velocity_view as a query: body-point task velocities of a stepped pendula batch, split by DOF groups."""

from types import SimpleNamespace

import numpy as np

from neuron_sim import ops
from tests.sensors.wiring.test_actuator_work_view import matches, stepped

BODIES = np.array([1, 2])


def test_task_velocity_view_query():
    sim = stepped()
    model = sim._model.cast(np.float64)
    state = sim.read('qvel', 'xipos', 'subtree_com', 'cdof')
    nenv, nv = state['qvel'].shape
    jacp, jacr = ops.reference('support', 'jac')(model, SimpleNamespace(**state), state['xipos'][:, BODIES], BODIES)
    task_ids = np.arange(nenv) % len(BODIES)
    group_mask = np.stack((np.arange(nv) < 6, np.arange(nv) >= 6))
    result = sim.query('task_velocity_view', body_ids=BODIES, task_ids=task_ids, group_mask=group_mask)
    expected = ops.reference('task_velocity_view')(jacp, jacr, state['qvel'], task_ids, group_mask)
    matches(result, expected)
    assert np.any(result.total != 0)
    given = sim.query('task_velocity_view', jacp=jacp, jacr=jacr, task_ids=task_ids, group_mask=group_mask)
    matches(given, expected)
