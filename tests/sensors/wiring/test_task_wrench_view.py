"""task_wrench_view as a query: point loads on body tasks of a stepped pendula batch, in world and task axes."""

from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim import ops
from tests.sensors.wiring.test_actuator_work_view import matches, stepped

BODIES = np.array([1, 2])
TASKS = np.array([[0, 1, 0], [1, 1, 0], [0, -1, 1]])


def loads(sim, dtype):
    """Task slots per environment, seeded load points near the bodies' centres of mass, wrenches and local flags."""
    rng = np.random.default_rng(57)
    state = sim.read('xipos')
    nenv = len(state['xipos'])
    task_ids = TASKS[np.arange(nenv) % len(TASKS)]
    point = (state['xipos'][:, BODIES][np.arange(nenv)[:, None], task_ids.clip(0)]
             + rng.uniform(-.1, .1, (*task_ids.shape, 3))).astype(dtype)
    wrench = rng.normal(size=(*task_ids.shape, 6)).astype(dtype)
    local = rng.uniform(size=task_ids.shape) < .5
    return task_ids, point, wrench, local


def test_task_wrench_view_query():
    sim = stepped()
    model = sim._model.cast(np.float64)
    state = sim.read('qvel', 'xipos', 'xmat', 'subtree_com', 'cdof')
    points = state['xipos'][:, BODIES]
    jacp, jacr = ops.reference('support', 'jac')(model, SimpleNamespace(**state), points, BODIES)
    task_ids, point, wrench, _ = loads(sim, np.float64)
    reference = ops.reference('task_wrench_view')
    result = sim.query('task_wrench_view', body_ids=BODIES, task_ids=task_ids, point=point, wrench=wrench)
    expected = reference(jacp, jacr, points, state['qvel'], task_ids, point, wrench)
    matches(result, expected)
    assert np.any(result.generalized_power != 0)
    given = sim.query('task_wrench_view', jacp=jacp, jacr=jacr, points=points, task_ids=task_ids, point=point,
                      wrench=wrench)
    matches(given, expected)


def test_task_wrench_view_local_axes():
    sim = stepped()
    model = sim._model.cast(np.float64)
    state = sim.read('qvel', 'xipos', 'xmat', 'subtree_com', 'cdof')
    points, axes = state['xipos'][:, BODIES], state['xmat'][:, BODIES]
    jacp, jacr = ops.reference('support', 'jac')(model, SimpleNamespace(**state), points, BODIES)
    task_ids, point, wrench, local = loads(sim, np.float64)
    env_ids = np.array([0, 2])
    result = sim.query('task_wrench_view', body_ids=BODIES, task_ids=task_ids, point=point, wrench=wrench,
                       local=local, env_ids=env_ids)
    expected = ops.reference('task_wrench_view')(jacp, jacr, points, state['qvel'], task_ids, point, wrench,
                                                 local=local, xmat=axes, env_ids=env_ids)
    matches(result, expected)
    assert not result.valid[1].any()


@pytest.mark.simulator
def test_task_wrench_view_simulator():
    sim = stepped(device='sim', dtype=np.float32)
    model = sim._model.cast(np.float32)
    state = sim.read('qvel', 'xipos', 'xmat', 'subtree_com', 'cdof')
    points, axes = state['xipos'][:, BODIES], state['xmat'][:, BODIES]
    jacp, jacr = ops.reference('support', 'jac')(model, SimpleNamespace(**state), points, BODIES)
    task_ids, point, wrench, local = loads(sim, np.float32)
    result = sim.query('task_wrench_view', body_ids=BODIES, task_ids=task_ids, point=point, wrench=wrench,
                       local=local)
    expected = ops.run('task_wrench_view', np.ascontiguousarray(jacp, np.float32),
                       np.ascontiguousarray(jacr, np.float32), np.ascontiguousarray(points), state['qvel'], task_ids,
                       point, wrench, local=local, xmat=np.ascontiguousarray(axes), device='sim')
    matches(result, expected)
