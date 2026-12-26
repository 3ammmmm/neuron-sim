"""view_force_budget as a query: generalized forces by source and inertial residual of a stepped pendula batch."""

from types import SimpleNamespace

import numpy as np

from neuron_sim import ops
from tests.sensors.wiring.test_actuator_work_view import matches, stepped

SOURCES = ('qfrc_passive', 'qfrc_bias', 'qfrc_applied', 'qfrc_actuator', 'qfrc_constraint')


def test_view_force_budget_query():
    sim = stepped()
    model = sim._model.cast(np.float64)
    state = sim.read(*SOURCES, 'qacc', 'M')
    nenv, nv = state['qacc'].shape
    data = SimpleNamespace(nenv=nenv, dtype=state['qacc'].dtype, **{name: state[name] for name in SOURCES})
    inertia = ops.reference('support', 'mul_m')(model, SimpleNamespace(nenv=nenv, M=state['M']), state['qacc'])
    reference = ops.reference('view_force_budget')
    matches(sim.query('view_force_budget'), reference(data, np.arange(nv), np.ones(len(SOURCES), bool), inertia))
    ids, mask = np.array([nv - 1, 0, 0]), np.array([True, True, False, True, False])
    result = sim.query('view_force_budget', dof_ids=ids, source_mask=mask)
    matches(result, reference(data, ids, mask, inertia))
    assert np.any(result.selected != 0)
