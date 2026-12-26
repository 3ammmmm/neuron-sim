"""task_constrained_response as a query: ``sim.query`` against the operator on the equality rows of the last forward pass."""

import numpy as np

from neuron_sim import ops, rigid
from neuron_sim.runtime import layout
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.types import ConstraintType
from tests.rigid.wiring.test_inverse import loaded
from tests.support import fixtures as testing


def test_task_constrained_response_query():
    mjm = testing.model('constraints')
    sim = loaded(mjm, 4, 'reference', np.float64, seed=1166)
    sim.attach(rigid.Options())
    sim.step()
    sim.forward()
    direction = np.random.default_rng(5).normal(size=(4, mjm.nv))
    env_ids = np.array([3, 1, 1])
    result = sim.query('task_constrained_response', direction=direction[env_ids], env_ids=env_ids)
    state = sim.read('M', 'efc_J', 'efc_D', 'efc_active', env_ids=env_ids)
    mass = layout.table(None)['M'].get(mjm, state['M'])
    active = state['efc_active'] & (make_constraint_layout(sim._model).efc_type == ConstraintType.EQUALITY)
    assert active.any(axis=1).all()
    reg = np.where(active, 1 / np.where(active, state['efc_D'], 1), 0)
    expected = ops.reference('task_constrained_response')(mass, direction[env_ids], state['efc_J'], reg, active)
    for name, got, want in zip(result._fields, result, expected, strict=True):
        np.testing.assert_array_equal(got, want, err_msg=name)
    assert result.valid.all() and np.all(result.efc_force[~active] == 0)
    shared = sim.query('task_constrained_response', direction=direction[1])
    np.testing.assert_array_equal(shared.mobility[1], result.mobility[1])
