"""task_effective_mass as a query: ``sim.query`` against the operator on the mass and point Jacobian of the stepped state."""

import numpy as np
import pytest

from neuron_sim import ops, rigid
from neuron_sim.rigid.core.dynamics_query.host import dynamics_query
from tests.rigid.core.test_dynamics_query import scene


@pytest.mark.parametrize('locked', [False, True])
def test_task_effective_mass_query(locked):
    model, sim, args = scene(7)
    sim.attach(rigid.Options())
    sim.step(2)
    rng = np.random.default_rng(271)
    direction = rng.normal(size=(7, 3)).astype(np.float32)
    mask = np.ones((7, model.nv), bool)
    if locked:
        mask[:, 6:9] = False
        mask[::3, -1] = False
    before = sim.read('qpos', 'qvel', 'M')
    result = sim.query('task_effective_mass', direction=direction, dof_mask=mask, **args)
    queried = dynamics_query(sim, **args)
    expected = ops.reference('task_effective_mass')(queried.mass, np.ascontiguousarray(queried.jacp), direction, mask)
    for name, got, want in zip(result._fields, result, expected, strict=True):
        np.testing.assert_array_equal(got, want, err_msg=name)
    assert result.reachable.any()
    if not locked:
        np.testing.assert_array_equal(sim.query('task_effective_mass', direction=direction, **args).effective_mass,
                                      result.effective_mass)
    for name, value in sim.read('qpos', 'qvel', 'M').items():
        np.testing.assert_array_equal(value, before[name], err_msg=name)
