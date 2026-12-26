"""Check the fixed-budget CG exit against the last accepted boxstack iterate."""

import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.cg.solve_cg import reference as solve_cg
from tests.runtime.test_launcher_behaviour import CG, _before_constraint, mjref


def _exit_fields(ctx, data):
    active = data.efc_active[0]
    jacobian = data.efc_J[0, active].astype(np.float64)
    force = ctx.efc_force[0, active].astype(np.float64)
    return {'qacc': ctx.qacc.copy(), 'qfrc_constraint': (jacobian.T @ force)[None]}


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('budget', [2, 3])
@pytest.mark.parametrize('field', ['qacc', 'qfrc_constraint'])
def test_last_commit(field, budget, dtype):
    mjm, source = _before_constraint('training', 0.)
    mjm.opt.iterations = budget
    mjref.scrub(source, CG.scrub)
    source.solver_niter[:] = 0
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, [source], model, dtype=dtype)
    assert model.opt.tolerance == 0 and data.efc_active.any()

    ctx = solve_cg.init(model, data)
    for _ in range(budget - 1):
        ctx = solve_cg.iteration(model, data, ctx)
        assert ctx.alpha[0] > 0
    before = _exit_fields(ctx, data)
    accepted = solve_cg.iteration(model, data, ctx)
    after = _exit_fields(accepted, data)
    assert accepted.alpha[0] > 0 and np.any(after['qacc'] != before['qacc'])

    expected = {field: after[field]}
    comparison = ('solve_cg@training', 'boxstack', dtype)
    with pytest.raises(AssertionError, match=rf'^{field}: .* > '):
        testing.assert_fields({field: before[field].astype(dtype)}, expected, *comparison)
    result = solve_cg.run(model, data)
    testing.assert_fields({field: getattr(result, field)}, expected, *comparison)
