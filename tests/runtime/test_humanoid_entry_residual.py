"""Check the smooth-start residual before the first humanoid constraint solve."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, layout_constraint, loader, plan
from neuron_sim.solver.core.solver_common import reference as _solver
from neuron_sim.types import ConstraintType
from tests.support.cases.humanoid_contact_trace import HUMANOID, INTEGRATION
from tests.support.cases.cases import rebuild


def _prefix(model, start, solver, monkeypatch):
    solve = plan.Step('segment', solver, 'acceleration', 'constraints')
    with monkeypatch.context() as scoped:
        scoped.setattr(plan, 'SOLVE_STEPS', [solve])
        steps = plan.build_plan(model).steps
        prefix = plan.Plan(steps[:steps.index(solve)])
        assert prefix.steps[-1].name == 'acceleration'
        scoped.setattr(plan, 'build_plan', lambda _: prefix)
        result = launcher.run_plan(model, start, device='reference')
    assert [record['segment'] for record in launcher.last_run()['steps']] == [step.name for step in prefix.steps]
    return result


def _keys(rows, types, owners, geom, addresses, jacobian, dofadr):
    keyed = {}
    for row in rows:
        kind, owner = types[row], owners[row]
        if kind == ConstraintType.LIMIT_JOINT:
            key = (kind, owner, np.sign(jacobian[row, dofadr[owner]]))
        else:
            assert kind == ConstraintType.CONTACT_PYRAMIDAL and 0 <= owner < len(geom)
            key = (kind, *geom[owner], row - addresses[owner])
        assert key not in keyed, key
        keyed[key] = row
    return keyed


@pytest.mark.parametrize('recipe', HUMANOID, ids=lambda recipe: recipe.label())
@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('perturb', [False, True], ids=['smooth', 'one-column'])
def test_entry_residual(recipe, dtype, perturb, monkeypatch):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    mjm, source = rebuild(recipe)
    state = np.empty(mujoco.mj_stateSize(mjm, INTEGRATION))
    mujoco.mj_getState(mjm, source, state, INTEGRATION)
    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
    reference = mujoco.MjData(mjm)
    mujoco.mj_setState(mjm, reference, state.astype(dtype).astype(np.float64), INTEGRATION)
    model = loader.put_model(mjm).cast(dtype)
    start = loader.put_data(mjm, [reference], model, dtype)
    assert not start.efc_active.any() and not start.qacc_smooth.any()
    solver = 'solve_' + recipe.solver.name.removeprefix('mjSOL_').lower()
    result = _prefix(model, start, solver, monkeypatch)

    mujoco.mj_fwdPosition(mjm, reference)
    mujoco.mj_fwdVelocity(mjm, reference)
    mujoco.mj_fwdActuation(mjm, reference)
    mujoco.mj_fwdAcceleration(mjm, reference)
    jacobian = mjref.efc_J_dense(mjm, reference)
    assert (reference.contact.efc_address >= 0).any()
    expected = _keys(range(reference.nefc), reference.efc_type, reference.efc_id, reference.contact.geom,
                     reference.contact.efc_address, jacobian, mjm.jnt_dofadr)
    actual = _keys(np.flatnonzero(result.efc_active[0]), result.efc_type[0], result.efc_id[0],
                   result.contact_geom[0], layout_constraint.make_constraint_layout(model).contact_efc_address,
                   result.efc_J[0], model.jnt_dofadr)
    assert actual.keys() == expected.keys()
    slots = [actual[key] for key in expected]

    def residual(qacc):
        return _solver.init_context(model, result, qacc).Jaref[:, slots]

    bounds = metrics.Tolerances.load().for_model('humanoid').lookup(solver + '@training', 'Jaref', dtype.__name__)

    def check(got, want):
        comparison = metrics.check_array('Jaref', got, want[None], *bounds, dtype)
        assert comparison.ok, comparison.line()

    smooth = residual(result.qacc_smooth)
    trial = reference.qacc_smooth.copy()
    if perturb:
        column = np.argmax(np.minimum(jacobian.max(axis=0), -jacobian.min(axis=0)))
        direction = jacobian[:, column]
        assert direction.min() < 0 < direction.max()
        changed = result.qacc_smooth.copy()
        changed[0, column] += 32
        np.testing.assert_array_equal(np.flatnonzero(changed != result.qacc_smooth), [column])
        delta = float(changed[0, column]) - float(result.qacc_smooth[0, column])
        trial[column] += delta
        changed_residual = residual(changed)
        assert np.any(changed_residual != smooth)
        check(changed_residual - smooth, direction * delta)
        check(changed_residual, jacobian @ trial - reference.efc_aref)
    else:
        check(smooth, jacobian @ trial - reference.efc_aref)
