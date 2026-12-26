"""Exit semantics from MuJoCo 4.1.0: engine_forward.c
fwdConstraint and engine_solver.c mj_solPrimal. This tests the fixture, not a reference solver.
"""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from tests.support.cases.cases import CASES, rebuild

BOXSTACK = [recipe for recipe in CASES if recipe.xml == 'boxstack/boxstack.xml']
FIELDS = ('qacc', 'qfrc_constraint')


def mixed_inputs(recipe, empty_first):
    mjm, active = rebuild(recipe)
    empty, = testing.states(mjm, 1, seed=recipe.seed)
    empty.qpos[mjm.jnt_qposadr + 2] += np.arange(1, mjm.njnt + 1)
    sources = [empty, active] if empty_first else [active, empty]
    references = []
    for source in sources:
        reference = mujoco.MjData(mjm)
        mujoco.mj_copyState(mjm, source, reference, mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(mjm, reference)
        references.append(reference)

        mujoco.mj_fwdPosition(mjm, source)
        mujoco.mj_fwdVelocity(mjm, source)
        mujoco.mj_fwdActuation(mjm, source)
        mujoco.mj_fwdAcceleration(mjm, source)
        assert source.nefc == reference.nefc
        if source is empty:
            assert source.nefc == 0
            source.qfrc_constraint[:] = np.arange(1, mjm.nv + 1)
            np.testing.assert_array_equal(reference.qacc, source.qacc_smooth)
            np.testing.assert_array_equal(reference.qfrc_constraint, 0)
        else:
            assert source.nefc > 0 and reference.qfrc_constraint.any()
            assert np.any(reference.qacc != source.qacc_smooth)

    model = loader.put_model(mjm)
    batch = loader.put_data(mjm, sources, model)
    np.testing.assert_array_equal(batch.efc_active.sum(axis=1), [source.nefc for source in sources])
    np.testing.assert_array_equal(batch.qfrc_constraint[sources.index(empty)], empty.qfrc_constraint)
    return mjm, sources, model, batch, references


def check_exit(actual, references, solver):
    segment = f'solve_{solver.name.removeprefix("mjSOL_").lower()}@validation'
    for field in FIELDS:
        assert getattr(actual, field).shape == (len(references), references[0].qacc.size)
    for index, reference in enumerate(references):
        got = {name: getattr(actual, name)[index] for name in FIELDS}
        want = {name: getattr(reference, name) for name in FIELDS}
        try:
            testing.assert_fields(got, want, segment, 'boxstack', actual.qacc.dtype)
        except AssertionError as error:
            role = 'active' if reference.nefc else 'empty'
            raise AssertionError(f'env {index} ({role}): {error}') from error


@pytest.mark.parametrize('recipe', BOXSTACK, ids=lambda recipe: recipe.solver.name)
@pytest.mark.parametrize('empty_first', [False, True], ids=['active-first', 'empty-first'])
def test_mixed_exit_fixture(recipe, empty_first):
    mjm, sources, model, batch, references = mixed_inputs(recipe, empty_first)
    for source in sources:
        mujoco.mj_fwdConstraint(mjm, source)
    result = loader.put_data(mjm, sources, model)
    check_exit(result, references, recipe.solver)

    empty = 0 if empty_first else 1
    stale = result.qfrc_constraint.copy()
    stale[empty] = batch.qfrc_constraint[empty]
    with pytest.raises(AssertionError, match=rf'env {empty} \(empty\): qfrc_constraint'):
        check_exit(result.replace(qfrc_constraint=stale), references, recipe.solver)

    all_empty = result.replace(qacc=batch.qacc_smooth, qfrc_constraint=np.zeros_like(stale))
    with pytest.raises(AssertionError, match=rf'env {1 - empty} \(active\): qacc'):
        check_exit(all_empty, references, recipe.solver)
