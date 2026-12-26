"""Present distinct last-commit CG iterates on either side of the final acceptance decision."""

from copy import copy

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.cg.solve_cg import reference as solve_cg
from tests.solver.cg.test_cg_last_commit import _exit_fields
from tests.runtime.test_launcher_behaviour import CG, _before_constraint, mjref
from tests.solver.cg.test_cg_commit_force import execute

SEGMENT = 'solve_cg@training'
MODEL = 'boxstack'


def _c_force(mjm, source, model, data, ctx):
    tagged = copy(source)
    tagged.efc_force[:] = np.arange(source.nefc) + 1
    tags = loader.put_data(mjm, [tagged], model, dtype=np.float32).efc_force[data.efc_active].astype(int)
    np.testing.assert_array_equal(np.sort(tags), np.arange(source.nefc) + 1)
    compact = np.empty(source.nefc)
    compact[tags - 1] = ctx.efc_force[data.efc_active]
    result = np.empty(mjm.nv)
    mujoco.mj_mulJacTVec(mjm, source, result, compact)
    return result


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('budget,nenv', [(2, 1), (3, 7), (2, 129)])
def test_last_commit(budget, nenv, compiled, tmp_path):
    from neuron_sim.solver.cg import cg_fixed_exit as _cg_fixed_exit
    from tests.support import kernel_contract_checks as _testing
    mjm, source = _before_constraint('training', 0.)
    mjm.opt.iterations = budget
    mjref.scrub(source, CG.scrub)
    source.solver_niter[:] = 0
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.put_data(mjm, [source], model, dtype=np.float32)
    current = solve_cg.init(model, data)
    for _ in range(budget - 1):
        current = solve_cg.iteration(model, data, current)
        assert current.alpha[0] > 0
    proposed = solve_cg.iteration(model, data, current)
    assert proposed.alpha[0] > 0
    old, new = (_exit_fields(ctx, data) for ctx in (current, proposed))
    c_old, c_new = (_c_force(mjm, source, model, data, ctx) for ctx in (current, proposed))
    case = np.arange(nenv) % 3
    active = case != 2
    alpha = np.where(case == 1, np.float32(0.), proposed.alpha[0])
    accepted = (case == 0)[:, None]
    row_mask = data.efc_active

    def batch(value):
        return np.repeat(value, nenv, axis=0)

    fields = dict(active=active, alpha=alpha, qacc=batch(current.qacc), candidate_qacc=batch(proposed.qacc),
                  efc_force=batch(np.where(row_mask, current.efc_force, 7.)),
                  candidate_force=batch(np.where(row_mask, proposed.efc_force, -9.)), efc_active=batch(row_mask),
                  efc_J=batch(np.where(row_mask[:, :, None], data.efc_J, 3.)),
                  qfrc_constraint=batch(data.qfrc_constraint))
    kernel = _cg_fixed_exit.build(model, (nenv + 127) // 128)
    got = execute(kernel, fields, compiled, tmp_path)
    for name in kernel.writes:
        expected = {name: np.where(accepted, new[name], old[name]).astype(np.float32)}
        wrong = {name: np.where(accepted, old[name], new[name]).astype(np.float32)}
        for kind in np.unique(case):
            lanes = case == kind
            with pytest.raises(AssertionError, match=rf'^{name}: .* > '):
                _testing.assert_kernel_fields(SEGMENT, MODEL, {name: wrong[name][lanes]}, {name: expected[name][lanes]})
        _testing.assert_kernel_fields(SEGMENT, MODEL, {name: got[name]}, expected)
        testing.assert_fields({name: got[name]}, {name: np.where(accepted, new[name], old[name])},
                              SEGMENT, MODEL, np.float32)
    testing.assert_fields({'qfrc_constraint': got['qfrc_constraint']},
                          {'qfrc_constraint': np.where(accepted, c_new, c_old)}, SEGMENT, MODEL, np.float32)
