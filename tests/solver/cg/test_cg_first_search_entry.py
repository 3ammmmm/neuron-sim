"""Compare both executions of the resident CG entry with the first actual search."""

import numpy as np
import pytest

from neuron_sim.runtime import layout, layout_constraint, loader
from tests.support import fixtures as testing
from tests.solver.cg.test_cg_first_search_input import SearchInput, _observe, _reference
from tests.runtime.test_launcher_behaviour import CG, _before_constraint, metrics, mjref
from tests.constraint.core.test_efc_jac import compile_program
from tests.solver.core.test_cg_initial_direction import _starts
from tests.solver.core.test_cg_warmstart_inputs import cg_warmstart_inputs


def _case(nenv):
    if nenv == 1:
        mjm, source = _before_constraint('training', 0.)
        mjref.scrub(source, CG.scrub)
        source.solver_niter[:] = 0
        model = loader.put_model(mjm).cast(np.float32)
        pair = loader.put_data(mjm, [source], model, np.float32)
        selected, _ = _starts(model, pair)
    else:
        model, pair, selected = cg_warmstart_inputs(np.float32)
        mjm = testing.model('boxstack')
        source, = testing.staged(mjm, testing.states(mjm, 1), 'mj_forward')
        mjm.opt.solver = model.opt.solver
    observed = _observe(model, pair)
    order = np.arange(nenv) % pair.nenv
    return mjm, source, model, layout._select(pair, order, nenv), selected[order], observed.Jaref[order]


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('nenv', [1, 2, 129])
def test_search_entry(nenv, level, tmp_path):
    import nki

    from neuron_sim.solver.cg import cg_first_search_entry as entry
    from tests.support import kernel_contract_checks as _testing

    mjm, source, model, data, selected, residual = _case(nenv)
    group = (nenv + 127) // 128
    kernel = entry.build(model, group)
    args, = kernel.batches(data)
    if level == 'nki':
        with _testing.simulator_only():
            outputs = nki.simulate(kernel.function)(*args)
    else:
        outputs, _, _ = compile_program(kernel, args, tmp_path)
    columns = []
    widths = (model.nv, residual.shape[1]) * 2
    for output, width in zip(outputs, widths, strict=True):
        assert output.shape == (128, group, width, 1)
        assert output.dtype == np.float32
        columns.append(output.reshape(-1, width)[:nenv])
    qacc, *search_input = columns
    np.testing.assert_array_equal(qacc.view(np.uint32), selected.view(np.uint32))
    actual = SearchInput(*search_input)
    active = data.efc_active
    testing.assert_fields({'Jaref': actual.Jaref[active]}, {'Jaref': residual[active]},
                          'solve_cg@training', 'boxstack', np.float32)
    for values in (actual.Jaref, actual.Jv):
        assert not np.any(values[~active])
    dest = layout_constraint._destinations(mjm, source, model, layout_constraint.make_constraint_layout(model))
    rows = np.flatnonzero(dest >= 0)
    slots = dest[rows]
    tols = metrics.Tolerances.load()

    def direction(env, inputs):
        return metrics.check_cg_direction(mjm, source, qacc[env], None, None, None, 0., 'solve_cg@training',
                                          tols, 'kernel', model='boxstack', search=inputs.search[env],
                                          Jv=inputs.Jv[env, slots], rows=rows)

    for env in range(nenv):
        np.testing.assert_array_equal(np.sort(slots), np.flatnonzero(active[env]))
        checks = direction(env, actual)
        assert {item.field for item in checks} == {'cg:search', 'cg:Jv'}
        assert all(item.ok for item in checks), (env, [item.line() for item in checks])
    if nenv == 2:
        np.testing.assert_array_equal(qacc, np.stack((data.qacc_warmstart[0], data.qacc_smooth[1])))
        other = np.stack((data.qacc_smooth[0], data.qacc_warmstart[1]))
        assert all(not item.ok for item in direction(0, _reference(model, data, other)))
        swapped = actual._replace(search=actual.search[::-1], Jv=actual.Jv[::-1])
        assert all(not item.ok for item in direction(0, swapped))
