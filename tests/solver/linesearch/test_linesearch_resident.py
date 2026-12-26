"""Exercise the resident search/refresh boundary with physical G=1 batches."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.solver.core.solver_common.reference import init_context, update_constraint
from tests.solver.linesearch.test_search_constraint_refresh import refresh_inputs
from tests.solver.linesearch.test_finite_budget import compare
from tests.solver.core.test_solver_common import compare as compare_refresh
from tests.solver.linesearch.test_linesearch_batch import capture
from tests.solver.linesearch.test_newton_linesearch_budget import problem
from tests.solver.linesearch.test_solver_linesearch import scalar_problem
from tests.support import compiled


@pytest.fixture(params=[pytest.param('simulator', marks=pytest.mark.simulator),
                        pytest.param('compiled', marks=pytest.mark.compiled)])
def level(request):
    return request.param


def _launch(kernel, args, level, path):
    from tests.support import kernel_contract_checks as _testing

    if level == 'simulator':
        with _testing.simulator_only():
            return kernel.simulate_batch(*args)
    compiler = compiled.namespace()
    neff, result = compiler['compile_trn2'](kernel.function, *args, artifacts_dir=str(path), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    return result


def _run(inputs, level, folder, indices):
    from neuron_sim.solver.core.solver_common import kernel as _solver
    from neuron_sim.solver.linesearch.solver_linesearch import kernel as _solver_linesearch
    from neuron_sim.solver.linesearch import linesearch_resident

    model, data, ctx = inputs
    histories, (fresh, alpha, delta) = capture(inputs)
    child = linesearch_resident.plan(model)
    search, refresh = child.steps
    assert search.target is _solver_linesearch.build(model)
    assert refresh.target is _solver.build(model, update_only=True)
    diagnostic = _solver_linesearch._build(model, 1, diagnostics=True)
    values = {name: getattr(ctx if hasattr(ctx, name) else data, name) for name in child.inputs if name != 'direction'}
    if 'direction' in child.inputs:
        values['direction'] = ctx.search
    batch = SimpleNamespace(nenv=data.nenv, **{port: values[name] for port, name in search.inputs.items()})
    chunks = {name: [] for name in child.outputs}
    for index, args in enumerate(search.target.batches(batch)):
        offset = index * 128
        count = min(128, data.nenv - offset)
        state = dict(zip(search.inputs.values(), args, strict=True))
        state['qacc_smooth'] = values['qacc_smooth'][np.where(np.arange(128) < count, offset + np.arange(128), 0)]
        for stage in child.steps:
            leaf = stage.target
            bound = tuple(state[stage.inputs[key]].reshape(shape)
                          for key, shape in zip(leaf.input_names, leaf.shapes, strict=True))
            result = _launch(leaf, bound, level, folder / f'{stage.name}_{index}')
            state.update({stage.outputs[key]: value for key, value in zip(leaf.output_names, result, strict=True)})
        observed = _launch(diagnostic, args, level, folder / f'trace_{index}')
        trace = dict(zip(diagnostic.output_names, observed, strict=True))
        for key, name in search.outputs.items():
            np.testing.assert_array_equal(trace[key], state[name], strict=True)
        valid = slice(offset, offset + count)
        np.testing.assert_array_equal(trace['neval'].ravel()[:count], [len(row) for row in histories[valid]])
        np.testing.assert_array_equal(trace['source_index'].ravel()[:count], indices[valid])
        for key, name in child.outputs.items():
            chunks[key].append(state[name][:count])
    expected = dict(alpha=alpha, improvement=-delta)
    expected.update({key: getattr(fresh, key) for key in child.outputs if key not in expected})
    actual = {key: np.concatenate(parts).reshape(expected[key].shape) for key, parts in chunks.items()}
    fields = dict(ls_step='alpha', ls_improvement='improvement', qacc='qacc', qfrc_constraint='Ma', Jaref='Jaref')
    compare(level, {field: actual[key] for field, key in fields.items()},
            {field: expected[key] for field, key in fields.items()})
    point = replace(ctx, **{key: actual[key] for key in ('qacc', 'Ma', 'Jaref')})
    replay = update_constraint(model, data, point)
    forces = dict(solver_cost='cost', qfrc_constraint='qfrc_constraint', efc_force='efc_force')
    for reference in (fresh, replay):
        compare(level, {field: actual[key] for field, key in forces.items()},
                {field: getattr(reference, key) for field, key in forces.items()})
    np.testing.assert_array_equal(actual['active'], replay.active)
    compare_refresh('*', refresh.target, SimpleNamespace(**actual), replay,
                    keys=[key for key in ('h', 'dm', 'u', 'gauss') if key in actual])
    expected.update({key: getattr(replay, key) for key in refresh.outputs})
    return histories, actual


@pytest.mark.parametrize('budget,source', [(2, 0), (3, 2), (4, 2)])
def test_finite_budget(budget, source, level, tmp_path):
    (_, _, original), mjm, start, _, _ = problem(budget, False)
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.put_data(mjm, [start], model, np.float32)
    ctx = replace(init_context(model, data, data.qacc_smooth), search=original.search.astype(np.float32))
    histories, result = _run((model, data, ctx), level, tmp_path, [source])
    assert len(histories[0]) == budget
    if budget == 4:
        assert result['alpha'][0] != histories[0][-1, 0]
    if not source:
        assert result['alpha'][0] == result['improvement'][0] == 0


@pytest.mark.parametrize('solver', ['CG', 'Newton'])
def test_selected_not_last(solver, level, tmp_path):
    cases = ['earlier', 'reject', 'idle', 'reject', 'idle', 'earlier', 'reject']
    model, data, origin, direction = refresh_inputs(np.float32, cases, 3, solver)
    scale = np.array([1, -2, 1, .5, 2, -4, 1], np.float32)[:, None]
    data = data.replace(M=data.M * scale**2, efc_J=data.efc_J * scale[:, None],
                        qacc_smooth=data.qacc_smooth / scale, qfrc_smooth=data.qfrc_smooth * scale)
    ctx = replace(init_context(model, data, origin / scale), search=direction / scale)
    histories, result = _run((model, data, ctx), level, tmp_path, [1, 2, 0, 2, 0, 1, 2])
    assert histories[0][-1, 0] == 1 and result['alpha'][0] == 2
    assert histories[1][-1, 0] == .5 and result['alpha'][2] == 0


def test_early_stop_and_tail(level, tmp_path):
    targets = np.resize([1.984375, .8125, .8125], 129)
    model, data, ctx = scalar_problem([-3] * len(targets), targets, np.float32, iterations=4, tolerance=.02)
    direction = ctx.search.copy()
    direction[2] = 0
    indices = np.where(targets > 1, 2, 3)
    indices[2] = 0
    histories, result = _run((model, data, replace(ctx, search=direction)), level, tmp_path, indices)
    assert [len(histories[index]) for index in (0, 1, 2, 128)] == [3, 4, 0, 4]
    assert result['qacc'][128] != result['qacc'][0]


@pytest.mark.simulator
@pytest.mark.parametrize('solver', ['CG', 'Newton'])
@pytest.mark.parametrize('budget', [1, 3, 6])
def test_nested_plan(solver, budget):
    from neuron_sim.runtime import resident_plan as resident
    from neuron_sim.solver.core.solver_common import kernel as _solver
    from neuron_sim.solver.linesearch.solver_linesearch import kernel as _solver_linesearch
    from neuron_sim.solver.linesearch import linesearch_resident

    model = refresh_inputs(np.float32, ['idle'], budget, solver)[0]
    child = linesearch_resident.plan(model)
    init = _solver.build(model)
    inputs = {name: name for name in init.input_names}
    initial = {key: f'entry_{key}' for key in init.output_names}
    accepted = {key: f'next_{key}' for key in child.outputs}
    specs = {**child.inputs, **{key: child.values[name] for key, name in child.outputs.items()}}
    auxiliary = {key: specs[key] for key in initial if not isinstance(specs[key], str) or key == 'active'}
    values = {name: specs[key] for ports in (initial, accepted) for key, name in ports.items()}
    direction = 'direction' if solver == 'CG' else 'search'
    incoming = {key: initial.get(key, key) for key in child.inputs}
    incoming[direction] = 'qacc_warmstart'
    root = resident.Plan(dict(inputs, qacc_warmstart='qacc_warmstart'), values, (
        resident.Stage('init', init, inputs, initial, auxiliary=auxiliary),
        resident.Stage('round', child, incoming, accepted),
    ), {'qacc': accepted['qacc']})
    _, search, refresh = resident.build(model, root).steps
    assert search.inputs['search'] == 'qacc_warmstart'
    assert search.inputs['M'] == 'M' and search.inputs['efc_J'] == 'efc_J'
    assert set(search.outputs) == set(_solver_linesearch.BINDING.writes)
    for key in ('qacc', 'Ma', 'Jaref'):
        assert refresh.inputs[key] == search.outputs[key] == accepted[key]
    assert refresh.inputs['fri'] == initial['fri']
    assert 0 < search.kernel.sbuf_peak <= 212984
