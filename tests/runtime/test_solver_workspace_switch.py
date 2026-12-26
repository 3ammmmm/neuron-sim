"""One physical snapshot, independent one-round solves and alternating scratch buffers."""

import copy
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import layout_constraint, loader
from neuron_sim.types import make_data_class
from tests.solver.newton.test_solver_switch_history_reference import SOLVERS, XML, _first, _source

CASES = {
    'mixed': ((.3125, .250244140625), (-16, -1), 2, 1),
    'inactive': ((0, .250244140625), (4, 5), 1, 0),
    'empty': ((0, 0), (4, 5), 0, 0),
    'full': ((.3125, -.296875), (100, -100), 2, 2),
}


def _round(solver, model, data):
    iteration, factor = solver.iteration, solver._chol.factor
    trace = SimpleNamespace(matrices=[])

    def record_factor(matrix):
        trace.matrices.append(matrix.copy())
        lower, failed = factor(matrix)
        trace.lower = lower
        return lower, failed

    def record_iteration(model, data, ctx):
        trace.start = ctx
        trace.end = iteration(model, data, ctx)
        return trace.end

    with patch.object(solver, 'iteration', record_iteration), patch.object(solver._chol, 'factor', record_factor):
        trace.output = solver.run(model, data)
    return trace


def _carry(trace):
    values = {**vars(trace.output), **vars(trace.end), 'lower': trace.lower, 'hessian': trace.matrices[-1],
              'gradold': trace.start.grad, 'Mgradold': trace.start.Mgrad, 'searchold': trace.start.search}
    values.update({name: getattr(trace.output, name) for name in ('qacc', 'efc_force', 'qfrc_constraint')})
    fields = {name: value for name, value in values.items() if isinstance(value, np.ndarray)}
    return make_data_class(fields)(nenv=trace.output.nenv, dtype=trace.output.dtype, **fields)


def _require(results):
    assert results and all(item.ok for item in results), [item.line() for item in results]


def _check_lane(metrics, table, mjm, source, slots, lane, case, trace, previous):
    cg = mjm.opt.solver == mujoco.mjtSolver.mjSOL_CG
    key = 'solve_cg@training' if cg else 'solve_newton@training'
    start, end = trace.start, trace.end
    level = start.search.dtype.name
    point = start.qacc[lane]
    np.testing.assert_array_equal(point, _first(mjm, source).astype(level))
    mass = np.empty((mjm.nv, mjm.nv))
    mujoco.mj_fullM(mjm, source, mass)
    jac = source.efc_J.reshape(-1, mjm.nv)
    probe = copy.copy(source)
    for index, ctx in enumerate((start, end)):
        mujoco.mj_constraintUpdate(mjm, probe, jac @ ctx.qacc[lane] - source.efc_aref, None)
        active = probe.efc_state == mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC
        if not index:
            assert (source.nefc, active.sum()) == CASES[case][2:]
        np.testing.assert_array_equal(ctx.active[lane, slots], active)
        if not cg:
            curvature = jac[active].T @ (source.efc_D[active, None] * jac[active])
            np.testing.assert_array_equal(trace.matrices[index][lane], mass + curvature)
            _require(metrics.check_newton_direction(mjm, source, ctx.qacc[lane], key, table, level,
                                                    search=ctx.search[lane], grad=ctx.grad[lane],
                                                    Mgrad=ctx.Mgrad[lane]))
    if cg:
        np.testing.assert_array_equal(trace.matrices[0][lane], mass)
        _require(metrics.check_cg_direction(mjm, source, point, None, None, None, 0., key, table, level,
                                            search=start.search[lane], grad=start.grad[lane], Mgrad=start.Mgrad[lane]))
        _require(metrics.check_cg_direction(mjm, source, point, start.search[lane], start.grad[lane], start.Mgrad[lane],
                                            end.alpha[lane], key, table, level, search=end.search[lane],
                                            grad=end.grad[lane], Mgrad=end.Mgrad[lane]))
    if previous is not None and CASES[case][3]:
        stale = dict(search=previous.start.search[lane], Mgrad=previous.start.Mgrad[lane], grad=start.grad[lane])
        if cg:
            wrong = metrics.check_cg_direction(mjm, source, point, None, None, None, 0., key, table, level, **stale)
        else:
            wrong = metrics.check_newton_direction(mjm, source, point, key, table, level, **stale)
        assert {item.field.split(':')[1] for item in wrong if not item.ok} == {'search', 'Mgrad'}
    if CASES[case][3]:
        assert end.alpha[lane] > 0
        _require(metrics.check_line_search(mjm, source, point, start.search[lane], end.alpha[lane],
                                           end.improvement[lane], key, table, level))
    else:
        np.testing.assert_array_equal(start.search[lane], 0)
        assert end.alpha[lane] == end.improvement[lane] == 0
        np.testing.assert_array_equal(end.qacc[lane], point)
    _require(metrics.check_line_update(mjm, source, point, start.search[lane], end.alpha[lane], level=level,
                                       qacc=trace.output.qacc[lane], Ma=end.Ma[lane], Jaref=end.Jaref[lane, slots]))
    np.testing.assert_array_equal(trace.output.qacc[lane], end.qacc[lane])
    for name in ('efc_force', 'qfrc_constraint'):
        actual = getattr(trace.output, name)[lane]
        if name == 'efc_force':
            actual = actual[slots]
        result = metrics.check_array(name, actual, getattr(probe, name), *table.lookup(key, name, level), level)
        _require([result])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('first,other', [('CG', 'Newton'), ('Newton', 'CG')])
@pytest.mark.parametrize('cases', [('mixed',), ('inactive', 'empty'), tuple(CASES)], ids=['mixed', 'zero', 'batch'])
def test_workspace_switch(monkeypatch, dtype, first, other, cases):
    from tests.support.mujoco_reference import metrics

    table = metrics.Tolerances.load()
    xml = XML.format(solver=first, warmstart='enable').replace('mass="1"', 'mass="2"')
    mjm = mujoco.MjModel.from_xml_string(xml)
    mjm.opt.iterations = 1
    sources = [_source(mjm, CASES[case][0], 0, CASES[case][1], dtype) for case in cases]
    models = {}
    for name, kind in [('CG', mujoco.mjtSolver.mjSOL_CG), ('Newton', mujoco.mjtSolver.mjSOL_NEWTON)]:
        model = copy.copy(mjm)
        model.opt.solver = kind
        models[name] = model, loader.put_model(model).cast(dtype)
    base = models[first][1]
    snapshot = loader.put_data(mjm, sources, base, dtype)
    layout = layout_constraint.make_constraint_layout(base)
    slots = [layout_constraint._destinations(mjm, source, base, layout) for source in sources]
    clean = {name: _round(solver, models[name][1], copy.deepcopy(snapshot)) for name, solver in SOLVERS.items()}
    previous = None
    for name in (first, other, first):
        solver = SOLVERS[name]
        model, engine = models[name]
        data = copy.deepcopy(snapshot) if previous is None else _carry(previous)
        trace = _round(solver, engine, data)
        for field in solver.BINDING.reads:
            np.testing.assert_array_equal(getattr(data, field), getattr(snapshot, field), err_msg=field)
        for stage in ('start', 'end', 'output'):
            actual, expected = getattr(trace, stage), getattr(clean[name], stage)
            fields = solver.BINDING.writes if stage == 'output' else vars(expected)
            for field in fields:
                if field != 'solver_niter':
                    np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field), err_msg=field)
        assert trace.start.search.dtype == trace.end.search.dtype == dtype
        for lane, case in enumerate(cases):
            _check_lane(metrics, table, model, sources[lane], slots[lane], lane, case, trace, previous)
        previous = trace
