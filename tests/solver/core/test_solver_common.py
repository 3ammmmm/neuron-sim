"""Solver state and constraint objective against MuJoCo, the kernel against the reference, and two resident
solver rounds with independent reference and simulator histories.
"""

import copy
import json
from dataclasses import fields, replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

import neuron_sim
from neuron_sim.runtime import layout_constraint, loader
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.solver.core.solver_common import reference as solver
from neuron_sim.solver.core.solver_common import reference as numpy_ref
from neuron_sim.solver.core.solver_common import reference as _solver
from neuron_sim.solver.cg.solve_cg import reference as solve_cg
from neuron_sim.solver.newton.solve_newton import reference as solve_newton
from neuron_sim.types import make_data_class
from tests.support import compiled
from tests.support import fixtures as testing
from tests.support.solver.newton_iter_inputs import pack
from tests.support.cases.cg_direction_cases import DirectionInputs, reference_direction
from tests.solver.core.test_newton_direction_witness import expected_direction, newton_witness
from tests.support.mujoco_reference import metrics
from tests.support.mujoco_reference import runner
from tests.support.mujoco_reference import segments


def check(model, field, actual, reference, rounded):
    """Calibrate each float32 field separately."""
    segment = 'solve_newton@training'
    if rounded is None:
        testing.assert_fields({field: actual}, {field: reference}, segment, model, np.float64)
        return
    table = json.loads((testing._TEST_ASSETS / 'tolerances.json').read_text())['segments']
    entry = testing._entry(table, segment, model, field)
    assert actual.dtype == np.float32 and rounded.dtype == reference.dtype == np.float64
    assert actual.shape == rounded.shape == reference.shape
    scale = np.abs(reference) + entry['floor']
    error = np.abs(rounded - reference) / scale
    assert np.isfinite(error).all()
    tolerance = max(entry['float32'], 8 * np.percentile(error, 99)) if error.size else entry['float32']
    maximum = np.max(np.abs(actual - reference) / scale, initial=0.)
    assert maximum <= tolerance, f'{field}: {maximum} > {tolerance}'


def c_reference(mjm, sources, model, round_inputs=False):
    forces, costs, gauss = [], [], []
    for original in sources:
        source = copy.copy(original)
        if round_inputs:
            for name in ('efc_J', 'efc_aref', 'efc_D', 'efc_frictionloss', 'M', 'qacc', 'qacc_smooth', 'qfrc_smooth'):
                value = getattr(source, name)
                value[:] = value.astype(np.float32)
            source.efc_R[:] = 1 / source.efc_D
            friction = source.contact.friction
            friction[:] = friction.astype(np.float32)
            source.contact.mu[:] = friction[:, 0] / np.sqrt(float(np.float32(mjm.opt.impratio)))
        jar = np.empty(source.nefc)
        cost = np.empty(1)
        mujoco.mj_mulJacVec(mjm, source, jar, source.qacc_smooth)
        mujoco.mj_constraintUpdate(mjm, source, jar - source.efc_aref, cost)
        costs.append(cost[0])
        product = np.empty(mjm.nv)
        change = source.qacc - source.qacc_smooth
        if round_inputs:
            mujoco.mj_mulM(mjm, source, product, source.qacc)
            gauss.append(0.5 * ((product - source.qfrc_smooth) @ change))
            mujoco.mj_mulJacVec(mjm, source, jar, source.qacc)
            mujoco.mj_constraintUpdate(mjm, source, jar - source.efc_aref, None)
            forces.append(source)
        else:
            mujoco.mj_mulM(mjm, source, product, change)
            gauss.append(0.5 * (product @ change))
            forces.append(original)
    data = loader.put_data(mjm, forces, model)
    return dict(efc_force=data.efc_force, qfrc_constraint=data.qfrc_constraint,
                cost=np.asarray(costs), gauss=np.asarray(gauss))


@pytest.mark.parametrize('name,index', [('humanoid', 0), ('constraints', 0), ('boxstack', 0),
                                        ('boxstack', 1), ('quadratic_frictionloss', 0)])
@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_mujoco(name, index, dtype):
    mjm = testing.model(name, index)
    sources = testing.staged(mjm, testing.states(mjm, 8), 'mj_forward')
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, sources, model, dtype)
    ctx = solver.init_context(model, data, data.qacc)
    smooth = solver.init_context(model, data, data.qacc_smooth)
    reference = c_reference(mjm, sources, model)
    rounded = c_reference(mjm, sources, model, round_inputs=True) if dtype == np.float32 else {}
    for key, expected in reference.items():
        field = 'solver_cost' if key in ('cost', 'gauss') else key
        actual = smooth.cost if key == 'cost' else getattr(ctx, key)
        check(name, field, actual, expected, rounded.get(key))
    np.testing.assert_array_equal(smooth.gauss, 0)


def test_frictionloss():
    mjm = testing.model('quadratic_frictionloss')
    model = loader.put_model(mjm)
    sources = testing.staged(mjm, testing.states(mjm, 7), 'mj_forward')
    data = loader.put_data(mjm, sources, model)
    active = np.zeros_like(data.efc_active)
    active[:-1, 0] = True
    data = data.replace(efc_active=active, efc_D=np.full_like(data.efc_D, 2),
                        efc_frictionloss=np.full_like(data.efc_force, 4))
    ctx = solver.init_context(model, data, data.qacc_smooth)
    jar = np.full_like(ctx.Jaref, -99)
    jar[:, 0] = [-3, -2, -1, 0, 2, 3, -3]
    result = solver.update_constraint(model, data, replace(ctx, Jaref=jar))
    np.testing.assert_array_equal(result.active[:, 0], [False, False, True, True, False, False, False])
    np.testing.assert_array_equal(result.efc_force[:, 0], [4, 4, 2, 0, -4, -4, 0])
    np.testing.assert_array_equal(result.efc_force[:, 1:], 0)
    np.testing.assert_array_equal(result.cost, [8, 4, 1, 0, 4, 8, 0])
    np.testing.assert_array_equal(result.prev_cost, ctx.cost)
    assert np.isposinf(ctx.prev_cost).all()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_elliptic_zones(dtype):
    mjm = testing.model('boxstack', 1)
    mjm.opt.impratio = 1
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, testing.staged(mjm, testing.states(mjm, 5), 'mj_forward'), model, dtype)
    address = make_constraint_layout(model).contact_efc_address[0]
    block = slice(address, address + 4)
    active = np.zeros_like(data.efc_active)
    active[:4, block] = True
    friction = np.ones_like(data.contact_friction)
    friction[..., 1] = 2
    mass = np.full_like(data.efc_D, 4)
    mass[:, address + 2] = 16
    data = data.replace(efc_active=active, contact_friction=friction, efc_D=mass)
    ctx = solver.init_context(model, data, data.qacc_smooth)
    jar = np.full_like(ctx.Jaref, -20)
    jar[:, block] = [[3, 2, 0, 0], [-3, 2, 0, 0], [1, 2, 0, 0], [0, 0, 0, 0], [1, 2, 0, 0]]
    result = solver.update_constraint(model, data, replace(ctx, Jaref=jar))
    np.testing.assert_array_equal(result.active[:, block], np.broadcast_to([[0], [1], [0], [0], [0]], (5, 4)))
    np.testing.assert_array_equal(result.cost, [0, 26, 1, 0, 0])
    np.testing.assert_array_equal(result.efc_force[:, block],
                                  [[0]*4, [12, -8, 0, 0], [2, -2, 0, 0], [0]*4, [0]*4])
    expected = np.zeros_like(result.h)
    expected[2, 0, :4, :4] = [[2, -2, 0, 0], [-2, 2, 0, 0], [0, 0, 4, 0], [0, 0, 0, 1]]
    np.testing.assert_array_equal(result.h, expected)
    for field in fields(result):
        array = getattr(result, field.name)
        if array.dtype.kind == 'f':
            assert array.dtype == dtype


def test_batch_and_rescale():
    mjm = testing.model('boxstack', 1)
    model = loader.put_model(mjm)
    sources = testing.staged(mjm, testing.states(mjm, 5), 'mj_forward')
    data = loader.put_data(mjm, sources, model)
    batch = solver.init_context(model, data, data.qacc)
    for env, source in enumerate(sources):
        data = loader.put_data(mjm, [source], model)
        single = solver.init_context(model, data, data.qacc)
        for field in fields(batch):
            np.testing.assert_array_equal(getattr(batch, field.name)[env], getattr(single, field.name)[0])
    np.testing.assert_array_equal(solver.rescale(model, batch.cost), batch.cost / (mjm.nv * mjm.stat.meaninertia))


MODELS = [('humanoid', 0), ('constraints', 0), ('boxstack', 0), ('boxstack', 1), ('quadratic_frictionloss', 0)]


def fixture(name, index, count, *, impratio=None):
    from neuron_sim.solver.core.solver_common import kernel as _solver

    mjm = testing.model(name, index)
    if impratio is not None:
        mjm.opt.impratio = impratio
    model = loader.put_model(mjm).cast(np.float32)
    sources = testing.staged(mjm, testing.states(mjm, 8), 'mj_forward')
    data = loader.put_data(mjm, sources, model, np.float32)
    names = (*_solver.build(model).reads, 'efc_force', 'qfrc_constraint')
    values = {key: getattr(data, key)[np.arange(count) % 8] for key in names}
    values['qacc'] += np.random.default_rng(42).normal(size=(count, model.nv)).astype(np.float32)
    return model, make_data_class(values)(nenv=count, dtype=np.float32, **values)


def wrapper_data(kernel, data, context):
    values = {key: getattr(data, key) if hasattr(data, key) else getattr(context, key) for key in kernel.reads}
    values.update({key: np.zeros_like(getattr(context, key)) for key in kernel.writes})
    return make_data_class(values)(nenv=data.nenv, dtype=data.dtype, **values)


def constraint_bounds(data, ctx, force_entry):
    """Propagate the float32 rounding bound through the absolute values of the dot-product terms."""
    jac = np.abs(data.efc_J.astype(np.float64))
    rounding = 4 * np.finfo(np.float32).eps
    residual = rounding * ((jac * np.abs(data.qacc[:, None, :])).sum(axis=2) + np.abs(data.efc_aref))
    force = np.abs(ctx.efc_force.astype(np.float64))
    row_force = residual * data.efc_D + force_entry['kernel'] * (force + force_entry['floor'])
    generalized = (jac * row_force[..., None]).sum(axis=1) + rounding * (jac * force[..., None]).sum(axis=1)
    return dict(Jaref=residual, efc_force=row_force, qfrc_constraint=generalized)


def compare(name, kernel, result, ctx, data=None, *, keys=None):
    table = json.loads((testing._TEST_ASSETS / 'tolerances.json').read_text())['segments']
    bounds = {} if data is None else constraint_bounds(
        data, ctx, testing._entry(table, 'solve_newton@training', name, 'efc_force'))
    errors = {}
    failures = {}
    for key in kernel.writes if keys is None else keys:
        expected = getattr(ctx, key)
        got = getattr(result, key)
        assert got.shape == expected.shape and got.dtype == expected.dtype
        if expected.dtype == bool:
            np.testing.assert_array_equal(got, expected)
            errors[key] = 0.
            continue
        field = {'gauss': 'solver_cost', 'cost': 'solver_cost', 'Ma': 'qfrc_constraint'}.get(key, key)
        if field in ('efc_force', 'qfrc_constraint', 'solver_cost'):
            entry = testing._entry(table, 'solve_newton@training', name, field)
        else:
            entry = testing._entry(table, 'solve_m', '*', 'solve_m_residual')
        bound = bounds.get(key, entry['kernel'] * (abs(expected.astype(np.float64)) + entry['floor']))
        delta = abs(got.astype(np.float64) - expected)
        ratio = np.divide(delta, bound, out=np.where(delta == 0, 0., np.inf), where=bound != 0)
        errors[key] = float(ratio.max(initial=0.))
        if not errors[key] <= 1:
            failures[key] = (errors[key], np.unravel_index(ratio.argmax(), ratio.shape))
    assert not failures, (name, failures)
    return errors


def compare_model(name, model, kernel, result, ctx, data):
    """Isolate downstream rounding by replaying the measured Jaref."""
    replay = numpy_ref.update_constraint(model, data, replace(ctx, Jaref=result.Jaref))
    original = compare(name, kernel, result, ctx, data, keys=[key for key in kernel.writes if key not in ('u', 'h')])
    matched = compare(name, kernel, result, replay, keys=('u', 'h', 'efc_force', 'qfrc_constraint', 'cost', 'active'))
    return original, matched


def run_wrapper(kernel, packed, level, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    if level == 'simulator':
        with _testing.simulator_only():
            return kernel.simulate(packed)
    compiler = compiled.fresh()
    neff, outputs = compiler.compile_trn2(kernel.function, *next(kernel.batches(packed)),
                                          artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    fields = {}
    for key, value in zip(kernel.output_names, outputs, strict=True):
        target = getattr(packed, key)
        if target.dtype == bool:
            assert np.all((value == 0) | (value == 1))
        fields[key] = value.reshape(128 * kernel.G, -1)[:packed.nenv].reshape(target.shape).astype(target.dtype)
    return packed.replace(**fields)


@pytest.mark.parametrize('name,index', MODELS)
@pytest.mark.parametrize('level', [pytest.param('simulator', marks=pytest.mark.simulator),
                                   pytest.param('compiled', marks=pytest.mark.compiled)])
def test_model(name, index, level, tmp_path):
    from neuron_sim.solver.core.solver_common import kernel as _solver

    model, data = fixture(name, index, 128)
    ctx = numpy_ref.init_context(model, data, data.qacc)
    kernel = _solver.build(model)
    actual = run_wrapper(kernel, wrapper_data(kernel, data, ctx), level, tmp_path)
    compare_model(name, model, kernel, actual, ctx, data)


@pytest.mark.simulator
def test_force_bound_detects_one_percent():
    from neuron_sim.solver.core.solver_common import kernel as _solver

    model, data = fixture('boxstack', 0, 128)
    ctx = numpy_ref.init_context(model, data, data.qacc)
    force = ctx.efc_force.copy()
    row = np.argmax(np.abs(force[69]))
    assert data.efc_active[69, row] and force[69, row] != 0
    force[69, row] *= 1.01
    with pytest.raises(AssertionError, match='efc_force'):
        compare('boxstack', _solver.build(model), replace(ctx, efc_force=force), ctx, data)


def run_update(model, data, residual, level='simulator', tmp_path=None):
    from neuron_sim.solver.core.solver_common import kernel as _solver

    ctx = replace(numpy_ref.init_context(model, data, data.qacc_smooth), Jaref=residual)
    data = data.replace(qacc=data.qacc_smooth)
    kernel = _solver.build(model, update_only=True)
    result = run_wrapper(kernel, wrapper_data(kernel, data, ctx), level, tmp_path)
    return result, numpy_ref.update_constraint(model, data, ctx)


@pytest.mark.parametrize('level', [pytest.param('simulator', marks=pytest.mark.simulator),
                                   pytest.param('compiled', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('mass,jar,enabled,force,state,cost', [
    ([2, 4], [3, 3], [1, 1], [-4, -4], [0, 0], [8, 10]),
    ([2, 2, 2, 2, 2, 2, 0, 2], [-3, -2, -1, 0, 2, 3, 3, -3], [1]*7 + [0],
     [4, 4, 2, 0, -4, -4, 0, 0], [0, 0, 1, 1, 0, 0, 1, 0], [8, 4, 1, 0, 4, 8, 0, 0]),
])
def test_runtime_friction(mass, jar, enabled, force, state, cost, level, tmp_path):
    model, data = fixture('quadratic_frictionloss', 0, len(mass))
    data.efc_active[:] = False
    data.efc_active[:, 0] = enabled
    data.efc_D[:, 0] = mass
    data.efc_frictionloss[:, 0] = 4
    residual = np.full_like(data.efc_force, -99)
    residual[:, 0] = jar
    result, _ = run_update(model, data, residual, level, tmp_path)
    np.testing.assert_array_equal(result.efc_force[:, 0], force)
    np.testing.assert_array_equal(result.efc_force[:, 1:], 0)
    np.testing.assert_array_equal(result.active[:, 0], state)
    np.testing.assert_array_equal(result.gauss, 0)
    np.testing.assert_array_equal(result.cost, cost)


@pytest.mark.simulator
def test_cone_zones():
    from neuron_sim.solver.core.solver_common import kernel as _solver

    model, data = fixture('boxstack', 1, 5, impratio=1.)
    address = make_constraint_layout(model).contact_efc_address[0]
    block = slice(address, address + 4)
    data.efc_active[:] = False
    data.efc_active[:4, block] = True
    data.contact_friction[:] = 1
    data.contact_friction[..., 1] = 2
    data.efc_D[:] = 4
    data.efc_D[:, address + 2] = 16
    jar = np.full_like(data.efc_force, -20)
    jar[:, block] = [[3, 2, 0, 0], [-3, 2, 0, 0], [1, 2, 0, 0], [0]*4, [1, 2, 0, 0]]
    result, ctx = run_update(model, data, jar)
    np.testing.assert_array_equal(result.cost, [0, 26, 1, 0, 0])
    compare('boxstack', _solver.build(model, update_only=True), result, ctx)


@pytest.mark.simulator
def test_padding(monkeypatch):
    from neuron_sim.solver.core.solver_common import kernel as _solver
    from tests.support import kernel_contract_checks as _testing

    def staged(segment, name, count, seed):
        model, data = fixture(name, 0, count)
        ctx = numpy_ref.init_context(model, data, data.qacc)
        return model, wrapper_data(_solver.build(model), data, ctx)

    monkeypatch.setattr(_testing, 'fixture', staged)
    _testing.check_padding('solver_common', 'quadratic_frictionloss')


@pytest.mark.simulator
@pytest.mark.compiled
def test_build():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.core.solver_common import kernel as _solver
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_capacity('solver_common', 'humanoid', 1) > 0
    assert _testing.check_compiles('solver_common', 'quadratic_frictionloss') > 0
    model = loader.put_model(testing.model('constraints'))
    with pytest.raises(_conv.CapacityError, match=r'nv=.*nefc_max=.*G=64: .*212984'):
        _solver.build(model, 64)


def cg_workspace(data, start):
    from neuron_sim.solver.cg import cg_iteration

    empty = np.zeros(data.nenv, bool)
    values = {**vars(data), **vars(start)}
    values.update(entry_active=~empty, next_active=empty, committed=empty, rounds=np.zeros(data.nenv, np.int32),
                  direction=np.zeros_like(start.grad), searchold=np.zeros_like(start.search),
                  gradold=np.zeros_like(start.grad), Mgradold=np.zeros_like(start.Mgrad))
    names = dict.fromkeys(cg_iteration.BINDING.reads + cg_iteration.BINDING.writes)
    return make_data_class(names)(nenv=data.nenv, dtype=data.dtype, **{key: values[key].copy() for key in names})


def simulate(kernel, workspace):
    from tests.support import kernel_contract_checks as _testing

    with _testing.simulator_only():
        return kernel.simulate(workspace)


def require(results):
    assert results and all(item.ok for item in results), [item.line() for item in results if not item.ok]


def check_round(mjm, sources, model, name, key, before, after, running, *, cg, previous=None, numpy_ref=False):
    table = metrics.Tolerances.load()
    layout = layout_constraint.make_constraint_layout(model)
    direction = after.direction if cg and not numpy_ref else before.search
    for env in np.flatnonzero(running):
        source = sources[env]
        dest = layout_constraint._destinations(mjm, source, model, layout)
        rows = np.flatnonzero(dest >= 0)
        slots = dest[rows]
        search = direction[env]
        alpha = after.alpha[env]
        point = before.qacc[env]
        require(metrics.check_line_search(mjm, source, point, search, alpha, after.improvement[env],
                                          key, table, 'float32', name))
        carry = dict(Ma0=before.Ma[env], Jaref0=before.Jaref[env, slots], rows=rows)
        require(metrics.check_line_update(mjm, source, point, search, alpha, after.qacc[env], after.Ma[env],
                                          after.Jaref[env, slots], level='float32', **carry))
        if cg:
            mgrad = before.Mgrad[env] if numpy_ref else after.Mgradold[env]
            if previous is None:
                require(metrics.check_cg_direction(mjm, source, point, None, None, None, 0., key, table,
                                                   model=name, search=search, grad=before.grad[env],
                                                   Mgrad=mgrad if alpha else None, **carry))
            elif not numpy_ref:
                require(cg_next(mjm, source, key, table, previous, before, search, env, slots, rows,
                                mgrad if alpha else None))
            if alpha:
                require(metrics.check_cg_direction(mjm, source, point, search, before.grad[env], mgrad,
                                                   alpha, key, table, model=name, grad=after.grad[env],
                                                   search=after.search[env] if numpy_ref else None,
                                                   Mgrad=after.Mgrad[env] if numpy_ref else None, **carry))
        else:
            for state in (before, after):
                require(metrics.check_newton_direction(
                    mjm, source, state.qacc[env], key, table, model=name, search=state.search[env],
                    grad=state.grad[env], Mgrad=state.Mgrad[env], Ma=state.Ma[env],
                    Jaref=state.Jaref[env, slots], rows=rows, state=state.active[env, slots]))


def cg_next(mjm, source, key, table, start, first, search, env, slots, rows, mgrad=None):
    return metrics.check_cg_direction(
        mjm, source, start.qacc[env], first.direction[env], start.grad[env], first.Mgradold[env], first.alpha[env],
        key, table, model='boxstack', search=search, grad=first.grad[env], Mgrad=mgrad, Ma0=start.Ma[env],
        Jaref0=start.Jaref[env, slots], rows=rows)


def check_state(model, data, key, name, reference, result, cg):
    endpoint = replace(reference, qacc=result.qacc, Ma=result.Ma, Jaref=result.Jaref)
    replay = _solver.update_constraint(model, data, endpoint)
    for field in ('efc_force', 'qfrc_constraint', 'cost', 'gauss'):
        row = 'solver_cost' if field in ('cost', 'gauss') else field
        testing.assert_fields({row: getattr(result, field)}, {row: getattr(replay, field)}, key, name, np.float32)
    np.testing.assert_array_equal(result.grad, result.Ma - data.qfrc_smooth - result.qfrc_constraint)
    if not cg:
        np.testing.assert_array_equal(result.active, replay.active)
        np.testing.assert_array_equal(result.active, reference.active)
        np.testing.assert_array_equal(result.search, -result.Mgrad)
        np.testing.assert_array_equal(result.flags, data.flags)
        assert not result.not_spd.any()


def run_pair(solver, lanes, *, mixed=False, stale=None, equality=False):
    from neuron_sim.solver.newton import solve_newton_iter as _solve_newton_iter
    from neuron_sim.solver.cg import cg_iteration

    cg = solver is solve_cg
    mode = 'validation' if (mixed or equality) and not cg else 'training'
    segment = 'solve_cg' if cg else 'solve_newton'
    key = f'{segment}@{mode}'
    if equality:
        mjm, source = newton_witness()
        mjm.opt.iterations, mjm.opt.tolerance = 100, 1e-8
        sources, name = [source], '*'
    else:
        name = 'boxstack'
        case = runner.build_case(segments.get(segment), name, str(neuron_sim.asset('boxstack/boxstack.xml')),
                                 variant=mode, seed=6, group=0, nenv=3,
                                 opt={'ls_iterations': 1 if cg and mixed else 3})
        mjm, sources = case.mjm_e, [case.inputs[lane] for lane in lanes]
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.put_data(mjm, sources, model, np.float32)
    initial = solver.init(model, data)
    start = cg_workspace(data, initial) if cg else pack(data, initial)
    kernel = (cg_iteration if cg else _solve_newton_iter).build(model)
    running = np.ones(data.nenv, bool)
    continuing = running.copy()
    if mixed:
        continuing[::2] = False
    if equality:
        continuing[:] = False
        exact, mass = expected_direction(mjm, source, initial.qacc[0])
        assert not np.array_equal(exact, mass)
        testing.assert_fields({'qacc': start.search[0]}, {'qacc': exact}, key, name, np.float32)

    reference = initial
    before = start
    for index in range(2):
        candidate = solver.iteration(model, data, reference)
        commit = running & (candidate.alpha != 0)
        expected = solver._select(commit if cg else running, candidate, reference)
        check_round(mjm, sources, model, name, key, reference, candidate, running, cg=cg,
                    previous=initial if index else None, numpy_ref=True)
        result = simulate(kernel, before)
        if cg:
            np.testing.assert_array_equal(result.committed, commit)
            np.testing.assert_array_equal(result.next_active, commit)
            np.testing.assert_array_equal(result.rounds, index + 1)
            np.testing.assert_array_equal(result.gradold[commit], before.grad[commit])
            np.testing.assert_array_equal(result.searchold[commit], result.direction[commit])
            np.testing.assert_array_equal(result.alpha[~commit], 0.)
            np.testing.assert_array_equal(result.improvement[~commit], 0.)
            frozen = ~commit
            fields = set(kernel.writes) - {'direction', 'alpha', 'improvement', 'committed', 'next_active',
                                           'rounds', 'solver_niter'}
        else:
            np.testing.assert_array_equal(result.prev_cost[running], before.cost[running])
            frozen = ~running
            fields = set(kernel.writes) - {'solver_niter'}
        for field in fields:
            np.testing.assert_array_equal(getattr(result, field)[frozen], getattr(before, field)[frozen], err_msg=field)
        check_round(mjm, sources, model, name, key, before, result, running, cg=cg,
                    previous=start if index else None)
        check_state(model, data, key, name, expected, result, cg)
        np.testing.assert_array_equal(result.alpha[running] > 0, commit[running])
        assert np.all(commit[continuing])
        assert np.all(np.any(result.qacc[commit] != before.qacc[commit], axis=1))
        if not index:
            np.testing.assert_array_equal(result.next_active if cg else ~result.done, continuing)
            if cg:
                inputs = DirectionInputs(initial.search, expected.grad, initial.grad, expected.Mgrad, initial.Mgrad)
                _, beta, direction = reference_direction(inputs)
                assert np.all(beta[continuing] != 0)
                testing.assert_fields({'qacc': expected.search[continuing]}, {'qacc': direction[continuing]},
                                      key, name, np.float32)
            elif not equality:
                assert np.all(np.any(result.active[continuing] != start.active[continuing], axis=1))
            before = result.replace(entry_active=result.next_active) if cg else result
            running = continuing
        elif mixed:
            np.testing.assert_array_equal(result.next_active if cg else ~result.done, continuing)
        reference = expected

    original = before.direction if cg else start.search
    second = result.direction if cg else before.search
    assert np.all(np.any(second[continuing] != original[continuing], axis=1))
    if stale:
        corrupted = before.replace(**{stale: getattr(start, stale).copy()})
        wrong = simulate(kernel, corrupted)
        source = sources[0]
        dest = layout_constraint._destinations(mjm, source, model, layout_constraint.make_constraint_layout(model))
        rows = np.flatnonzero(dest >= 0)
        slots = dest[rows]
        table = metrics.Tolerances.load()
        if cg:
            checks = cg_next(mjm, source, key, table, start, before, wrong.direction[0], 0, slots, rows)
        else:
            checks = metrics.check_newton_direction(mjm, source, before.qacc[0], key, table, model=name,
                                                    search=corrupted.search[0], Ma=before.Ma[0], rows=rows,
                                                    Jaref=before.Jaref[0, slots], state=before.active[0, slots])
        assert any(item.field.endswith(':search') and not item.ok for item in checks)
        assert not np.array_equal(wrong.qacc, result.qacc)


@pytest.mark.simulator
@pytest.mark.parametrize('solver', [solve_cg, solve_newton], ids=['cg', 'newton'])
@pytest.mark.parametrize('lane', [0, 1])
def test_two_commits(solver, lane):
    run_pair(solver, [lane])


@pytest.mark.simulator
@pytest.mark.parametrize('solver', [solve_cg, solve_newton], ids=['cg', 'newton'])
@pytest.mark.parametrize('count', [7, 129])
def test_mixed_exit(solver, count):
    pair = (0, 1) if solver is solve_cg else (2, 0)
    run_pair(solver, [pair[index % 2] for index in range(count)], mixed=True)


@pytest.mark.simulator
@pytest.mark.parametrize('field', ['gradold', 'searchold'])
def test_cg_stale_history(field):
    run_pair(solve_cg, [1 if field == 'gradold' else 0], stale=field)


@pytest.mark.simulator
def test_newton_stale_search():
    run_pair(solve_newton, [0], stale='search')


@pytest.mark.simulator
def test_newton_quadratic_exit():
    run_pair(solve_newton, [0], equality=True)
