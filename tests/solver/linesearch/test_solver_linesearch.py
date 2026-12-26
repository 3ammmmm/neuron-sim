# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/solver_test.py (MuJoCo 4.1.0).
# Changes: batched elliptic cancellation case.
from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.primitives.support.reference import mul_m
from neuron_sim.runtime import layout_constraint, loader
from neuron_sim.solver.core.solver_common.reference import init_context
from neuron_sim.solver.linesearch.solver_linesearch.reference import _newton, _prepare, linesearch
from neuron_sim.types import make_data_class
from tests.solver.core.test_solver_common import run_wrapper
from tests.support import fixtures as testing


def scalar_problem(start, smooth, dtype, iterations=2, tolerance=0, equality=False):
    joint = '' if equality else 'frictionloss="1"'
    constraint = '<equality><joint joint1="joint"/></equality>' if equality else ''
    mjm = mujoco.MjModel.from_xml_string(f"""<mujoco>
        <option ls_iterations="{iterations}" tolerance="{tolerance}" ls_tolerance="1"/>
        <worldbody><body><joint name="joint" type="slide" {joint}/><geom size=".1" mass="1"/></body></worldbody>
        {constraint}</mujoco>""")
    model = loader.put_model(mjm).cast(dtype)
    sources = testing.staged(mjm, testing.states(mjm, len(start)), 'mj_forward')
    data = loader.put_data(mjm, sources, model, dtype)
    smooth = np.asarray(smooth, dtype=dtype)[:, None]
    data = data.replace(qacc_smooth=smooth, qfrc_smooth=smooth, efc_D=np.ones_like(data.efc_D),
                        efc_aref=np.zeros_like(data.efc_aref))
    ctx = init_context(model, data, np.asarray(start, dtype=dtype)[:, None])
    return model, data, replace(ctx, search=np.ones_like(ctx.qacc))


def curvature_problem(direction):
    model, data, ctx = scalar_problem([4], [2], np.float32, iterations=1, equality=True)
    return model, data, replace(ctx, search=np.full_like(ctx.search, direction))


def kernel_candidates(model, data, ctx):
    """One fixed-width kernel round, independent of the public evaluation budget."""
    velocity = np.einsum('erv,ev->er', data.efc_J, ctx.search)
    evaluate, _ = _prepare(model, data, ctx, mul_m(model, data, ctx.search), velocity)
    start = evaluate(np.zeros_like(ctx.cost))
    trial = evaluate(_newton(start))
    lo, hi = sorted((start, trial), key=lambda point: point.alpha.item())
    return [start, trial, evaluate(_newton(lo)), evaluate(_newton(hi)), evaluate(trial.alpha / 2)]


def check(actual, expected, field='qacc'):
    testing.assert_fields({field: actual}, {field: np.asarray(expected, dtype=np.float64)},
                          'solve_newton@training', dtype=actual.dtype)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_single_quadratic(dtype):
    model, data, ctx = scalar_problem([4, -4, 1], [2, -2, 2], dtype, iterations=0, equality=True)
    result = linesearch(model, data, ctx)
    optimum = [[1], [-1], [1]]
    assert result.qacc.dtype == dtype
    check(result.qacc, optimum)
    np.testing.assert_array_equal(result.Ma, optimum)
    np.testing.assert_array_equal(result.Jaref, optimum)
    check(result.efc_force, [[-1], [1], [-1]], 'efc_force')
    np.testing.assert_array_equal(result.cost, [1, 1, 1])
    np.testing.assert_array_equal(result.prev_cost, ctx.cost)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('iterations,expected', [(3, [0.984375, -0.1875]), (4, [0.984375, 0.40625])])
def test_done_mask_and_iteration_limit(dtype, iterations, expected):
    model, data, ctx = scalar_problem([-3, -3], [1.984375, 0.8125], dtype, iterations, tolerance=0.02)
    result = linesearch(model, data, ctx)
    np.testing.assert_array_equal(result.qacc[:, 0], expected)
    for index in (0, 1):
        solo = scalar_problem([-3], [data.qacc_smooth[index, 0]], dtype, iterations, tolerance=0.02)
        np.testing.assert_array_equal(linesearch(*solo).qacc[0], result.qacc[index])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_frictionloss_grid(dtype):
    start = np.array([-3, 0, 4, 2, -2])
    smooth = np.array([0.75, 3, -2.5, 0, -4])
    model, data, ctx = scalar_problem(start, smooth, dtype, iterations=6)
    direction = np.array([1, -2, 0.5, 0, 2], dtype=dtype)
    result = linesearch(model, data, replace(ctx, search=direction[:, None]))
    grid = np.arange(-16, 16, 2**-12)
    position = start[:, None] + direction[:, None] * grid
    friction = np.where(np.abs(position) < 1, 0.5 * position**2, np.abs(position) - 0.5)
    costs = 0.5 * (position - smooth[:, None])**2 + friction
    best = grid[costs.argmin(axis=1)]
    check(result.qacc[:, 0], start + direction * best)
    check(result.cost, costs.min(axis=1), 'solver_cost')


@pytest.mark.parametrize('dtype,gap', [(np.float32, 2**-11), (np.float64, 2**-26)])
def test_frictionloss_crossing_delta(dtype, gap):
    inner, outer = 3 - gap, 3 + gap
    tail_gap = 2 * np.spacing(dtype(24))
    start = np.array([inner, outer, -inner, -outer, inner, -outer, 24], dtype=dtype)
    end = np.array([outer, inner, -outer, -inner, -outer, inner, -24 - tail_gap], dtype=dtype)
    model, data, ctx = scalar_problem(start, start, dtype)
    data = data.replace(efc_frictionloss=np.full_like(data.efc_frictionloss, 3))
    evaluate, _ = _prepare(model, data, ctx, np.zeros_like(ctx.search), (end - start)[:, None])
    outward = 6 * gap - 0.5 * gap**2
    point = evaluate(np.ones_like(start))
    expected = [outward, -outward, outward, -outward, outward, -outward, 3 * tail_gap]
    np.testing.assert_array_equal(point.cost, expected)


def test_float32_acceptance_floor():
    target = 2 + 2**-20
    result = linesearch(*scalar_problem([0], [target], np.float32, tolerance=1e-12))
    np.testing.assert_array_equal(result.qacc, [[target / 2]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('constant,weight,aref', [(0, 1, 0), (2**10, 2, 32), (2**27, 1, 16384)])
def test_equality_cost_offset(dtype, constant, weight, aref):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body><joint name="joint" type="slide"/>
        <geom size=".1" mass="1"/></body></worldbody><equality><joint joint1="joint"/>
        <joint joint1="joint"/></equality></mujoco>''')
    model = loader.put_model(mjm).cast(dtype)
    sources = testing.staged(mjm, testing.states(mjm, 1), 'mj_forward')
    data = loader.put_data(mjm, sources, model, dtype)
    zero = np.zeros_like(data.qacc_smooth)
    data = data.replace(qacc_smooth=zero, qfrc_smooth=zero, efc_D=np.array([[1, weight]], dtype=dtype),
                        efc_J=np.array([[[1], [0]]], dtype=dtype),
                        efc_aref=np.array([[1, aref]], dtype=dtype))
    ctx = init_context(model, data, zero)
    result = linesearch(model, data, replace(ctx, search=np.ones_like(zero)))
    np.testing.assert_array_equal(result.qacc, [[0.5]])
    np.testing.assert_array_equal(result.cost, [dtype(constant + 0.25)])
    np.testing.assert_array_equal(result.prev_cost, ctx.cost)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_optimal_start_zero_step(dtype):
    model, data, ctx = scalar_problem([1], [2], dtype, equality=True)
    result = linesearch(model, data, ctx)
    np.testing.assert_array_equal(result.qacc, ctx.qacc)
    np.testing.assert_array_equal(result.cost, ctx.cost)


def reference_step(mjm, source, direction):
    """Bisect the directional derivative using MuJoCo's constraint forces."""
    jar, jv, mv = np.empty(source.nefc), np.empty(source.nefc), np.empty(mjm.nv)
    mujoco.mj_mulJacVec(mjm, source, jar, source.qacc_smooth)
    jar -= source.efc_aref
    mujoco.mj_mulJacVec(mjm, source, jv, direction)
    mujoco.mj_mulM(mjm, source, mv, direction)

    def gradient(step):
        mujoco.mj_constraintUpdate(mjm, source, jar + step * jv, None)
        return step * (mv @ direction) - source.efc_force @ jv

    lo, hi = -4., 4.
    assert gradient(lo) < 0 < gradient(hi)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if gradient(mid) < 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('name,index', [('boxstack', 1), ('constraints', 0)])
def test_mujoco_step(name, index, dtype):
    mjm = testing.model(name, index)
    model = loader.put_model(mjm).cast(dtype)
    sources = testing.staged(mjm, testing.states(mjm, 3), 'mj_forward')
    data = loader.put_data(mjm, sources, model, dtype)
    direction = np.stack([source.qacc - source.qacc_smooth for source in sources])
    direction[:, ::2] *= 0.5
    expected = np.array([reference_step(mjm, source, vec) for source, vec in zip(sources, direction, strict=True)])
    ctx = init_context(model, data, data.qacc_smooth)
    result = linesearch(model, data, replace(ctx, search=direction.astype(dtype)))
    reference = np.stack([source.qacc_smooth for source in sources]) + expected[:, None] * direction
    testing.assert_fields({'qacc': result.qacc}, {'qacc': reference}, 'solve_newton@training', name, dtype)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_elliptic_linesearch_cancellation(dtype):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><option cone="elliptic"/><worldbody>
        <geom type="plane" size="1 1 1"/><body pos="0 0 .09"><freejoint/>
        <geom type="sphere" size=".1" friction="1 1 1"/></body></worldbody></mujoco>''')
    source = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, source)
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, [source], model, dtype)
    ctx = init_context(model, data, data.qacc_smooth)
    eps_perp = dtype(2**-13)
    jar = np.array([[0, 1, eps_perp]], dtype=dtype)
    tangent = np.array([[[0, 1, eps_perp, 0, 0, 0]]], dtype=dtype)
    ctx = replace(ctx, Jaref=jar, u=tangent, fri=np.ones_like(tangent), dm=np.ones_like(ctx.dm))
    jv = np.array([[0, -1, 0]], dtype=dtype)
    evaluate, _ = _prepare(model, data, ctx, np.zeros_like(ctx.search), jv)
    point = evaluate(np.ones(1, dtype=dtype))
    assert point.cost.dtype == point.deriv_0.dtype == point.deriv_1.dtype == dtype
    np.testing.assert_array_equal(evaluate(np.zeros(1, dtype=dtype)).cost, [0])
    np.testing.assert_array_equal(point.cost, [-0.5])
    np.testing.assert_array_equal(point.deriv_0, [0])
    np.testing.assert_array_equal(point.deriv_1, [dtype(1) + dtype(1e-15)])


KEY = 'solve_newton@training'


def launch(model, data, context, level='simulator', path=None, group=1):
    from neuron_sim.solver.linesearch.solver_linesearch import kernel

    wrapper = kernel.build(model, group)
    values = {key: getattr(context, key) if hasattr(context, key) else getattr(data, key) for key in wrapper.reads}
    values.update(alpha=np.zeros_like(context.cost), improvement=np.zeros_like(context.cost))
    packed = make_data_class(values)(nenv=data.nenv, dtype=data.dtype, **values)
    return run_wrapper(wrapper, packed, level, path)


def check_updates(metrics, mjm, source, model, data, ctx, actual, index):
    layout = layout_constraint.make_constraint_layout(model)
    destinations = layout_constraint._destinations(mjm, source, model, layout)
    rows = np.flatnonzero(destinations >= 0)
    slots = destinations[rows]
    np.testing.assert_array_equal(np.sort(slots), np.flatnonzero(data.efc_active[index]))
    inactive = ~data.efc_active[index]
    np.testing.assert_array_equal(actual.Jaref[index, inactive], ctx.Jaref[index, inactive])
    return metrics.check_line_update(mjm, source, ctx.qacc[index], ctx.search[index], actual.alpha[index],
                                     qacc=actual.qacc[index], Ma=actual.Ma[index], Ma0=ctx.Ma[index], rows=rows,
                                     Jaref=actual.Jaref[index, slots], Jaref0=ctx.Jaref[index, slots], level='kernel')


def check_official(metrics, mjm, sources, model, data, ctx, actual, level, name):
    tolerances = metrics.Tolerances.load()
    errors = {}
    for index, source in enumerate(sources):
        step = metrics.check_line_search(mjm, source, ctx.qacc[index], ctx.search[index], actual.alpha[index],
                                         actual.improvement[index], KEY, tolerances,
                                         'kernel' if level == 'compiled' else 'float32', model=name)
        if not np.any(ctx.search[index]):
            np.testing.assert_array_equal([actual.alpha[index], actual.improvement[index]], [0., 0.])
        results = step + check_updates(metrics, mjm, source, model, data, ctx, actual, index)
        assert all(item.ok for item in results), [item.line() for item in results]
        for item in results:
            errors[item.field] = max(errors.get(item.field, 0.), item.err)


@pytest.mark.simulator
def test_flat_line_with_slope():
    model, data, ctx = scalar_problem([0], [1], np.float32, iterations=1, equality=True)
    data = data.replace(M=np.zeros_like(data.M), efc_D=np.zeros_like(data.efc_D))
    actual = launch(model, data, ctx)
    np.testing.assert_array_equal(actual.alpha, [np.float32(1e15)])
    np.testing.assert_array_equal(actual.improvement, actual.alpha)
    np.testing.assert_array_equal(actual.qacc[:, 0], actual.alpha)
    np.testing.assert_array_equal(actual.Jaref[:, 0], actual.alpha)
    np.testing.assert_array_equal(actual.Ma, ctx.Ma)


@pytest.mark.simulator
@pytest.mark.parametrize('direction', [1e-9, 1., 0.])
def test_curvature(direction):
    actual = launch(*curvature_problem(direction))
    optimum = 1. if direction else 4.
    for key in ('qacc', 'Jaref', 'Ma'):
        np.testing.assert_array_equal(getattr(actual, key), [[optimum]])
    np.testing.assert_array_equal(actual.alpha, [np.float32(-3/direction) if direction else 0.])
    testing.assert_fields({'solver_cost': actual.improvement}, {'solver_cost': [9. if direction else 0.]},
                          KEY, dtype=np.float32)


@pytest.mark.simulator
@pytest.mark.parametrize('count,iterations', [(7, 1), (129, 4), (1, 50)])
def test_friction_batch(count, iterations):
    smooth = np.resize([1.984375, 0.8125], count)
    actual = launch(*scalar_problem([-3.]*count, smooth, np.float32, iterations, tolerance=.02), group=(count+127)//128)
    expected = smooth + 1 if iterations == 1 else np.resize([0.984375, 0.40625], count)
    for field in (actual.qacc, actual.Ma, actual.Jaref):
        np.testing.assert_array_equal(field[:, 0], expected)


@pytest.mark.simulator
def test_large_offset():
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><option ls_iterations="4"/><worldbody><body>
        <joint name="j" type="slide"/><geom size=".1" mass="1"/></body></worldbody>
        <equality><joint joint1="j"/><joint joint1="j"/></equality></mujoco>''')
    model = loader.put_model(mjm).cast(np.float32)
    sources = testing.staged(mjm, testing.states(mjm, 1), 'mj_forward')
    data = loader.put_data(mjm, sources, model, np.float32)
    zero = np.zeros_like(data.qacc)
    data = data.replace(qacc_smooth=zero, qfrc_smooth=zero, efc_J=np.array([[[1], [0]]], np.float32),
                        efc_D=np.ones_like(data.efc_D), efc_aref=np.array([[1, 16384]], np.float32))
    ctx = replace(init_context(model, data, zero), search=np.ones_like(zero))
    assert ctx.cost.item() == 2**27
    actual = launch(model, data, ctx)
    np.testing.assert_array_equal(actual.alpha, [0.5])
    np.testing.assert_array_equal(actual.improvement, [0.25])
    np.testing.assert_array_equal(actual.qacc, [[0.5]])
    np.testing.assert_array_equal(actual.Ma, [[0.5]])
    np.testing.assert_array_equal(actual.Jaref, [[-0.5, -16384.]])


@pytest.mark.parametrize('level', [pytest.param('simulator', marks=pytest.mark.simulator),
                                   pytest.param('compiled', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('name', ['quadratic_frictionloss', 'quadruped'])
def test_official_step(name, level, tmp_path, monkeypatch):
    from tests.support.mujoco_reference import metrics

    mjm = testing.model(name)
    mjm.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
    mjm.opt.tolerance, mjm.opt.iterations, mjm.opt.ls_iterations = 0, 8, 4
    mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ISLAND
    sources = testing.staged(mjm, testing.states(mjm, 7), 'mj_forward')
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.put_data(mjm, sources, model, np.float32)
    ctx = replace(init_context(model, data, data.qacc_smooth), search=data.qacc - data.qacc_smooth)
    actual = launch(model, data, ctx, level, tmp_path)
    check_official(metrics, mjm, sources, model, data, ctx, actual, level, name)


@pytest.mark.simulator
def test_capacity():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.linesearch.solver_linesearch import kernel

    model = loader.put_model(testing.model('quadruped'))
    assert kernel.build(model, 4).sbuf_peak == 4 * kernel.build(model).sbuf_peak <= _conv.CAPACITY
    with pytest.raises(_conv.CapacityError, match='nv=.*nefc_max=.*G=128:'):
        kernel.build(model, 128)


@pytest.mark.parametrize('level', [pytest.param('simulator', marks=pytest.mark.simulator),
                                   pytest.param('compiled', marks=pytest.mark.compiled)])
def test_elliptic(level, tmp_path, monkeypatch):
    from tests.support.mujoco_reference import metrics

    mjm = mujoco.MjModel.from_xml_string('''<mujoco><option cone="elliptic" ls_iterations="4"/><worldbody>
        <geom type="plane" size="1 1 1"/><body pos="0 0 .09"><freejoint/>
        <geom type="sphere" size=".1" mass="1"/></body></worldbody></mujoco>''')
    model = loader.put_model(mjm).cast(np.float32)
    sources = testing.staged(mjm, testing.states(mjm, 7), 'mj_forward')
    data = loader.put_data(mjm, sources, model, np.float32)
    direction = data.qacc - data.qacc_smooth
    ctx = replace(init_context(model, data, data.qacc_smooth), search=direction)
    normal = ctx.u[..., 0]
    length = np.linalg.norm(ctx.u[..., 1:], axis=-1)
    assert ((normal < ctx.fri[..., 0]*length) & (ctx.fri[..., 0]*normal + length > 0)).any()
    actual = launch(model, data, ctx, level, tmp_path)
    assert np.count_nonzero(actual.alpha) > 0
    check_official(metrics, mjm, sources, model, data, ctx, actual, level, None)


@pytest.mark.simulator
def test_kernel_sqrt_keeps_infinity():
    """An overflowed squared norm stays inf in the kernel square root, as in np.sqrt, instead of inf * 0 = NaN."""
    import nki

    from neuron_sim.solver.linesearch.solver_linesearch import kernel as line
    from tests.primitives.test_prim_recip import check_values, program

    def root(cx, source):
        arena = line._Arena(cx)
        result = line._Tile(arena, source).sqrt()
        arena.trim(0, keep=(result,))
        return result.tile

    values = np.array([4., 2.25, 1e-30, 1e30, np.finfo('f').max, np.inf, np.nan, 0.], 'f')
    data = np.ascontiguousarray(np.broadcast_to(values, (128, 1, 1, len(values))))
    kernel, _ = program(root, data.shape)
    got = nki.simulate(kernel)(data)
    got = got[0] if isinstance(got, tuple) else got
    check_values(got, np.sqrt(data))
