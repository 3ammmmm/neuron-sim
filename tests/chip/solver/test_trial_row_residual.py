"""Replay a resident J·search → trial residual, without accepting a step.

Compare prescribed primal trials before and after translating the search origin.
"""

from dataclasses import dataclass, replace
from functools import cache
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.solver.cg.solve_cg import reference as solve_cg
from neuron_sim.solver.linesearch.search_row_slope import search_row_slope
from neuron_sim.solver.linesearch.trial_row_residual.reference import trial_row_residual
from neuron_sim.solver.linesearch.solver_linesearch import reference as numpy_ref
from neuron_sim.solver.core.solver_common.reference import init_context, update_constraint
from tests.support.chip_probe import Probe as DeviceProbe
from tests.primitives.test_jacobian_products_replay import freeze
from tests.solver.cg.test_cg_round_handoff_behaviour_2 import build_batch, metrics
from tests.constraint.core.test_efc_jac import compile_program
from tests.solver.linesearch.test_linesearch_distinct_breakpoints import problem

pytestmark = pytest.mark.chip


@dataclass(frozen=True)
class Probe:
    efc_J: np.ndarray
    efc_active: np.ndarray
    search: np.ndarray
    Jaref: np.ndarray
    alpha: np.ndarray

    @property
    def nenv(self):
        return len(self.alpha)


def _build(rows, dofs):
    import nki
    import nki.isa as nisa
    import nki.language as nl
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.linesearch import linesearch_row_rate as _linesearch_row_rate
    from neuron_sim.primitives import matvec as _matvec
    from neuron_sim.solver.linesearch.trial_row_residual import kernel as _trial_row_residual

    cx = _conv.Context(1)
    jac = cx.temp(rows, dofs)
    active = cx.temp(rows, 1, nl.int32)
    direction, start, step = cx.temp(dofs, 1), cx.temp(rows, 1), cx.temp(1, 1)
    rate = _linesearch_row_rate.emit(cx, jac, active, direction)
    trial = _trial_row_residual.emit(cx, start, rate, step, active)
    outputs = rate.slot, trial.slot
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def replay(efc_J, efc_active, search, Jaref, alpha):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((efc_J, efc_active, search, Jaref, alpha)):
            nisa.dma_copy(dst=slots[index], src=source)
        _matvec.execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm) for index in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        return result[0], result[1]

    reads = ('efc_J', 'efc_active', 'search', 'Jaref', 'alpha')
    cx.instructions['DMA'] += len(reads) + len(outputs)
    return _conv.Kernel('trial_residual', reads, ('Jv', 'trial_Jaref'), 1, cx.instructions, cx.peak, replay,
                        shapes[:len(reads)], (np.float32, np.int32, np.float32, np.float32, np.float32))


@pytest.fixture(scope='module')
def executable():
    @cache
    def compile_shape(rows, dofs):
        device = DeviceProbe(_build(rows, dofs))
        return device

    return compile_shape


def _chip(device, probe):
    from neuron_sim.runtime import device as _device

    kernel = device.kernel
    state = _device.DeviceData(probe.nenv, np.float32, {}, {}, {})
    batches = list(kernel.batches(probe))
    for index, name in enumerate(kernel.reads):
        state.tensors[name] = [_device._upload_batch(args[index], name, None) for args in batches]
    for name, shape in zip(kernel.writes, device.shapes, strict=True):
        assert shape == kernel.shapes[1]
        state.fields[name] = (shape[1:], np.dtype(np.float32))
        state.tensors[name] = [None] * len(batches)
    launches = []
    _device._launch(device, state, kernel, launches)
    assert state.written == set(kernel.writes)
    assert [item['nenv'] for item in launches] == [min(128, probe.nenv - pos) for pos in range(0, probe.nenv, 128)]
    assert all(item['executed'] == 'chip' for item in launches)
    return tuple(_device.read_field(state, name)[:, 0, :, 0] for name in kernel.writes), launches


def _check(probe, outputs, bounds=None):
    active = probe.efc_active
    rate = search_row_slope(probe.efc_J, active, probe.search)
    trial = trial_row_residual(probe.Jaref, rate, probe.alpha, active)
    scale = np.einsum('erv,ev->er', abs(probe.efc_J.astype(np.float64)), abs(probe.search))
    local = trial_row_residual(probe.Jaref, outputs[0], probe.alpha, active)
    step = abs(probe.alpha[:, None].astype(np.float64))
    start = abs(probe.Jaref.astype(np.float64))
    stats = {}
    fields = [('Jv', outputs[0], rate, scale), ('trial_Jaref', outputs[1], trial, start + step * scale),
              ('local_trial_Jaref', outputs[1], local, start + step * abs(outputs[0]))]
    for name, actual, expected, size in fields:
        assert actual.shape == active.shape and actual.dtype == np.float32 and np.isfinite(actual).all()
        np.testing.assert_array_equal(actual[~active].view(np.uint32), 0)
        error = abs(actual.astype(np.float64) - expected)
        ratio = float((error / (16 * np.finfo(np.float32).eps * (size + 1))).max())
        assert ratio <= 1, (name, ratio)
        stats[name] = dict(max_abs=float(error.max()), max_ratio=ratio)
        if bounds is not None:
            check = metrics.check_array(name, actual[active], expected[active], *bounds, np.float32)
            assert check.ok, check.line()
            stats[name]['chip_ratio'] = float(check.err / check.tol)
    zero = active & (probe.alpha[:, None] == 0)
    np.testing.assert_array_equal(outputs[1][zero], probe.Jaref[zero])
    return stats


def _rectangular(tmp_path, count, rows, dofs):
    path = tmp_path / 'products.npz'
    freeze(path, count, rows, dofs, 72 + count)
    with np.load(path) as packet:
        jac, search, start = packet['efc_J'], packet['p'][..., 0], packet['f'][..., 0]
    lanes = np.arange(count)
    active = np.arange(rows) < (rows - lanes[:, None] % (rows + 1))
    active[-1] = True
    jac[0, 0] = 0
    alpha = np.array([.75, -.5, 0], np.float32)[lanes % 3]
    return Probe(jac, active, search, start, alpha)


@pytest.mark.parametrize('count,rows,dofs', [(1, 3, 5), (7, 7, 4), (129, 5, 9), (257, 7, 4)])
def test_rectangular(tmp_path, executable, count, rows, dofs):
    probe = _rectangular(tmp_path, count, rows, dofs)
    actual, launches = _chip(executable(rows, dofs), probe)
    _check(probe, actual)


@pytest.mark.parametrize('name', ['boxstack', 'humanoid'])
@pytest.mark.parametrize('steps', [(.75, -.5), (0., .25)])
def test_cg_prefix(executable, name, steps):
    batch = build_batch(name)
    ctx = solve_cg.init(batch.model, batch.data)
    probe = Probe(batch.data.efc_J, batch.data.efc_active.astype(bool), ctx.search, ctx.Jaref,
                  np.array(steps, np.float32))
    actual, launches = _chip(executable(*probe.efc_J.shape[1:]), probe)
    table = metrics.Tolerances.load()
    stats = _check(probe, actual, table.for_model(name).lookup(batch.key, 'Jaref', 'chip'))
    for env, source in enumerate(batch.sources):
        checks = metrics.check_cg_direction(batch.mjm, source, ctx.qacc[env], None, None, None, 0., batch.key,
                                            table, 'kernel', name, search=ctx.search[env],
                                            Jv=actual[0][env, batch.slots])
        checks += metrics.check_line_update(batch.mjm, source, ctx.qacc[env], ctx.search[env], probe.alpha[env],
                                            Jaref=actual[1][env, batch.slots], Jaref0=ctx.Jaref[env, batch.slots])
        for check in checks:
            assert check.ok, check.line()
            stats[check.field] = max(stats.get(check.field, 0.), float(check.err / check.tol))


@pytest.mark.parametrize('fault', ['transpose', 'stale'])
def test_reject_wrong_product(tmp_path, executable, fault):
    probe = _rectangular(tmp_path, 7, 7, 4)
    device = executable(7, 4)
    if fault == 'transpose':
        wrong = replace(probe, efc_J=probe.efc_J.transpose(0, 2, 1).reshape(probe.efc_J.shape))
        bad, _ = _chip(device, wrong)
    else:
        previous, _ = _chip(device, replace(probe, search=-probe.search))
        current, _ = _chip(device, probe)
        _check(probe, current)
        bad = current[0], previous[1]
    field = 'Jv' if fault == 'transpose' else 'trial_Jaref'
    with pytest.raises(AssertionError, match=field):
        _check(probe, bad)


@pytest.mark.simulator
@pytest.mark.compiled
def test_simulation_levels(tmp_path):
    from tests.support import kernel_contract_checks as _testing

    probe = _rectangular(tmp_path, 7, 7, 4)
    kernel = _build(7, 4)
    args, = kernel.batches(probe)
    with _testing.simulator_only():
        simulated = kernel.simulate_batch(*args)
    folder = tmp_path / 'compiled'
    folder.mkdir()
    compiled, _, counts = compile_program(kernel, args, folder)
    for _level, outputs in [('nki', simulated), ('compiled', compiled)]:
        _check(probe, tuple(value[:probe.nenv, 0, :, 0] for value in outputs))


CASES = {
    'original': (1, 2, 0), 'translated': (1, 2, 2), 'exit_limit': (7, 2, .5),
    'negative_knee': (7, 2, 1), 'inside': (7, -1, 2.25), 'positive_knee': (7, 2, 3),
    'enter_limit': (7, 2, 3.5), 'beyond': (129, 1.5, 4), 'backward': (129, -.75, -1),
}


def emit_trial(cx, model, inputs, *, diagnostics):
    from neuron_sim.primitives import matvec as _matvec
    from neuron_sim.solver.core.solver_common import kernel as _solver
    from neuron_sim.solver.linesearch.trial_row_residual import kernel as _trial_row_residual
    from neuron_sim.solver.linesearch.solver_linesearch import kernel as line

    arena = line._Arena(cx)
    fields = {name: line._Tile(arena, tile) for name, tile in inputs.items()}
    direction = inputs['search']
    rate = arena.own(_matvec.emit_jv(cx, inputs['efc_J'], direction))
    momentum = arena.own(_matvec.emit_mp(cx, model, inputs['M'], direction))
    alpha = fields['gauss']
    evaluate = line._prepare(arena, model, fields, rate, momentum)
    _, delta, slope, curve = evaluate(alpha)
    residual = _trial_row_residual.emit(cx, inputs['Jaref'], rate.tile, alpha.tile, inputs['efc_active'])
    qacc = fields['qacc'] + alpha * fields['search']
    inertia = fields['Ma'] + alpha * momentum
    smooth = fields['qacc'].op('fill', 0.)
    trial = _solver.emit_update_constraint(cx, model, dict(inputs, qacc=qacc.tile, qacc_smooth=smooth.tile),
                                           residual, inertia.tile, inputs['fri'])
    return dict(trial_qacc=qacc.tile, trial_Ma=inertia.tile, trial_Jaref=residual, efc_force=trial['efc_force'],
                active=trial['active'], qfrc_constraint=trial['qfrc_constraint'], mass_cost=trial['gauss'],
                absolute=trial['cost'], slope=slope.tile, curve=curve.tile, delta=delta.tile)


@pytest.fixture(scope='module')
def setup():
    from neuron_sim.solver.linesearch.solver_linesearch import kernel as line

    mjm, source, model, _, slots = problem(1, 2, 1)
    np.testing.assert_array_equal(slots, [0, 1, 2, 5])
    with patch.object(line, 'emit_linesearch', emit_trial):
        kernel = line._build(model, 1)
    names = tuple('alpha' if name == 'gauss' else name for name in kernel.input_names)
    kernel = replace(kernel, segment='search_origin_trial', input_names=names)
    return SimpleNamespace(mjm=mjm, source=source, model=model, kernel=kernel)


@pytest.fixture(scope='module')
def device(setup):
    probe = DeviceProbe(setup.kernel)
    return probe


def launch(device, entry):
    from neuron_sim.runtime import device as _device

    kernel = device.kernel
    state = _device.DeviceData(entry.nenv, np.float32, {}, {}, {})
    batches = list(kernel.batches(entry))
    for index, name in enumerate(kernel.input_names):
        state.tensors[name] = [_device._upload_batch(batch[index], name, None) for batch in batches]
    for name, shape in zip(kernel.output_names, device.shapes, strict=True):
        dtype = np.int32 if name == 'active' else np.float32
        state.fields[name] = (shape[1:], np.dtype(dtype))
        state.tensors[name] = [None] * len(batches)
    events = []
    _device._launch(device, state, kernel, events)
    assert state.written == set(kernel.output_names)
    assert [event['nenv'] for event in events] == [min(128, entry.nenv-pos) for pos in range(0, entry.nenv, 128)]
    assert all(event['executed'] == 'chip' and event['seconds'] > 0 for event in events)
    return {name: _device.read_field(state, name) for name in kernel.output_names}, events


def pair(setup, case):
    count, shift, target = CASES[case]
    data = loader.put_data(setup.mjm, [setup.source] * count, setup.model, np.float32)
    data.M[:] = [2, 4]
    data.qacc_smooth.fill(0)
    data.qfrc_smooth.fill(0)
    index = np.arange(count)
    search = np.ones_like(data.qacc)
    search[:, 1] = np.resize([1, -.5, 2], count)
    start = np.full_like(search, -2)
    start[:, 1] += (index % 7) / 8
    alpha = np.full(count, target, np.float32)
    alpha[1:] += (index[1:] % 5 - 2) / 8
    offset = np.full(count, shift, np.float32)
    rate = data.efc_J @ search[..., None]
    first = replace(init_context(setup.model, data, start), search=search)
    second = replace(first, qacc=start + offset[:, None] * search,
                     Ma=first.Ma + offset[:, None] * data.M * search,
                     Jaref=first.Jaref + offset[:, None] * rate[..., 0])
    second = update_constraint(setup.model, data, second)
    assert first.cost[0] != second.cost[0]
    translated = alpha - offset
    translated[1::3] = alpha[1::3]
    return data, ((first, alpha), (second, translated))


def inputs(data, ctx, alpha):
    return SimpleNamespace(**(vars(data) | vars(ctx) | dict(alpha=alpha)))


def physical(data, qacc, search):
    """Independent piecewise objective for the two slides, including the exact knee convention."""
    residual = (data.efc_J @ qacc[..., None])[..., 0] - data.efc_aref
    rate = (data.efc_J @ search[..., None])[..., 0]
    active = (residual < 0) & data.efc_active
    active[:, 0] = True
    active[:, 1] = abs(residual[:, 1]) < 1
    clipped = np.where(active, residual, 0)
    clipped[:, 1] = np.clip(residual[:, 1], -1, 1)
    force = -data.efc_D * clipped
    mass = .5 * (data.M * qacc**2).sum(axis=1)
    absolute = mass + .5 * (data.efc_D * clipped**2).sum(axis=1) + 2 * np.maximum(abs(residual[:, 1]) - 1, 0)
    slope = (data.M * qacc * search).sum(axis=1) - (force * rate).sum(axis=1)
    curve = (data.M * search**2).sum(axis=1) + (active * data.efc_D * rate**2).sum(axis=1)
    return dict(trial_qacc=qacc, trial_Ma=data.M * qacc, trial_Jaref=residual, efc_force=force, active=active,
                qfrc_constraint=(force[..., None] * data.efc_J).sum(axis=1), mass_cost=mass, absolute=absolute,
                slope=slope, curve=curve)


def check(setup, data, ctx, alpha, raw):
    want = physical(data, ctx.qacc + alpha[:, None] * ctx.search, ctx.search)
    origin = physical(data, ctx.qacc, ctx.search)['absolute']
    want['delta'] = want['absolute'] - origin
    candidate = init_context(setup.model, data, want['trial_qacc'])
    rate = np.einsum('erv,ev->er', data.efc_J, ctx.search)
    evaluate, _ = numpy_ref._prepare(setup.model, data, ctx, data.M * ctx.search, rate)
    point = evaluate(alpha)
    reference = dict(trial_qacc=candidate.qacc, trial_Ma=candidate.Ma, trial_Jaref=candidate.Jaref,
                     active=candidate.active, efc_force=candidate.efc_force, qfrc_constraint=candidate.qfrc_constraint,
                     mass_cost=candidate.gauss, absolute=candidate.cost, slope=point.deriv_0, curve=point.deriv_1,
                     delta=point.cost)
    got = {}
    for name, expected in want.items():
        np.testing.assert_array_equal(reference[name], expected, err_msg=name)
        assert raw[name].dtype == (np.int32 if name == 'active' else np.float32)
        got[name] = raw[name][:data.nenv].reshape(expected.shape)
        assert np.isfinite(got[name]).all()
        np.testing.assert_array_equal(got[name], expected, err_msg=name)
    np.testing.assert_array_equal(got['delta'] + origin, got['absolute'])
    return got


@pytest.mark.parametrize('case', CASES)
def test_translated_trial(setup, device, case):
    data, entries = pair(setup, case)
    results, samples = [], []
    for ctx, alpha in entries:
        raw, events = launch(device, inputs(data, ctx, alpha))
        got = check(setup, data, ctx, alpha, raw)
        results.append(got)
        samples.append(dict(alpha=alpha[0].item(), start=ctx.qacc[0].tolist(), origin_cost=ctx.cost[0].item(),
                            batches=[event['nenv'] for event in events], seconds=sum(e['seconds'] for e in events),
                            **{name: values[0].tolist() for name, values in got.items()}))
    first, second = results
    shared = np.arange(data.nenv) % 3 != 1
    assert np.all(first['trial_qacc'][~shared, 0] != second['trial_qacc'][~shared, 0])
    for name in first.keys() - {'delta'}:
        np.testing.assert_array_equal(first[name][shared], second[name][shared], err_msg=name)
    change = entries[1][0].cost - entries[0][0].cost
    np.testing.assert_array_equal((first['delta'] - second['delta'])[shared], change[shared])


@pytest.mark.parametrize('stale,field', [('Ma', 'trial_Ma'), ('Jaref', 'trial_Jaref')])
def test_reject_stale_origin(setup, device, stale, field):
    data, ((first, _), (second, alpha)) = pair(setup, 'beyond')
    broken = replace(second, **{stale: getattr(first, stale)})
    raw, _ = launch(device, inputs(data, broken, alpha))
    with pytest.raises(AssertionError, match=field):
        check(setup, data, second, alpha, raw)
    expected = physical(data, second.qacc + alpha[:, None] * second.search, second.search)
    assert raw['slope'].flat[0] != expected['slope'][0]
    assert raw['delta'].flat[0] != expected['absolute'][0] - second.cost[0]


@pytest.mark.simulator
@pytest.mark.compiled
def test_simulation_levels_search_origin(setup, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    data, entries = pair(setup, 'inside')
    ctx, alpha = entries[1]
    kernel = setup.kernel
    args, = kernel.batches(inputs(data, ctx, alpha))
    with _testing.simulator_only():
        simulated = kernel.simulate_batch(*args)
    compiled, _, _ = compile_program(kernel, args, tmp_path)
    for outputs in (simulated, compiled):
        check(setup, data, ctx, alpha, dict(zip(kernel.output_names, outputs, strict=True)))
