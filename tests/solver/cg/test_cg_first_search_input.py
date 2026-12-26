"""Observe the first real CG search, starting with unselected solver inputs.

Replay the ten pre-selection ports of the first CG search input.
"""

import subprocess
import sys
from pathlib import Path
from typing import NamedTuple
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from tests.support import fixtures as testing
from neuron_sim.solver.linesearch.solver_linesearch import reference as _solver_linesearch
from neuron_sim.solver.cg.solve_cg import reference as solve_cg
from neuron_sim.solver.cg.cg_first_search_input.reference import cg_first_search_input
from tests.runtime.test_launcher_behaviour import CG, _before_constraint, mjref
from tests.solver.core.test_cg_initial_direction import _starts, initial_direction_case
from tests.solver.core.test_cg_warmstart_inputs import cg_warmstart_inputs
from neuron_sim.runtime import layout
from neuron_sim.solver.core.solver_common.reference import init_context
from neuron_sim.primitives.support.reference import full_m
from tests.constraint.core.test_efc_jac import compile_program
from tests.solver.linesearch.test_search_row_slope import jac_vec
from tests.support.fixtures import assert_fields

XML = '''<mujoco><option solver="CG"/><worldbody><body>
  <joint name="outer" type="slide" axis="1 0 0"/><geom size=".1" mass="2"/>
  <body pos="0 0 1"><joint name="inner" type="slide" axis="1 0 0"/><geom size=".1" mass="2"/></body>
  </body></worldbody><equality><joint joint1="outer" solimp=".5 .5 .01"/>
  <joint joint1="inner" solimp=".5 .5 .01"/></equality></mujoco>'''
MODULE = 'tests.solver.cg.test_cg_first_search_input'


class SearchInput(NamedTuple):
    Jaref: np.ndarray
    search: np.ndarray
    Jv: np.ndarray


def _observe(model, data):
    result = []
    prepare = _solver_linesearch._prepare
    linesearch = solve_cg.linesearch_result

    def record_prepare(model, data, ctx, mv, jv):
        result.append(SearchInput(ctx.Jaref.copy(), ctx.search.copy(), jv.copy()))
        return prepare(model, data, ctx, mv, jv)

    def first_call(model, data, ctx):
        if result:
            return linesearch(model, data, ctx)
        with patch.object(_solver_linesearch, '_prepare', record_prepare):
            endpoint = linesearch(model, data, ctx)
        assert len(result) == 1, 'expected one preparation in the first CG search'
        return endpoint

    with patch.object(solve_cg, 'linesearch_result', first_call):
        launcher.run_segment(model, data, 'solve_cg', device='reference')
    first, = result
    return first


def _residual(data, qacc):
    return (data.efc_J.astype(np.float64) @ qacc[..., None])[..., 0] - data.efc_aref


def _reference(model, data, selected):
    ctx, slopes = cg_first_search_input(model, data, selected)
    return SearchInput(_residual(data, selected), ctx.search, slopes)


def _check(actual, expected, data):
    def check(field, got, want):
        testing.assert_fields({field: got}, {field: want}, 'solve_cg@training', 'boxstack', data.dtype)

    check('qacc', actual.search, expected.search)
    check('Jaref', actual.Jv[data.efc_active], expected.Jv[data.efc_active])
    check('Jaref', actual.Jaref[data.efc_active], expected.Jaref[data.efc_active])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_mixed_starts_and_singletons(dtype):
    model, data, selected = cg_warmstart_inputs(dtype)
    expected = _reference(model, data, selected)
    batch = _observe(model, data)
    _check(batch, expected, data)
    for env in range(data.nenv):
        row = slice(env, env + 1)
        single = data.replace(nenv=1, **{name: value[row].copy() for name, value in vars(data).items()
                                        if isinstance(value, np.ndarray)})
        _check(_observe(model, single), SearchInput(*(value[row] for value in batch)), single)

    np.testing.assert_array_equal(selected[0], data.qacc_warmstart[0])
    np.testing.assert_array_equal(selected[1], data.qacc_smooth[1])
    wrong = batch.Jaref.copy()
    wrong[0] = _residual(data, data.qacc_smooth)[0]
    with pytest.raises(AssertionError, match='Jaref:'):
        _check(batch._replace(Jaref=wrong), expected, data)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_boxstack_first_search(dtype):
    mjm, source = _before_constraint('training', 0.)
    mjref.scrub(source, CG.scrub)
    source.solver_niter[:] = 0
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, [source], model, dtype=dtype)
    selected, _ = _starts(model, data)
    _check(_observe(model, data), _reference(model, data, selected), data)


def case(nenv, changed):
    model, pair, _ = initial_direction_case(np.float32)
    lanes = np.arange(nenv)
    data = layout._select(pair, lanes % 2, nenv)
    data.qacc_warmstart[lanes % 5 == 2] = 0
    data.efc_active[lanes % 5 == 3] = False
    if changed:
        last_active = np.flatnonzero(data.efc_active[:, 0])[-1]
        data.efc_J[last_active, 0] = [1, -.5]
    warm, smooth = (init_context(model, data, column) for column in (data.qacc_warmstart, data.qacc_smooth))
    use_warm = warm.cost <= smooth.cost
    if nenv > 1:
        assert use_warm[0] and not use_warm[1] and warm.cost[2] == smooth.cost[2]
    selected = np.where(use_warm[:, None], data.qacc_warmstart, data.qacc_smooth)
    ctx, rate = cg_first_search_input(model, data, selected)
    gradients = [start.Ma - data.qfrc_smooth - start.qfrc_constraint for start in (warm, smooth)]
    fields = (data.qacc_warmstart, data.qacc_smooth, warm.cost, smooth.cost, *gradients, data.qLD,
              data.qLDiagInv, data.efc_J, data.efc_active.astype(np.int32))
    return model, data, fields, ctx, rate


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv,changed', [(1, False), (7, False), (7, True), (129, True)])
def test_kernel_first_search_input(nenv, changed, compiled, tmp_path, monkeypatch):
    import nki

    from neuron_sim.solver.cg.cg_first_search_input import kernel as _cg_first_search_input
    from tests.support import kernel_contract_checks as _testing
    from tests.support.mujoco_reference import metrics

    model, data, fields, ctx, rate = case(nenv, changed)
    group = (nenv + 127) // 128
    kernel = _cg_first_search_input.build(model, group)
    args = [np.pad(field.reshape(nenv, -1), ((0, 128 * group - nenv), (0, 0))).reshape(shape)
            for field, shape in zip(fields, kernel.shapes, strict=True)]
    if compiled:
        outputs, _, _ = compile_program(kernel, args, tmp_path)
    else:
        with _testing.simulator_only():
            outputs = nki.simulate(kernel.function)(*args)
    actual = []
    for output, reference in zip(outputs, (ctx.qacc, ctx.grad, ctx.search, rate), strict=True):
        assert output.shape == (128, group, reference.shape[1], 1)
        actual.append(output.reshape(-1, reference.shape[1])[:nenv])
        np.testing.assert_array_equal(actual[-1], reference, strict=True)
    qacc, _, search, slope = actual
    _testing.assert_kernel_fields('solve_m', '*', {'qacc_smooth': -search}, {'qacc_smooth': -ctx.search})
    residual = metrics.backward_error(full_m(model, data), search, -ctx.grad)
    floor, tol = metrics.Tolerances.load().lookup('solve_m', 'solve_m_residual', 'kernel')
    result = metrics.check_array('solve_m_residual', residual, np.zeros_like(residual), floor,
                                 max(tol, 4 * model.nv * metrics.EPS32), np.float64)
    assert result.ok, result.line()
    bounds = metrics.Tolerances.load(metrics.assets_dir() / 'tolerances_extra.json').lookup(
        'solve_cg@training', 'Jaref', 'float32')
    initial = np.where(data.efc_active, ctx.Jaref, 0)
    for step in (0, 1):
        trial = (qacc.astype(np.float64) + step * ctx.search)[..., None]
        reference = np.where(data.efc_active, (data.efc_J @ trial)[..., 0] - data.efc_aref, 0)
        result = metrics.check_array('Jaref', initial + step * slope, reference, *bounds, np.float32)
        assert result.ok, result.line()


@pytest.mark.simulator
@pytest.mark.compiled
def test_compile_and_capacity():
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_compiles('_cg_first_search_input', 'pendula') > 0
    for group in (1, 2, 4):
        assert _testing.check_capacity('_cg_first_search_input', 'pendula', group) > 0


def freeze(path, count, swap):
    from neuron_sim.solver.cg.cg_first_search_input.reference import cg_first_search_input
    from neuron_sim.solver.core.solver_common.reference import init_context

    mjm = mujoco.MjModel.from_xml_string(XML)
    model = loader.put_model(mjm).cast(np.float32)
    pair = []
    for index in (0, 1):
        state = mujoco.MjData(mjm)
        state.eq_active[:] = False
        state.eq_active[index] = True
        state.qfrc_applied[0] = 4
        mujoco.mj_forward(mjm, state)
        state.qacc_warmstart[:] = np.array([1, -1]) * (0.5 if index == 0 else 8)
        pair.append(state)
    order = (np.arange(count) + int(swap)) % 2
    states = [pair[index] for index in order]
    data = loader.put_data(mjm, states, model, np.float32)
    data.efc_J[~data.efc_active] = 7
    fields = {name: getattr(data, name) for name in ('qacc_warmstart', 'qacc_smooth', 'qLD', 'qLDiagInv', 'efc_J')}
    fields['efc_active'] = data.efc_active.astype(np.int32)
    for start, suffix in [('warmstart', 'warm'), ('smooth', 'smooth')]:
        ctx = init_context(model, data, fields[f'qacc_{start}'])
        fields[f'cost_{start}'] = ctx.cost
        fields[f'grad_{suffix}'] = ctx.Ma - data.qfrc_smooth - ctx.qfrc_constraint
    assert np.all(fields['cost_warmstart'] != fields['cost_smooth'])
    np.testing.assert_array_equal(fields['cost_warmstart'] < fields['cost_smooth'], order == 0)
    np.savez(path, **fields)

    selected = np.where(order[:, None] == 0, data.qacc_warmstart, data.qacc_smooth)
    reference, rates = cg_first_search_input(model, data, selected)
    active = data.efc_active
    endpoints = np.zeros_like(rates, dtype=np.float64)
    for lane, state in enumerate(states):
        endpoints[lane, active[lane]] = (jac_vec(mjm, state, selected[lane] + reference.search[lane])
                                         - jac_vec(mjm, state, selected[lane]))
    return reference, rates, active, endpoints[active]


def replay(packet, backend, dest):
    import nki

    from neuron_sim.solver.cg.cg_first_search_input import kernel as _cg_first_search_input
    from tests.support import kernel_contract_checks as _testing

    model = loader.put_model(mujoco.MjModel.from_xml_string(XML)).cast(np.float32)
    with np.load(packet, allow_pickle=False) as fields:
        count = len(fields['qacc_warmstart'])
        group = (count + 127) // 128
        kernel = _cg_first_search_input.build(model, group)
        assert set(fields.files) == set(kernel.reads)
        tiles = []
        for name, shape, dtype in zip(kernel.reads, kernel.shapes, kernel.dtypes, strict=True):
            value = fields[name]
            assert value.dtype == dtype and len(value) == count
            tile = np.zeros(shape, dtype)
            tile.reshape(128 * group, -1)[:count] = value.reshape(count, -1)
            tiles.append(tile)
    if backend == 'nki':
        with _testing.simulator_only():
            outputs = nki.simulate(kernel.function)(*tiles)
    elif backend == 'trn2':
        artifacts = dest.with_suffix('.artifacts')
        artifacts.mkdir(exist_ok=True)
        outputs, _, counts = compile_program(kernel, tiles, artifacts)
    else:
        raise ValueError(backend)
    result = {}
    for name, output in zip(kernel.writes, outputs, strict=True):
        width = tiles[-1].shape[2] if name == 'Jv' else model.nv
        assert output.dtype == np.float32 and output.shape == (128, group, width, 1)
        result[name] = output.reshape(-1, width)[:count]
    np.savez(dest, **result)


def run(packet, backend):
    dest = packet.with_suffix('.output.npz')
    command = ('import sys; from pathlib import Path; '
               f'from {MODULE} import replay; replay(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))')
    subprocess.run([sys.executable, '-c', command, packet, backend, dest], check=True, cwd=Path(__file__).parents[3])
    with np.load(dest, allow_pickle=False) as output:
        return dict(output)


def check_rates(rates, active, reference, monkeypatch):
    from tests.support.mujoco_reference import metrics

    bounds = metrics.Tolerances.load(metrics.assets_dir() / 'tolerances_extra.json').lookup(
        'solve_cg@training', 'Jaref', 'float32')
    result = metrics.check_array('Jaref', rates[active], reference, *bounds, np.float32)
    assert result.ok, result.line()


@pytest.mark.simulator
@pytest.mark.parametrize('backend', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('swap', [False, True], ids=['original', 'swapped'])
@pytest.mark.parametrize('count', [1, 2, 129])
def test_first_search_input(tmp_path, monkeypatch, count, swap, backend):
    packet = tmp_path / 'caller.npz'
    reference, rates, active, endpoints = freeze(packet, count, swap)
    result = run(packet, backend)
    for name in ('qacc', 'grad', 'search'):
        np.testing.assert_array_equal(result[name], getattr(reference, name), strict=True, err_msg=name)
    check_rates(result['Jv'], active, endpoints, monkeypatch)
    np.testing.assert_array_equal(result['Jv'], rates, strict=True)


@pytest.mark.simulator
@pytest.mark.parametrize('force_warm', [False, True], ids=['all-smooth', 'all-warm'])
def test_reject_uniform_start(tmp_path, monkeypatch, force_warm):
    packet = tmp_path / 'caller.npz'
    reference, _, active, endpoints = freeze(packet, 2, False)
    with np.load(packet, allow_pickle=False) as archive:
        fields = dict(archive)
    fields['cost_warmstart'] = fields['cost_smooth'] + np.float32(-1 if force_warm else 1)
    wrong = tmp_path / 'uniform.npz'
    np.savez(wrong, **fields)
    result = run(wrong, 'nki')
    np.testing.assert_array_equal(result['qacc'], fields['qacc_warmstart' if force_warm else 'qacc_smooth'])
    with pytest.raises(AssertionError, match='search'):
        np.testing.assert_array_equal(result['search'], reference.search, strict=True, err_msg='search')
    with pytest.raises(AssertionError, match='Jaref.*FAIL'):
        check_rates(result['Jv'], active, endpoints, monkeypatch)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('second_row, enabled', [
    pytest.param([1, 0], True, id='outer'),
    pytest.param([0.5, -0.5], True, id='coupled'),
    pytest.param([0.5, -0.5], False, id='padded'),
])
def test_reference_first_search_input(dtype, second_row, enabled):
    model, data, reference = initial_direction_case(dtype)
    rows = np.array([[[1, 0]], [second_row]], dtype=dtype)
    active = np.array([[True], [enabled]])
    data = data.replace(efc_J=rows, efc_active=active)
    selected, _ = _starts(model, data)
    ctx, slopes = cg_first_search_input(model, data, selected)

    mass = np.array([[4, 2], [2, 2]], dtype=dtype)
    qacc = reference['qacc']
    constraint = np.zeros_like(qacc)
    for env, slot in zip(*active.nonzero(), strict=True):
        row = rows[env, slot]
        constraint[env] -= 2 * row.dot(qacc[env]) * row
    assert_fields(vars(ctx), dict(qacc=qacc, qfrc_constraint=constraint), 'solve_cg@training', dtype=dtype)
    assert_fields(vars(data), dict(qfrc_smooth=reference['qfrc_smooth']), 'acceleration', dtype=dtype)
    grad = qacc @ mass.T - reference['qfrc_smooth'] - constraint
    direction = np.linalg.solve(mass, -grad.T).T
    np.testing.assert_array_equal(ctx.grad, grad, strict=True)
    np.testing.assert_array_equal(ctx.search, direction, strict=True)
    np.testing.assert_array_equal(ctx.search @ mass.T, -grad, strict=True)

    expected = np.zeros(active.shape, dtype=dtype)
    for env, slot in zip(*active.nonzero(), strict=True):
        expected[env, slot] = rows[env, slot].dot(direction[env])
    np.testing.assert_array_equal(slopes, expected, strict=True)
