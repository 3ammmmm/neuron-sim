"""Check moving material intervals against the reference on both NKI execution paths.

Compare all ten thermal outputs on NKI and on the lowered trn2 program.

Closed-form line integrals and energy budgets for moving surface traces.
"""

import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.coupling.deformable.fem_cable_heat import reference as fem_cable_heat
from neuron_sim.coupling.deformable.fem_cable_heat import reference as numpy_ref
from neuron_sim.coupling.deformable.fem_cable_heat import static
from tests.support import compiled
from tests.support.chip_probe import resources

FACES = [[0, 1, 2], [2, 1, 3]]
CASES = ('cross', 'reverse', 'descending', 'knot', 'zero_interval', 'collapsed_edge', 'collapsed_face',
         'fixed_fem', 'fixed_cable', 'disabled', 'shared129', 'equilibrium', 'zero_step', 'hot_cable', 'reuse')


def _case(mode):
    count = 129 if mode == 'shared129' else 1 if mode in ('cross', 'reverse') else 7
    rng = np.random.default_rng(176 + count)

    def batch(values):
        return np.repeat(np.array([values], np.float32), count, axis=0)

    material = np.array([0, 2, 6], np.float32)
    intervals = np.array([[1, 5], [2, 6]], np.float32)
    weights = np.array([[[1, 0, 0], [0, .25, .75]], [[.5, .5, 0], [.125, .25, .625]]], np.float32)
    fem = batch([[0, 0, 0], [1, 0, 0], [0, 2, 0], [1, 2, 1]])
    cable = batch([[0, 0, 0], [3, 0, 0], [3, 2, 1]])
    cable[:, 2, 2] += rng.uniform(0, 1, count)
    state = dict(fem_position=fem, cable_position=cable, fem_temperature=batch([18, 12, 23, 15]),
                 cable_temperature=batch([3, 7, 4]), fem_capacity=[3, 2, 5, 4], cable_capacity=[2, 4, 3],
                 conductivity=[1.25, .75], dt=rng.uniform(.03, .2, count).astype(np.float32))
    if mode == 'reverse':
        intervals, weights = intervals[:, ::-1], weights[:, ::-1]
    elif mode == 'descending':
        material = material[::-1]
    elif mode == 'knot':
        intervals[:] = [[0, 2], [6, 2]]
    elif mode == 'zero_interval':
        intervals[:, 1] = intervals[:, 0]
    elif mode == 'collapsed_edge':
        cable[::2, 1] = cable[::2, 0]
    elif mode == 'collapsed_face':
        fem[::2, 2] = [2, 0, 0]
    elif mode in ('fixed_fem', 'fixed_cable'):
        side = mode.split('_')[1]
        state[side + '_fixed'] = True
        state[side + '_temperature'][:, 0] = -0.
    elif mode == 'disabled':
        state.update(active=[False, True], conductivity=[np.nan, 1.25])
    elif mode == 'shared129':
        state.update(fem_fixed=rng.random((count, 4)) < .35, cable_fixed=rng.random((count, 3)) < .25,
                     active=rng.random((count, 2)) > .2)
        state['active'][-1] = True
        state['fem_temperature'][-1] *= 2
    elif mode == 'equilibrium':
        state['fem_temperature'][:] = state['cable_temperature'][:] = 298.15
    elif mode == 'zero_step':
        state['dt'] = 0.
    elif mode == 'hot_cable':
        state['cable_temperature'][:] = [30, 35, 47]
        state.update(fem_fixed=[True, False, False, True], cable_fixed=[False, True, False])
    return material, intervals, weights, state


def _compiled(kernel, data, folder):
    from nki import _config

    from neuron_sim.coupling.deformable.fem_cable_heat import kernel as heat
    from neuron_sim.runtime import conv as _conv

    compile_trn2 = compiled.namespace()['compile_trn2']
    chunks = {name: [] for name in kernel.writes}
    for index, inputs in enumerate(kernel.batches(data)):
        directory = folder / str(index)
        directory.mkdir(parents=True)
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compile_trn2(kernel.function, *inputs, artifacts_dir=str(directory), simulate_compiled=True)
        assert Path(neff).stat().st_size and '--target trn2' in (directory / 'log-neuron-cc.txt').read_text()
        stats = resources(directory)
        assert 0 < stats['sbuf_bytes_per_partition'] <= kernel.sbuf_peak <= _conv.CAPACITY
        count = min(128, data.nenv - index * 128)
        for name, output in zip(kernel.writes, outputs, strict=True):
            descriptor = getattr(data, name)
            if descriptor.dtype == bool:
                assert output.dtype == np.int32 and np.isin(output, [0, 1]).all()
            else:
                assert output.dtype == np.float32
            flat = output.reshape(128, *descriptor.shape[1:])
            first = chunks[name][0][0] if index else flat[0]
            np.testing.assert_array_equal(flat[count:], np.broadcast_to(first, flat[count:].shape))
            chunks[name].append(flat[:count].astype(descriptor.dtype))
    return heat.unpack_surface(data.replace(**{name: np.concatenate(parts) for name, parts in chunks.items()}))


def _kernel_surface_check(actual, reference, points, state):
    assert actual._fields == reference._fields == static.BINDING.writes
    np.testing.assert_array_equal(actual.valid, reference.valid, strict=True)
    scales = {}
    for side, nodes, weights in (('fem', points.faces, points.bary), ('cable', points.edges, points.linear)):
        name = side + '_temperature'
        scale = np.zeros_like(state[name], np.float64)
        np.add.at(scale, (slice(None), nodes), abs(reference.exchange_heat[..., None] * weights.astype(np.float32)))
        scales[side + '_heat'] = scales[side + '_fixed_heat'] = scale
        unchanged = np.broadcast_to(state.get(side + '_fixed', False), scale.shape) | (scale == 0)
        np.testing.assert_array_equal(getattr(actual, name)[unchanged].view(np.uint32),
                                      state[name][unchanged].view(np.uint32))
    scales['boundary_heat'] = sum(abs(value.astype(np.float64)).sum(1)
                                  for value in (reference.fem_fixed_heat, reference.cable_fixed_heat))
    for name in actual._fields[1:]:
        got, want = getattr(actual, name), getattr(reference, name)
        assert got.dtype == want.dtype == np.float32 and got.shape == want.shape
        ref = want.astype(np.float64)
        error = abs(got - ref)
        scale = scales.get(name, abs(ref))
        ratio = error / (16 * float(np.finfo(np.float32).eps) * (1 + scale))
        assert np.all(ratio <= 1), (name, ratio.max())
        silent = scale == 0
        if name.endswith('_fixed_heat'):
            silent |= ~np.broadcast_to(state.get(name.removesuffix('_heat'), False), ref.shape)
        np.testing.assert_array_equal(got[silent].view(np.uint32), want[silent].view(np.uint32), err_msg=name)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('mode', CASES)
def test_surface(mode, level, tmp_path):
    import nki

    from neuron_sim.coupling.deformable.fem_cable_heat import kernel as heat

    material, intervals, weights, state = _case(mode)
    assert heat.SURFACE_BINDING is static.BINDING
    with (patch.object(numpy_ref, 'surface_heat', side_effect=AssertionError),
          patch.object(static, 'bind', side_effect=AssertionError)):
        kernel = heat.build_surface(FACES, 4, 3)
    for step in range(2 if mode == 'reuse' else 1):
        points = static.bind(material, FACES, intervals, weights)
        reference = numpy_ref.surface_heat(points, **state)
        with (patch.object(numpy_ref, 'surface_heat', side_effect=AssertionError),
              patch.object(static, 'bind', side_effect=AssertionError),
              patch.object(nki, 'simulate', wraps=nki.simulate) as sim):
            if level == 'nki':
                actual = heat.surface_heat(kernel, material, intervals, weights, **state)
                assert sim.call_count == (len(reference.boundary_heat) + 127) // 128
            else:
                data = heat.prepare_surface(kernel, material, intervals, weights, **state)
                actual = _compiled(kernel, data, tmp_path / str(step))
                assert not sim.called
        _kernel_surface_check(actual, reference, points, state)
        if mode == 'reuse' and not step:
            state.update(fem_temperature=actual.fem_temperature, cable_temperature=actual.cable_temperature)
            state['fem_position'][::2, 1] = state['fem_position'][::2, 0]
            state['cable_position'][:, 1, 0] *= .5
            material[1] = 3.5
            intervals[:] = [[3, .5], [4, 5.5]]
            weights[:] = weights[:, ::-1].copy()


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['direction', 'overwrite'])
def test_nki_fault(monkeypatch, fault):
    from neuron_sim.coupling.deformable.fem_cable_heat import kernel as heat
    from neuron_sim.runtime import conv as _conv

    material, intervals, weights, state = _case('reverse')
    points = static.bind(material, FACES, intervals, weights)
    reference = numpy_ref.surface_heat(points, **state)
    issue = _conv.Context.issue

    def broken(cx, op, dst, left, right=None):
        if fault == 'direction' and op == 'copy_if' and cx.shapes[left.slot][-1] == 6:
            return
        if fault == 'overwrite' and op == 'add' and dst == left and dst.shape == (1, 1) and dst.first == 1:
            return issue(cx, 'copy', dst, right)
        return issue(cx, op, dst, left, right)

    monkeypatch.setattr(_conv.Context, 'issue', broken)
    kernel = heat.build_surface(FACES, 4, 3)
    actual = heat.surface_heat(kernel, material, intervals, weights, **state)
    with pytest.raises(AssertionError, match='fem_point_temperature' if fault == 'direction' else 'fem_heat'):
        _kernel_surface_check(actual, reference, points, state)


_SINGLE = ('endpoint', 'reverse', 'fixed_source', 'fixed_sink', 'equilibrium', 'zero_step')


@pytest.fixture(params=(*_SINGLE, 'thermostats', 'partial', 'short', 'shared129', 'cancel', 'open'))
def case(request):
    mode = request.param
    if mode in _SINGLE:
        fraction = {'reverse': 1, 'equilibrium': .75}.get(mode, 0)
        return dict(tets=[[3, 0, 2, 1]], owner=[0], weights=[[0, 1, 0, 0]], edges=[[1, 0]], segment=[0],
                    fraction=[fraction], resistance=2, fem_capacity=3, cable_capacity=6,
                    fem_fixed=mode == 'fixed_source', cable_fixed=mode == 'fixed_sink',
                    fem_temperature=np.array([[80, 16, 24, 32]], np.float32),
                    cable_temperature=np.array([[100, 20]], np.float32),
                    dt={'reverse': 400, 'zero_step': 0}.get(mode, 4))
    if mode == 'cancel':
        return dict(tets=[[0, 1, 2, 3]], owner=[0, 0], weights=[[.25] * 4] * 2, edges=[[0, 1]], segment=[0, 0],
                    fraction=[0, 1], resistance=1, fem_capacity=2, cable_capacity=3,
                    fem_temperature=np.array([[20, 40, 60, 80]], np.float32),
                    cable_temperature=np.array([[90, 10]], np.float32), dt=1)
    nenv = 129 if mode == 'shared129' else 7
    rng = np.random.default_rng(129 + nenv)
    temperature = rng.uniform(5, 95, (nenv, 9)).astype(np.float32)
    capacity = rng.uniform(1, 8, temperature.shape).astype(np.float32)
    fixed = rng.random(temperature.shape) < .3
    fixed[0] = False
    fixed[1] = True
    if mode == 'thermostats':
        fixed[:] = True
    resistance = rng.uniform(.3, 4, (nenv, 3)).astype(np.float32)
    connected = np.ones_like(resistance, bool)
    step = rng.uniform(.1, 2, nenv).astype(np.float32)
    if mode == 'open':
        resistance[:] = np.inf
        temperature[:, 5] = -0.
    if mode == 'partial':
        connected[::2, 0] = False
        connected[3] = False
        resistance[1::2, 2] = np.inf
        step[4] = 0
    if mode == 'short':
        step *= 1e-5
    if mode == 'shared129':
        connected[:] = rng.random(connected.shape) > .2
        connected[-1] = True
        temperature[-1, :5] = 10
        temperature[-1, 6:] = 90
    return dict(tets=[[2, 0, 1, 3], [1, 4, 2, 3]], owner=[1, 0, 0],
                weights=[[.25, .125, .5, .125], [.4, .3, .2, .1], [0, .25, 0, .75]],
                edges=[[2, 1], [1, 0]], segment=[0, 1, 0], fraction=[.25, .625, .8],
                resistance=resistance, connected=connected, dt=step,
                fem_temperature=temperature[:, :6], fem_capacity=capacity[:, :6], fem_fixed=fixed[:, :6],
                cable_temperature=temperature[:, 6:], cable_capacity=capacity[:, 6:], cable_fixed=fixed[:, 6:])


def _kernel_check(actual, expected, case):
    from neuron_sim.coupling.deformable.fem_cable_heat import kernel as heat

    assert actual._fields == expected._fields == heat.BINDING.writes
    scales = {}
    for side, nodes, weights in (
        ('fem', np.asarray(case['tets'])[case['owner']], np.asarray(case['weights'], np.float32)),
        ('cable', np.asarray(case['edges'])[case['segment']],
         np.stack((1 - np.asarray(case['fraction'], np.float32), case['fraction']), axis=1).astype(np.float32)),
    ):
        scale = np.zeros_like(case[side + '_temperature'], np.float64)
        np.add.at(scale, (slice(None), nodes), np.abs(expected.exchange_heat[..., None] * weights))
        scales[side + '_heat'] = scale
        scales[side + '_fixed_heat'] = scale
        name = side + '_temperature'
        unchanged = np.broadcast_to(case.get(side + '_fixed', False), scale.shape) | (scale == 0)
        np.testing.assert_array_equal(getattr(actual, name)[unchanged].view(np.uint32),
                                      case[name][unchanged].view(np.uint32))
    scales['boundary_heat'] = sum(np.abs(field.astype(np.float64)).sum(axis=1)
                                  for field in (expected.fem_fixed_heat, expected.cable_fixed_heat))
    for name, got, want in zip(actual._fields, actual, expected, strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype == np.float32
        ref = want.astype(np.float64)
        bound = 16 * float(np.finfo(np.float32).eps) * (1 + scales.get(name, np.abs(ref)))
        error = np.abs(got - ref)
        ratio = error / bound
        assert np.all(ratio <= 1), (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
        if name.endswith('_heat'):
            silent = scales.get(name, np.abs(ref)) == 0
            if name in ('fem_fixed_heat', 'cable_fixed_heat'):
                silent |= ~np.broadcast_to(case.get(name.removesuffix('_heat'), False), ref.shape)
            np.testing.assert_array_equal(got[silent].view(np.uint32), want[silent].view(np.uint32))


@pytest.mark.simulator
def test_nki(case):
    import nki

    from neuron_sim.coupling.deformable.fem_cable_heat import kernel as heat

    expected = numpy_ref.run(**case)
    with (patch.object(numpy_ref, 'run', side_effect=AssertionError),
          patch.object(nki, 'simulate', wraps=nki.simulate) as sim):
        actual = heat.run(**case)
    assert sim.call_count == (len(expected.boundary_heat) + 127) // 128
    _kernel_check(actual, expected, case)


@pytest.mark.simulator
def test_nki_lost_cable_heat(monkeypatch):
    from neuron_sim.coupling.deformable.fem_cable_heat import kernel as heat

    advance = heat._advance

    def lose_side(cx, side, links, inverse, sign):
        return advance(cx, side, links, inverse, 0. if side == 'cable' else sign)

    monkeypatch.setattr(heat, '_advance', lose_side)
    inputs = dict(tets=[[0, 1, 2, 3]], owner=[0], weights=[[.25] * 4], edges=[[0, 1]], segment=[0],
                  fraction=[.5], resistance=1, fem_capacity=2, cable_capacity=3, dt=1,
                  fem_temperature=np.array([[10, 20, 30, 40]], np.float32),
                  cable_temperature=np.array([[60, 80]], np.float32))
    actual = heat.run(**inputs)
    expected = numpy_ref.run(**inputs)
    with pytest.raises(AssertionError, match='cable_heat'):
        _kernel_check(actual, expected, inputs)


@pytest.mark.compiled
def test_trn2(case, tmp_path):
    from nki import _config

    from neuron_sim.coupling.deformable.fem_cable_heat import kernel as heat
    from neuron_sim.runtime import conv as _conv

    compile_trn2 = compiled.namespace()['compile_trn2']
    kernel, data = heat.prepare(**case)
    chunks = []
    for index, inputs in enumerate(kernel.batches(data)):
        folder = tmp_path / str(index)
        folder.mkdir()
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compile_trn2(kernel.function, *inputs, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size and '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
        stats = resources(folder)
        assert 0 < stats['sbuf_bytes_per_partition'] <= kernel.sbuf_peak <= _conv.CAPACITY
        count = min(128, data.nenv - index * 128)
        batch = []
        for name, value in zip(kernel.writes, outputs, strict=True):
            shape = getattr(data, name).shape[1:]
            assert value.shape == (128, 1, 1, *(shape or (1,)))
            flat = value.reshape(128, *shape)
            first = chunks[0][len(batch)][0] if chunks else flat[0]
            np.testing.assert_array_equal(flat[count:], np.broadcast_to(first, flat[count:].shape))
            batch.append(flat[:count])
        chunks.append(batch)
    actual = heat.FemCableHeat(*(np.concatenate(parts) for parts in zip(*chunks, strict=True)))
    _kernel_check(actual, numpy_ref.run(**case), case)


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_surface_check(actual, reference, dtype):
    expected = np.asarray(reference, dtype=np.float64)
    assert actual.dtype == dtype and actual.shape == expected.shape
    bound = 16 * float(np.finfo(dtype).eps) * (1 + abs(expected))
    ratio = abs(actual.astype(np.float64) - expected) / bound
    assert np.all(ratio <= 1), ratio.max()


def _points(interval=(1, 5), material=(0, 2, 6)):
    weights = [[1, 0, 0], [0, .5, .5]]
    if interval[0] > interval[1]:
        weights.reverse()
    return static.bind(material, [[0, 1, 2]], [interval], [weights])


def _state(dtype, count=1):
    def batch(values):
        return np.repeat(np.array([values], dtype=dtype), count, axis=0)

    return dict(fem_position=batch([[0, 0, 0], [2, 0, 0], [0, 3, 0]]),
                cable_position=batch([[0, 0, 0], [4, 0, 0], [4, 4, 0]]),
                fem_temperature=batch([10, 10, 10]), cable_temperature=batch([2, 2, 2]),
                fem_capacity=[2, 4, 8], cable_capacity=[4, 2, 1], conductivity=2, dt=.5)


@pytest.mark.parametrize('interval', [(1, 5), (5, 1)])
def test_partial_edges(dtype, interval):
    result = numpy_ref.surface_heat(_points(interval), **_state(dtype))
    assert numpy_ref.BINDING is static.BINDING and result._fields == static.BINDING.writes
    np.testing.assert_array_equal(result.valid, [[True] * 4])
    _reference_surface_check(result.length, [[1, 1, 1.5, 1.5]], dtype)
    _reference_surface_check(result.fem_point_temperature, [[10] * 4], dtype)
    _reference_surface_check(result.cable_point_temperature, [[2] * 4], dtype)
    _reference_surface_check(result.heat_rate, [[16, 16, 24, 24]], dtype)
    _reference_surface_check(result.exchange_heat, [[8, 8, 12, 12]], dtype)
    _reference_surface_check(result.fem_heat, [[-23, -8.5, -8.5]], dtype)
    _reference_surface_check(result.cable_heat, [[4, 27, 9]], dtype)
    _reference_surface_check(result.fem_temperature, [[-1.5, 7.875, 8.9375]], dtype)
    _reference_surface_check(result.cable_temperature, [[3, 15.5, 11]], dtype)


def test_reverse_storage(dtype):
    state = _state(dtype)
    state['cable_position'] = state['cable_position'][:, ::-1]
    result = numpy_ref.surface_heat(_points(material=(6, 2, 0)), **state)
    _reference_surface_check(result.length, [[1.5, 1.5, 1, 1]], dtype)
    _reference_surface_check(result.cable_heat, [[9, 27, 4]], dtype)
    _reference_surface_check(result.fem_heat, [[-23, -8.5, -8.5]], dtype)


def test_linear_gap(dtype):
    state = _state(dtype)
    state['fem_temperature'][0] = [8, 12, 20]
    state['cable_temperature'][0] = [2, 4, 9]
    result = numpy_ref.surface_heat(_points((0, 2)), **state)
    coordinate = (1 + np.array([[-1., 1.]]) / np.sqrt(3)) / 2
    _reference_surface_check(result.fem_point_temperature, 8 + 8 * coordinate, dtype)
    _reference_surface_check(result.cable_point_temperature, 2 + 2 * coordinate, dtype)
    _reference_surface_check(result.exchange_heat, 12 + 12 * coordinate, dtype)
    _reference_surface_check(result.fem_heat, [[-16, -10, -10]], dtype)
    _reference_surface_check(result.cable_heat, [[16, 20, 0]], dtype)


def test_thermostats(dtype):
    state = _state(dtype)
    result = numpy_ref.surface_heat(_points(), **state, fem_fixed=[True, False, False],
                                    cable_fixed=[False, True, False])
    _reference_surface_check(result.fem_fixed_heat, [[23, 0, 0]], dtype)
    _reference_surface_check(result.cable_fixed_heat, [[0, -27, 0]], dtype)
    _reference_surface_check(result.boundary_heat, [-4], dtype)
    assert result.fem_temperature[0, 0] == 10 and result.cable_temperature[0, 1] == 2
    stored = sum(((getattr(result, side + '_temperature') - state[side + '_temperature'])
                  * np.asarray(state[side + '_capacity'], dtype=dtype)).sum(1) for side in ('fem', 'cable'))
    _reference_surface_check(stored, [-4], dtype)
    _reference_surface_check(result.fem_heat.sum(1) + result.cable_heat.sum(1), [0], dtype)


def test_shared_faces(dtype):
    points = static.bind([0, 2, 6], [[0, 1, 2], [2, 0, 1]], [[0, 2], [2, 6]],
                         [[[0, 0, 1]] * 2, [[.5, .5, 0]] * 2])
    state = _state(dtype)
    state['conductivity'] = [1, 3]
    result = numpy_ref.surface_heat(points, **state)
    _reference_surface_check(result.fem_heat, [[-24, 0, -40]], dtype)
    _reference_surface_check(result.cable_heat, [[8, 32, 24]], dtype)
    _reference_surface_check(result.fem_temperature, [[-2, 10, 5]], dtype)


@pytest.mark.parametrize('count', [1, 7, 129])
def test_deformation_batch(dtype, count):
    state = _state(dtype, count)
    index = np.arange(count)
    scale = 1 + index % 5 / 8
    state['cable_position'][:, 2, 1] = 4 * scale
    state['fem_position'][:, 2, 2] = index
    state['fem_temperature'][:] = (index % 11)[:, None]
    state['dt'] = (index % 4 + 1) / 16
    active = index % 5 != 3
    state['conductivity'] = np.where(active[:, None], 2., np.nan)
    result = numpy_ref.surface_heat(_points(), **state, active=active[:, None])
    flux = 2 * (index % 11 - 2) * active
    first = flux * state['dt'] * 2
    second = flux * state['dt'] * 3 * scale
    cable = np.column_stack((first / 4, .75 * first + .625 * second, .375 * second))
    half = -(first + 5 * second) / 16
    fem = np.column_stack((-(7 * first + 3 * second) / 8, half, half))
    np.testing.assert_array_equal(result.valid, np.repeat(active[:, None], 4, axis=1))
    _reference_surface_check(result.length.sum(1), active * (2 + 3 * scale), dtype)
    _reference_surface_check(result.heat_rate.sum(1), flux * (2 + 3 * scale), dtype)
    _reference_surface_check(result.cable_heat, cable, dtype)
    _reference_surface_check(result.fem_heat, fem, dtype)
    _reference_surface_check(result.cable_temperature, 2 + cable / [4, 2, 1], dtype)
    _reference_surface_check(result.fem_temperature, (index % 11)[:, None] + fem / [2, 4, 8], dtype)
    np.testing.assert_array_equal(result.cable_temperature[~active], state['cable_temperature'][~active])


def test_collapsed_geometry(dtype):
    state = _state(dtype, 3)
    state['fem_position'][0, 2] = [1, 0, 0]
    state['cable_position'][1, 1] = [0, 0, 0]
    state['cable_position'][1, 2] = [0, 4, 0]
    state['cable_position'][2, 2] = [4, 0, 0]
    result = numpy_ref.surface_heat(_points(), **state)
    np.testing.assert_array_equal(result.valid, [[False] * 4, [False, False, True, True], [True, True, False, False]])
    for field in result[1:6]:
        np.testing.assert_array_equal(field[~result.valid], 0)
    _reference_surface_check(result.cable_heat, [[0, 0, 0], [0, 15, 9], [4, 12, 0]], dtype)


def test_empty_and_padding(dtype):
    points = static.bind([0, 2, 6], [[-1] * 3, [0, 1, 2]], [[np.nan, -1], [2, 2]],
                         [[[np.nan] * 3] * 2, [[1, 0, 0]] * 2], valid=[False, True])
    state = _state(dtype)
    result = numpy_ref.surface_heat(points, **state)
    assert result.valid.shape == (1, 0)
    for field in result[6:11]:
        np.testing.assert_array_equal(field, 0)
    np.testing.assert_array_equal(result.fem_temperature, state['fem_temperature'])
    np.testing.assert_array_equal(result.cable_temperature, state['cable_temperature'])


def test_equilibrium(dtype):
    state = _state(dtype)
    state['fem_temperature'].fill(298.15)
    state['cable_temperature'].fill(298.15)
    result = numpy_ref.surface_heat(_points(), **state)
    np.testing.assert_array_equal(result.heat_rate, 0)
    np.testing.assert_array_equal(result.fem_temperature, state['fem_temperature'])
    np.testing.assert_array_equal(result.cable_temperature, state['cable_temperature'])


def test_zero_step(dtype):
    state = _state(dtype)
    state['dt'] = 0
    result = numpy_ref.surface_heat(_points(), **state)
    _reference_surface_check(result.heat_rate, [[16, 16, 24, 24]], dtype)
    np.testing.assert_array_equal(result.exchange_heat, 0)
    np.testing.assert_array_equal(result.fem_temperature, state['fem_temperature'])
    np.testing.assert_array_equal(result.cable_temperature, state['cable_temperature'])


@pytest.mark.parametrize('material, interval', [([0, 0, 2], [0, 1]), ([0, 2, 1], [0, 1]),
                                               ([0, 2, 6], [7, 2]), ([0, 2, 6], [-1, 2])])
def test_bad_material(material, interval):
    with pytest.raises(ValueError):
        _points(interval, material)


def _reference_check(actual, expected, dtype, scale=None):
    assert actual.dtype == dtype
    expected = np.asarray(expected, dtype=np.float64)
    assert actual.shape == expected.shape
    bound = 16 * float(np.finfo(dtype).eps) * (1 + (np.abs(expected) if scale is None else scale))
    ratio = np.abs(actual.astype(np.float64) - expected) / bound
    assert np.all(ratio <= 1), ratio.max()
    np.testing.assert_array_equal(actual[expected == 0], 0)


def _link(dtype):
    return dict(tets=[[3, 0, 2, 1]], owner=[0], weights=[[0, 1, 0, 0]],
                edges=[[1, 0]], segment=[0], fraction=[0], resistance=2,
                fem_temperature=np.array([[80, 16, 24, 32]], dtype=dtype), fem_capacity=3,
                cable_temperature=np.array([[100, 20]], dtype=dtype), cable_capacity=6, dt=4)


@pytest.mark.parametrize('fraction', [0, 1])
@pytest.mark.parametrize('step', [4, 400])
def test_two_capacities(dtype, fraction, step):
    data = _link(dtype)
    data.update(fraction=[fraction], dt=step)
    result = fem_cable_heat.run(**data)
    initial = [20, 100][fraction]
    equilibrium = (80 + 2 * initial) / 3
    gap = (80 - initial) * math.exp(-step / 4)
    final = equilibrium + 2 * gap / 3
    heat = 3 * (80 - final)
    cable = [100., 20.]
    cable[1 - fraction] = equilibrium - gap / 3
    _reference_check(result.exchange_heat, [[heat]], dtype)
    _reference_check(result.fem_temperature, [[final, 16, 24, 32]], dtype)
    _reference_check(result.cable_temperature, [cable], dtype)
    _reference_check(result.fem_heat, [[-heat, 0, 0, 0]], dtype)
    _reference_check(result.cable_heat, [[fraction * heat, (1 - fraction) * heat]], dtype)
    np.testing.assert_array_equal(result.boundary_heat, 0)


def test_interior_thermostats(dtype):
    data = _link(dtype)
    data.update(weights=[[1/8, 1/2, 1/4, 1/8]], fraction=[1/4], fem_fixed=True, cable_fixed=True)
    result = fem_cable_heat.run(**data)
    np.testing.assert_array_equal(result.fem_point_temperature, [[52]])
    np.testing.assert_array_equal(result.cable_point_temperature, [[40]])
    np.testing.assert_array_equal(result.exchange_heat, [[24]])
    np.testing.assert_array_equal(result.fem_heat, [[-12, -3, -6, -3]])
    np.testing.assert_array_equal(result.cable_heat, [[6, 18]])
    np.testing.assert_array_equal(result.fem_fixed_heat, [[12, 3, 6, 3]])
    np.testing.assert_array_equal(result.cable_fixed_heat, [[-6, -18]])
    np.testing.assert_array_equal(result.boundary_heat, 0)
    np.testing.assert_array_equal(result.fem_temperature, data['fem_temperature'])
    np.testing.assert_array_equal(result.cable_temperature, data['cable_temperature'])


@pytest.mark.parametrize('step', [12, 2**-25])
def test_fixed_source(dtype, step):
    data = _link(dtype)
    data.update(fem_fixed=[True, False, False, False], dt=step)
    result = fem_cable_heat.run(**data)
    heat = -360 * math.expm1(-step / 12)
    _reference_check(result.boundary_heat, [heat], dtype)
    _reference_check(result.fem_fixed_heat, [[heat, 0, 0, 0]], dtype)
    _reference_check(result.cable_temperature, [[100, 20 + heat / 6]], dtype)
    np.testing.assert_array_equal(result.fem_temperature, data['fem_temperature'])
    assert result.exchange_heat.item() > 0


@pytest.mark.parametrize('change', [dict(connected=False), dict(resistance=np.inf), dict(dt=0), dict(fraction=[.75])])
def test_no_exchange(dtype, change):
    data = _link(dtype)
    data.update(change)
    result = fem_cable_heat.run(**data)
    for field in result[2:8]:
        np.testing.assert_array_equal(field, 0)
    np.testing.assert_array_equal(result.fem_temperature, data['fem_temperature'])
    np.testing.assert_array_equal(result.cable_temperature, data['cable_temperature'])


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_shared_balance(dtype, nenv):
    rng = np.random.default_rng(29029)
    temperature = rng.uniform(5, 95, (nenv, 8)).astype(dtype)
    capacity = rng.uniform(1, 8, (nenv, 8)).astype(dtype)
    fixed = rng.random((nenv, 8)) < .25
    fixed[0] = False
    connected = rng.random((nenv, 3)) > .2
    connected[0] = True
    resistance = rng.uniform(1, 4, (nenv, 3)).astype(dtype)
    step = rng.uniform(.1, 1, nenv).astype(dtype)
    result = fem_cable_heat.run(
        [[2, 0, 1, 3], [1, 4, 2, 3]], [1, 0, 0],
        [[.25, .125, .5, .125], [.5, .25, .125, .125], [0, .25, 0, .75]],
        [[2, 1], [1, 0]], [0, 1, 0], [.25, .625, .875], resistance,
        temperature[:, :5].copy(), capacity[:, :5], temperature[:, 5:].copy(), capacity[:, 5:], step,
        connected=connected, fem_fixed=fixed[:, :5], cable_fixed=fixed[:, 5:],
    )
    fem = np.array([[0, 2, 4, 1, 1], [2, 1, 4, 1, 0], [2, 0, 0, 6, 0]]) / 8
    cable = np.array([[0, 2, 6], [5, 3, 0], [0, 7, 1]]) / 8
    incidence = np.column_stack((-fem, cable))
    start = temperature.astype(float)
    capacity = capacity.astype(float)
    _reference_check(result.fem_point_temperature, start[:, :5] @ fem.T, dtype)
    _reference_check(result.cable_point_temperature, start[:, 5:] @ cable.T, dtype)
    exchange = np.zeros((nenv, 3))
    for env, link in zip(*np.nonzero(connected), strict=True):
        row = incidence[link]
        response = row @ np.diag(~fixed[env] / capacity[env]) @ row
        duration = float(step[env]) / float(resistance[env, link])
        gain = -math.expm1(-duration * response) / response if response else duration
        exchange[env, link] = -(row @ start[env]) * gain
    _reference_check(result.exchange_heat, exchange, dtype)
    loads = exchange @ incidence
    scale = abs(exchange) @ abs(incidence)
    reaction = np.where(fixed, -loads, 0)
    updated = start + (loads + reaction) / capacity
    for side, nodes in [('fem', slice(5)), ('cable', slice(5, None))]:
        _reference_check(getattr(result, side + '_heat'), loads[:, nodes], dtype, scale[:, nodes])
        _reference_check(getattr(result, side + '_fixed_heat'), reaction[:, nodes], dtype, scale[:, nodes])
        actual = getattr(result, side + '_temperature')
        _reference_check(actual, updated[:, nodes], dtype)
        mask = fixed[:, nodes]
        np.testing.assert_array_equal(actual[mask], start[:, nodes][mask])
    _reference_check(result.boundary_heat, reaction.sum(axis=1), dtype, (scale * fixed).sum(axis=1))
    final = np.column_stack((result.fem_temperature, result.cable_temperature)).astype(float)
    residual = ((final - start) * capacity).sum(axis=1) - result.boundary_heat
    budget = ((abs(updated) + abs(start)) * capacity).sum(axis=1) + abs(reaction).sum(axis=1)
    assert np.all(abs(residual) <= 16 * np.finfo(dtype).eps * (1 + budget))


@pytest.mark.parametrize('change', [dict(fraction=[1.1]), dict(owner=[-1]), dict(weights=[[0, 0, 0, .9]]),
                                    dict(resistance=0), dict(cable_capacity=0), dict(dt=-1)])
def test_invalid_link(dtype, change):
    data = _link(dtype)
    data.update(change)
    with pytest.raises(ValueError):
        fem_cable_heat.run(**data)
