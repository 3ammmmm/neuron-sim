"""Closed-form thermal pairs and independent dense cloth seam assembly, then the kernel against the reference.

The kernel cases compare both device execution paths with the reference batch definition.
"""

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.cloth.seams.cloth_seam_heat.reference import cloth_seam_heat
from neuron_sim.cloth.seams.cloth_seam_heat.reference import cloth_seam_heat as numpy_ref
from tests.support import compiled

EDGES = np.array([[[0, 1], [2, 3]], [[0, 1], [3, 4]], [[1, 5], [4, 5]], [[2, 3], [0, 1]]])
COORD = np.array([[0.125, 0.25], [0.75, 0.5], [0.25, 0.75], [1, 0]])
equal = np.testing.assert_array_equal


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _check(actual, expected, scale=None):
    expected = np.asarray(expected, dtype=float)
    assert actual.shape == expected.shape
    bound = 16 * np.finfo(actual.dtype).eps * (1 + (abs(expected) if scale is None else scale))
    ratio = np.max(abs(actual.astype(float) - expected) / bound)
    assert ratio <= 1, ratio
    return ratio


@pytest.mark.parametrize('step', [0, 2**-26, 0.5, 100])
@pytest.mark.parametrize('first,second', [(4, 28), (28, 4)])
def test_pair(dtype, step, first, second):
    temperature = np.array([[first, 91, 73, second]], dtype=dtype)
    result = cloth_seam_heat(temperature, [2, 1, 1, 6], EDGES[:1], [0, 1], 3, 2, step)
    power = 1.5 * (second - first)
    heat = power * -math.expm1(-step)
    equal(result.point_temperature, [[[first, second]]])
    equal(result.point_power, [[[power, -power]]])
    _check(result.point_heat, [[[heat, -heat]]])
    _check(result.node_heat, [[heat, 0, 0, -heat]])
    _check(result.temperature, [[first + heat / 2, 91, 73, second - heat / 6]])
    equal(result.temperature[:, 1:3], temperature[:, 1:3])
    if step == 0:
        equal(result.temperature, temperature)
    else:
        assert result.point_heat[0, 0, 0] != 0


@pytest.mark.parametrize('offset', [0, -8, 4])
def test_linear_field(dtype, offset):
    temperature = np.array([[2, 18, 2 + offset, 10 + offset, 18 + offset]], dtype=dtype)
    result = cloth_seam_heat(temperature, 2, EDGES[:2], COORD[:2], [1, 3], [2, 4], 0.5)
    equal(result.point_temperature, [[[4, 4 + offset], [14, 14 + offset]]])
    equal(result.point_power[..., 0], [[offset / 2, 3 * offset / 4]])
    equal(result.point_heat[..., 0], -result.point_heat[..., 1])
    for side, nodes in enumerate((slice(2), slice(2, 5))):
        _check(result.node_heat[:, nodes].sum(axis=1), result.point_heat[:, :, side].astype(float).sum(axis=1))
    if not offset:
        equal(result.temperature, temperature)


def test_shared_hot_node(dtype):
    temperature = np.array([[30, 0, 0, 0, 0]], dtype=dtype)
    result = cloth_seam_heat(temperature, 1, EDGES[:2], 0, [1, 2], 1, 100)
    equal(result.point_power[..., 0], [[-30, -60]])
    _check(result.temperature, [[10.5, 0, 7.5, 12, 0]])
    assert np.all(result.temperature >= 0)
    equal(result.node_heat.sum(), 0)


@pytest.mark.parametrize('mode', ['failed', 'inactive', 'insulated', 'zero_length'])
def test_withdraw_connection(dtype, mode):
    temperature = np.array([[12, 8, 2, 4, 1]], dtype=dtype)
    other = cloth_seam_heat(temperature, 2, EDGES[1:2], COORD[1:2], 2, 3, 1)
    result = cloth_seam_heat(temperature, 2, EDGES[:2], COORD[:2],
                             [0 if mode == 'zero_length' else 100, 2],
                             [np.inf if mode == 'insulated' else 1, 3], 1,
                             active=[mode != 'inactive', True], failed=[mode == 'failed', False])
    equal(result.point_temperature[0, 0], [11.5, 2.5])
    equal(result.point_power[:, 0], 0)
    equal(result.point_heat[:, 0], 0)
    equal(result.node_heat, other.node_heat)
    equal(result.temperature, other.temperature)


def test_empty(dtype):
    temperature = np.array([[1, 2, 3]], dtype=dtype)
    result = cloth_seam_heat(temperature, 1, EDGES[:0], 0, 1, 1, 1)
    assert result.point_heat.shape == (1, 0, 2)
    equal(result.node_heat, 0)
    equal(result.temperature, temperature)


def test_uniform_field(dtype):
    temperature = np.full((7, 6), 293.15, dtype=dtype)
    result = cloth_seam_heat(temperature, 1, EDGES, [0.13, 0.7], 3, 0.01, 1)
    equal(result.point_temperature, temperature[0, 0])
    equal(result.point_power, 0)
    equal(result.node_heat, 0)
    equal(result.temperature, temperature)


@pytest.mark.parametrize('override,error', [({'heat_capacity': 0}, ValueError), ({'dt': -1}, ValueError),
                                            ({'coordinate': 1.1}, ValueError), ({'length': -2}, ValueError),
                                            ({'resistance': 0}, ValueError), ({'failed': 1}, TypeError),
                                            ({'edges': EDGES - 1}, IndexError)])
def test_invalid(dtype, override, error):
    inputs = dict(heat_capacity=1, edges=EDGES, coordinate=COORD, length=1, resistance=1, dt=1)
    with pytest.raises(error):
        cloth_seam_heat(np.ones((1, 6), dtype=dtype), **(inputs | override))


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_dense_matrix(dtype, nenv):
    rng = np.random.default_rng(3501)
    temperature = rng.uniform(1, 9, (nenv, 6)).astype(dtype)
    capacity = rng.uniform(1, 4, temperature.shape).astype(dtype)
    length = rng.uniform(0.25, 1, (nenv, 4)).astype(dtype)
    resistance = rng.uniform(1, 3, length.shape).astype(dtype)
    step = rng.uniform(0.1, 2, nenv).astype(dtype)
    failed = rng.random(length.shape) < 0.25
    active = rng.random(length.shape) > 0.125
    initial = temperature.astype(float)
    result = cloth_seam_heat(temperature, capacity, EDGES, COORD, length, resistance, step, active, failed)
    equal(temperature, initial)
    assert all(field.dtype == dtype for field in result)

    left = np.array([[.875, .125, 0, 0, 0, 0], [.25, .75, 0, 0, 0, 0],
                     [0, .75, 0, 0, 0, .25], [0, 0, 0, 1, 0, 0]])
    right = np.array([[0, 0, .75, .25, 0, 0], [0, 0, 0, .5, .5, 0],
                      [0, 0, 0, 0, .25, .75], [1, 0, 0, 0, 0, 0]])
    difference = right - left
    points = np.stack((initial @ left.T, initial @ right.T), axis=-1)
    conductance = length.astype(float) / resistance * (active & ~failed)
    power = (initial @ difference.T) * conductance
    budget = conductance @ (left + right) / capacity
    rates = np.array([[max(row[side > 0]) + max(row[opposite > 0])
                       for side, opposite in zip(left, right, strict=True)] for row in budget])
    duration = np.array([[-math.expm1(-float(delta) * rate) / rate if rate else 0 for rate in row]
                         for row, delta in zip(rates, step, strict=True)])
    heat = power * duration
    matrices = difference.T @ ((conductance * duration)[..., None] * difference)
    nodal = -np.einsum('bij,bj->bi', matrices, initial)
    scale = abs(heat) @ (left + right)
    _check(result.point_temperature, points)
    _check(result.point_power[..., 0], power)
    _check(result.point_heat[..., 0], heat)
    _check(result.node_heat, nodal, scale)
    _check(result.temperature, initial + nodal / capacity)
    _check(result.node_heat.sum(axis=1), np.zeros(nenv), scale.sum(axis=1))
    _check((result.temperature * capacity).sum(axis=1), (initial * capacity).sum(axis=1))
    equal(result.point_power[..., 1], -result.point_power[..., 0])
    equal(result.point_heat[..., 1], -result.point_heat[..., 0])
    equal(result.point_heat[failed | ~active], 0)
    equal(result.temperature[scale == 0], initial[scale == 0])


CASES = ('pair', 'reverse', 'short', 'zero_step', 'saturated', 'shared', 'permuted', 'failed',
         'inactive', 'insulated', 'zero_length', 'uniform', 'repeated', 'fractional', 'mixed', 'tail')


def _case(case):
    nenv = 129 if case == 'tail' else (1 if case in CASES[:5] else 7)
    rng = np.random.default_rng(135)
    edges, coordinate = EDGES.copy(), COORD.copy()
    temperature = rng.uniform(1, 30, (nenv, 6)).astype(np.float32)
    capacity = rng.uniform(0.5, 4, temperature.shape).astype(np.float32)
    shape = (nenv, len(edges))
    length = rng.uniform(0.1, 3, shape).astype(np.float32)
    resistance = rng.uniform(0.5, 3, shape).astype(np.float32)
    step = rng.uniform(0.01, 2, nenv).astype(np.float32)
    active, failed = np.ones(shape, bool), np.zeros(shape, bool)
    if nenv == 1:
        temperature[:] = [4, 91, 73, 28, 6, 8]
        if case == 'reverse':
            temperature[0, [0, 3]] = [28, 4]
        capacity[:] = [2, 1, 1, 6, 1, 1]
        edges, coordinate = edges[:1], [[0, 1]]
        length, resistance, active, failed = 3, 2, True, False
        step[:] = {'short': 2.**-26, 'zero_step': 0., 'saturated': 100.}.get(case, 0.5)
    elif case == 'permuted':
        order = [2, 0, 3, 1]
        edges, coordinate = edges[order], coordinate[order]
        length, resistance = length[:, order], resistance[:, order]
    elif case == 'failed':
        failed[:, 1] = True
        length[:, 1] = np.nan
    elif case == 'inactive':
        active[:, 2] = False
        resistance[:, 2] = np.nan
    elif case == 'insulated':
        resistance[:, 0] = np.inf
    elif case == 'zero_length':
        length[:, 3] = 0
    elif case == 'uniform':
        temperature.fill(293.15)
    elif case == 'repeated':
        edges[0] = [[1, 1], [1, 3]]
    elif case == 'fractional':
        coordinate = [0.13, 0.7]
    elif case in ('mixed', 'tail'):
        failed = rng.random(shape) < 0.25
        active = rng.random(shape) > 0.125
        step[::5] = 0
        active[-1], failed[-1] = True, False
    return dict(temperature=temperature, heat_capacity=capacity, edges=edges, coordinate=coordinate,
                length=length, resistance=resistance, dt=step, active=active, failed=failed)


def _compiled(inputs, tmp_path):
    from neuron_sim.cloth.seams.cloth_seam_heat import kernel

    compile_trn2 = compiled.namespace()['compile_trn2']
    nenv, nodes = inputs['temperature'].shape
    edges, coordinate = inputs['edges'], inputs['coordinate']
    program = kernel.build(nodes=nodes, edges=edges, coordinate=coordinate)
    data = SimpleNamespace(nenv=nenv, **inputs)
    for name in ('length', 'resistance', 'active', 'failed'):
        setattr(data, name, np.broadcast_to(inputs[name], (nenv, len(edges))))
    chunks = []
    for batch, args in enumerate(program.batches(data)):
        folder = tmp_path / str(batch)
        folder.mkdir()
        neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert len(outputs) == 5
        chunks.append(outputs)
    assert len(chunks) == (nenv + 127) // 128
    tails = [(len(edges), 2)] * 3 + [(nodes,)] * 2
    return kernel.ClothSeamHeat(*(np.concatenate(parts).reshape(-1, *tail)[:nenv]
                                  for parts, tail in zip(zip(*chunks, strict=True), tails, strict=True)))


def _kernel_check(actual, inputs):
    expected = numpy_ref(**inputs)
    edges = inputs['edges']
    fraction = np.broadcast_to(np.asarray(inputs['coordinate'], np.float32), edges.shape[:2])
    weights = np.stack((1 - fraction, fraction), axis=-1)
    scale = np.zeros_like(expected.node_heat, dtype=float)
    np.add.at(scale, (slice(None), edges), abs(expected.point_heat.astype(float)[..., None]) * weights)
    for name, value, reference in zip(expected._fields, actual, expected, strict=True):
        assert value.shape == reference.shape and value.dtype == np.float32
        assert np.isfinite(value).all()
        magnitude = scale if name == 'node_heat' else abs(reference.astype(float))
        ratio = abs(value.astype(float) - reference) / (16 * np.finfo(np.float32).eps * (1 + magnitude))
        assert ratio.max() <= 1, name
    for value, reference in ((actual.point_power, expected.point_power), (actual.point_heat, expected.point_heat)):
        np.testing.assert_array_equal(value[..., 0], -value[..., 1])
        np.testing.assert_array_equal(value[reference == 0], 0)
    np.testing.assert_array_equal(actual.node_heat[scale == 0], 0)
    np.testing.assert_array_equal(actual.temperature[scale == 0], inputs['temperature'][scale == 0])
    if len(edges) == 1:
        np.testing.assert_array_equal(actual.point_temperature, expected.point_temperature)
        if inputs['dt'][0] > 0:
            assert actual.point_heat[0, 0, 0] != 0


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_nki(case):
    from neuron_sim.cloth.seams.cloth_seam_heat import kernel
    from tests.support.kernel_contract_checks import simulator_only

    inputs = _case(case)
    with simulator_only():
        actual = kernel.cloth_seam_heat(**inputs)
    _kernel_check(actual, inputs)


@pytest.mark.simulator
def test_nki_resident():
    from neuron_sim.cloth.seams.cloth_seam_heat import kernel
    from tests.support.kernel_contract_checks import simulator_only

    topology = kernel._topology(6, EDGES, COORD)
    context = kernel.Context(2)
    inputs = [context.temp(rows, 1) for rows in (6, 6, 4, 4, 1, 4, 4)]
    live = context.live
    outputs = kernel.emit(context, topology, *inputs)
    assert [tile.shape for tile in outputs] == [(4, 2)] * 3 + [(6, 1)] * 2
    assert context.instructions['DMA'] == 0
    for tile in outputs:
        context.release(tile)
    assert context.live == live and not any(tile.slot in context.free for tile in inputs)
    inputs = _case('tail')
    with simulator_only():
        actual = kernel.cloth_seam_heat(**inputs, G=2)
    _kernel_check(actual, inputs)


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_trn2(case, tmp_path):
    inputs = _case(case)
    _kernel_check(_compiled(inputs, tmp_path), inputs)
