"""Compare both NKI execution paths with the reference on the same raw states."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.cloth.thermal.cloth_moisture_enthalpy.reference import cloth_moisture_enthalpy
from neuron_sim.cloth.thermal.cloth_moisture_enthalpy.reference import cloth_moisture_enthalpy as numpy_ref
from tests.support import compiled


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


@pytest.mark.parametrize('reverse', [False, True])
def test_donor_temperature(dtype, reverse):
    edges = [[1, 0]] if reverse else [[0, 1]]
    water = np.array([[2, 0]], dtype)
    temperature = np.array([[40, 8]], dtype)
    result = cloth_moisture_enthalpy(edges, water, temperature, [2, 1], [8, 4], 4, 2, 0.5)
    sign = -1 if reverse else 1
    np.testing.assert_array_equal(result.edge_mass, [[sign]])
    np.testing.assert_array_equal(result.edge_enthalpy, [[160 * sign]])
    np.testing.assert_array_equal(result.water_mass, [[1, 1]])
    np.testing.assert_array_equal(result.wet_mass, [[3, 2]])
    np.testing.assert_array_equal(result.heat_capacity, [[12, 8]])
    np.testing.assert_array_equal(result.temperature, [[40, 24]])
    np.testing.assert_array_equal(result.water_before, [2])
    np.testing.assert_array_equal(result.water_after, [2])
    np.testing.assert_array_equal(result.heat_before, [672])
    np.testing.assert_array_equal(result.heat_after, [672])
    np.testing.assert_array_equal(water, [[2, 0]])
    np.testing.assert_array_equal(temperature, [[40, 8]])


@pytest.mark.parametrize('isothermal', [True, False])
def test_shared_supply(dtype, isothermal):
    water = np.array([[4, 0, 0, 0]], dtype)
    temperature = np.array([[16, 8, 0, 32]], dtype)
    if isothermal:
        temperature.fill(16)
    result = cloth_moisture_enthalpy([[0, 1], [2, 0], [0, 3]], water, temperature, 1, [0, 2, 6, 0],
                                     2, [1, 3, 8], 1, active=[True, True, False])
    np.testing.assert_array_equal(result.edge_mass, [[1, -3, 0]])
    np.testing.assert_array_equal(result.edge_enthalpy, [[32, -96, 0]])
    np.testing.assert_array_equal(result.water_mass, [[0, 1, 3, 0]])
    np.testing.assert_array_equal(result.temperature, temperature if isothermal else [[16, 12, 8, 32]])
    np.testing.assert_array_equal(result.heat_before, result.heat_after)
    np.testing.assert_array_equal(result.water_before, result.water_after)


def test_no_same_step_relay(dtype):
    water = np.array([[3, 1, 0]], dtype)
    temperature = np.array([[32, 8, 0]], dtype)
    result = cloth_moisture_enthalpy([[0, 1], [1, 2]], water, temperature, 1, 2, 2, [0.5, 4], 1)
    np.testing.assert_array_equal(result.edge_mass, [[1, 1]])
    np.testing.assert_array_equal(result.edge_enthalpy, [[64, 16]])
    np.testing.assert_array_equal(result.water_mass, [[2, 1, 1]])
    np.testing.assert_array_equal(result.temperature, [[32, 20, 4]])


@pytest.mark.parametrize('case', ['dry', 'equal_ratio', 'disabled', 'zero_rate', 'zero_step', 'empty'])
def test_no_exchange(dtype, case):
    water = np.array([[2, 1]], dtype)
    temperature = np.array([[3.1, 47.3]], dtype)
    edges = np.empty((0, 2), int) if case == 'empty' else [[0, 1]]
    if case == 'dry':
        water.fill(0)
    rate = {'disabled': np.nan, 'zero_rate': 0}.get(case, 1)
    with np.errstate(all='raise'):
        result = cloth_moisture_enthalpy(edges, water, temperature, [2, 1] if case == 'equal_ratio' else 1,
                                         0, 4, rate, 0 if case == 'zero_step' else 1, active=case != 'disabled')
    assert result.edge_mass.shape == result.edge_enthalpy.shape == (1, len(edges))
    np.testing.assert_array_equal(result.edge_mass, 0)
    np.testing.assert_array_equal(result.edge_enthalpy, 0)
    np.testing.assert_array_equal(result.water_mass, water)
    np.testing.assert_array_equal(result.temperature, temperature)


def edge_loop(edges, water, temperature, dry, capacity, specific, rate, step, active):
    initial_heat = (capacity + water * specific) * temperature
    mass = np.zeros(len(edges))
    enthalpy = np.zeros(len(edges))
    heat_scale = np.zeros(len(edges))
    requests = [[] for _ in water]
    for index, (first, second) in enumerate(edges):
        if not active[index]:
            continue
        difference = water[first] / dry[first] - water[second] / dry[second]
        source = first if difference > 0 else second
        requests[source].append((index, difference * rate[index] * step))
    for source, group in enumerate(requests):
        total = sum(abs(amount) for _, amount in group)
        fraction = 1 if total <= water[source] else water[source] / total
        for index, amount in group:
            mass[index] = amount * fraction
            enthalpy[index] = mass[index] * specific * temperature[source]
            coefficient = step * rate[index] * fraction * specific * temperature[source]
            heat_scale[index] = abs(coefficient) * sum(water[edges[index]] / dry[edges[index]])
    updated = water.copy()
    heat = initial_heat.copy()
    for index, (first, second) in enumerate(edges):
        updated[first] -= mass[index]
        updated[second] += mass[index]
        heat[first] -= enthalpy[index]
        heat[second] += enthalpy[index]
    new_capacity = capacity + specific * updated
    outputs = (mass, enthalpy, updated, dry + updated, new_capacity, heat / new_capacity,
               water.sum(), updated.sum(), initial_heat.sum(), heat.sum())
    return outputs, heat_scale


def check(actual, expected, scale=None):
    assert actual.shape == expected.shape
    error = abs(actual.astype(np.float64) - expected)
    bound = 16 * np.finfo(actual.dtype).eps * (1 + (abs(expected) if scale is None else scale))
    assert np.all(error <= bound), np.max(error / bound)
    return np.max(error / bound)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_network(dtype, nenv):
    rng = np.random.default_rng(4501)
    edges = np.array([[0, 1], [2, 0], [0, 3], [1, 2], [4, 2], [3, 4], [1, 0], [2, 2]])
    nodes = (nenv, 6)
    links = (nenv, len(edges))
    water = rng.uniform(0, 2, nodes).astype(dtype)
    temperature = rng.uniform(5, 50, nodes).astype(dtype)
    dry = rng.uniform(0.5, 2, nodes).astype(dtype)
    capacity = rng.uniform(4, 12, nodes).astype(dtype)
    specific = rng.uniform(1, 4, nenv).astype(dtype)
    rate = rng.uniform(0, 2, links).astype(dtype)
    step = rng.uniform(0.1, 1, nenv).astype(dtype)
    active = rng.random(links) > 0.2
    fields = (water, temperature, dry, capacity, specific, rate, step)
    environments = zip(*(field.astype(np.float64) for field in fields), active, strict=True)
    rows, heat_scales = zip(*(edge_loop(edges, *values) for values in environments), strict=True)
    result = cloth_moisture_enthalpy(edges, *fields, active=active)
    assert all(value.dtype == dtype for value in result)
    assert np.all(result.water_mass >= 0)
    np.testing.assert_array_equal(result.temperature[:, -1], temperature[:, -1])
    np.testing.assert_array_equal(result.edge_mass[~active], 0)
    np.testing.assert_array_equal(result.edge_enthalpy[~active], 0)
    ratios = []
    for name, expected in zip(result._fields, zip(*rows, strict=True), strict=True):
        scale = np.asarray(heat_scales) if name == 'edge_enthalpy' and dtype == np.float32 else None
        ratios.append(check(getattr(result, name), np.asarray(expected), scale))
    first, second = edges.T
    donor_temperature = np.where(result.edge_mass >= 0, temperature[:, first], temperature[:, second])
    carried = result.edge_mass.astype(np.float64) * specific[:, None] * donor_temperature
    ratios.append(check(result.edge_enthalpy, carried))
    ratios.append(check(result.water_mass.sum(axis=1), water.astype(np.float64).sum(axis=1)))
    final_heat = (result.heat_capacity * result.temperature).sum(axis=1)
    ratios.append(check(final_heat, np.array([row[-2] for row in rows])))


def _case(case):
    if case == 'reverse':
        return [[1, 0]], [[2, 0]], [[40, 8]], [2, 1], [8, 4], 4, 2, 0.5, True
    if case == 'shared':
        return ([[0, 1], [2, 0], [0, 3]], [[4, 0, 0, 0]], [[16, 8, 0, 32]], 1, [0, 2, 6, 0],
                2, [1, 3, np.nan], 1, [True, True, False])
    if case == 'relay':
        return [[0, 1], [1, 2]], [[3, 1, 0]], [[32, 8, 0]], 1, 2, 2, [0.5, 4], 1, True
    if case == 'dry':
        return [[0, 1]], [[0, 0]], [[-3, 12]], 1, 0, 4180, 1, 1, True
    if case == 'disabled':
        return [[0, 1], [1, 2]], [[3, 0, 1]], [[40, 7, 22]], 1, 0, 4, [np.inf, 0], 1, [False, True]
    if case == 'empty':
        return np.empty((0, 2), int), [[1, 0]], [[25, 11]], 2, 0, 4, 1, 1, True
    rng = np.random.default_rng(145)
    edges = [[0, 1], [2, 0], [0, 3], [1, 2], [4, 2], [3, 4], [1, 0], [2, 2]]
    nodes, links = (case, 6), (case, len(edges))
    return (edges, rng.uniform(0, 2, nodes), rng.uniform(5, 50, nodes), rng.uniform(0.5, 2, nodes),
            rng.uniform(4, 12, nodes), rng.uniform(1, 4, case), rng.uniform(0, 2, links), rng.uniform(0.1, 1, case),
            rng.random(links) > 0.2)


def _compiled(folder, edges, water, temp, dry, base, specific, rate, step, mask):
    from neuron_sim.cloth.thermal.cloth_moisture_enthalpy import kernel

    L2 = compiled.namespace()
    nenv, nnode = water.shape
    program = kernel.build(edges=edges, nnode=nnode)
    assert program.reads == ('water_mass', 'temperature', 'dry_mass', 'dry_heat_capacity', 'water_specific_heat',
                             'conductance', 'dt', 'active')
    if not len(edges):
        rate, mask = 0, False
    values = water, temp, dry, base, specific, rate, step, mask
    links = (nenv, max(1, len(edges)))
    shapes = (water.shape,) * 4 + ((nenv,), links, (nenv,), links)
    fields = {name: np.broadcast_to(value, shape)
              for name, value, shape in zip(program.reads, values, shapes, strict=True)}
    batches = []
    for batch, args in enumerate(program.batches(SimpleNamespace(nenv=nenv, **fields))):
        directory = folder / str(batch)
        directory.mkdir()
        neff, output = L2['compile_trn2'](program.function, *args, artifacts_dir=str(directory), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        batches.append(output)
    results = []
    for index, parts in enumerate(zip(*batches, strict=True)):
        field = np.concatenate(parts)[:nenv, 0, :, 0]
        if index < 2:
            field = field[:, :len(edges)]
        elif index >= 6:
            field = field[:, 0]
        results.append(field)
    return kernel.ClothMoistureEnthalpy(*results)


def _check(name, result, reference, scale=None):
    assert result.dtype == np.float32 and result.shape == reference.shape
    assert np.isfinite(result).all()
    error = abs(result.astype(np.float64) - reference)
    bound = 16 * np.finfo(np.float32).eps * (1 + (abs(reference.astype(np.float64)) if scale is None else scale))
    ratio = np.max(error / bound, initial=0.)
    assert ratio <= 1, (name, ratio)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case', ['reverse', 'shared', 'relay', 'dry', 'disabled', 'empty', 7, 129])
def test_transport(level, case, tmp_path):
    from neuron_sim.cloth.thermal.cloth_moisture_enthalpy import kernel
    from tests.support.kernel_contract_checks import simulator_only

    edges, water, temp, *materials, mask = _case(case)
    water, temp = np.asarray(water, np.float32), np.asarray(temp, np.float32)
    args = edges, water, temp, *materials
    expected = numpy_ref(*args, active=mask)
    if level == 'nki':
        with simulator_only():
            actual = kernel.cloth_moisture_enthalpy(*args, active=mask)
    else:
        actual = _compiled(tmp_path, *args, mask)
    assert actual._fields == expected._fields
    first, second = np.asarray(edges).T
    dry, _, specific, rate, step = (np.asarray(value, np.float32) for value in materials)
    moisture = water / dry
    coefficient = step[..., None] * np.where(mask, rate, 0)
    request = coefficient * (moisture[:, first] - moisture[:, second])
    fraction = np.divide(expected.edge_mass, request, out=np.zeros_like(request), where=request != 0)
    source = np.where(request >= 0, temp[:, first], temp[:, second])
    factor = coefficient.astype(np.float64) * fraction * specific[..., None] * source
    scale = abs(factor * moisture[:, first]) + abs(factor * moisture[:, second])
    for name, result, reference in zip(expected._fields, actual, expected, strict=True):
        _check(name, result, reference, scale if name == 'edge_enthalpy' else None)
    _check('carried', actual.edge_enthalpy, actual.edge_mass.astype(np.float64) * specific[..., None] * source)
    incoming = np.zeros_like(water)
    np.add.at(incoming, (np.arange(len(water))[:, None], np.where(expected.edge_mass > 0, second, first)),
              abs(expected.edge_mass))
    np.testing.assert_array_equal(actual.temperature[incoming == 0].view('u4'), temp[incoming == 0].view('u4'))
    np.testing.assert_array_equal(actual.edge_mass[expected.edge_mass == 0], 0)
    np.testing.assert_array_equal(actual.edge_enthalpy[expected.edge_mass == 0], 0)
    if case in ('dry', 'disabled', 'empty'):
        np.testing.assert_array_equal(actual.water_mass.view('u4'), water.view('u4'))
    assert (actual.water_mass >= 0).all()
    if case == 'reverse':
        np.testing.assert_array_equal(actual.edge_enthalpy, [[-160]])
    if case == 'shared':
        np.testing.assert_array_equal(actual.water_mass, [[0, 1, 3, 0]])


@pytest.mark.simulator
def test_inline():
    from neuron_sim.cloth.thermal.cloth_moisture_enthalpy import kernel
    from neuron_sim.runtime.conv import Context

    cx = Context(2)
    inputs = [cx.temp(size, 1) for size in (3, 3, 3, 3, 1, 2, 1, 2)]
    live = cx.live
    for output in kernel.emit(cx, ((0, 1), (2, 0)), *inputs):
        cx.release(output)
    assert cx.live == live and cx.instructions['DMA'] == 0
    assert not cx.free.intersection(tile.slot for tile in inputs)
