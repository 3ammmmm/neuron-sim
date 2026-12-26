"""Independent piecewise quadrature and energy checks for arc contacts.

Identical float32 checks on NKI and the trn2 compiler simulator.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.coupling.deformable.cable_pbd_heat.reference import Nodes, run
from neuron_sim.coupling.deformable.cable_pbd_heat import reference as numpy_ref


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _reference_case(dtype, count=1):
    def batch(values, kind=dtype):
        return np.repeat(np.array([values], kind), count, axis=0)

    def nodes(temp, capacity):
        return Nodes(batch(temp), batch(capacity), np.zeros((count, len(temp)), bool))

    return dict(position=batch([[2, 0, 0], [2, 3, 4], [0, 0, 0], [2, 3, 0]]),
                edges=np.array([[2, 0], [0, 3], [3, 1]]),
                cable=nodes([8, 4, 12, 6], [3, 2, 5, 4]), pbd=nodes([1, 15, 3, 2], [6, 7, 3, 2]),
                faces=np.array([[2, 3, 0], [1, 2, 3], [0, 1, 2]]),
                intervals=batch([[.5, 4], [8, 1], [5, 10]]),
                weights=batch([[.25, .625, .125], [1, 0, 0], [.5, 0, .5]]),
                resistance=batch([2, 4, 3]), dt=np.full(count, .125, dtype),
                edge_valid=batch([True] * 3, bool), contact_valid=batch([True] * 3, bool))


def _reference(position, edges, cable, pbd, faces, intervals, weights, resistance, dt, edge_valid, contact_valid):
    """Split at contact boundaries and integrate the two shape functions by trapezoids."""
    shape = (len(position), len(faces))
    coverage = np.zeros((*shape, len(edges)))
    basis = np.zeros((*coverage.shape, 2))
    length, wire, point, transfer = np.zeros((4, *shape))
    wire_heat = np.zeros_like(cable.temperature, dtype=float)
    point_heat = np.zeros_like(pbd.temperature, dtype=float)
    for env, coords in enumerate(position.astype(float)):
        for row, face in enumerate(faces):
            if not contact_valid[env, row]:
                continue
            low, high = sorted(map(float, intervals[env, row]))
            offset = 0.
            for seg, (start, end) in enumerate(edges):
                span = math.dist(coords[start], coords[end])
                origin = offset
                offset += span
                if not edge_valid[env, seg] or span == 0:
                    continue
                cuts = [origin, *(cut for cut in (low, high) if origin < cut < offset), offset]
                for first, last in zip(cuts[:-1], cuts[1:], strict=True):
                    if first < low or last > high:
                        continue
                    width = last - first
                    coverage[env, row, seg] += width
                    length[env, row] += width
                    for sample in (first, last):
                        slope = (sample - origin) / span
                        basis[env, row, seg] += np.array([1 - slope, slope]) * (width / 2)
                        temp = (1 - slope) * float(cable.temperature[env, start])
                        temp += slope * float(cable.temperature[env, end])
                        wire[env, row] += temp * (width / 2)
            total = length[env, row]
            if total == 0:
                continue
            basis[env, row] /= total
            wire[env, row] /= total
            bary = weights[env, row].astype(float)
            point[env, row] = bary @ pbd.temperature[env, face].astype(float)
            power = (wire[env, row] - point[env, row]) / (float(resistance[env, row]) / total)
            amount = transfer[env, row] = float(dt[env]) * power
            for node, share in zip(edges.flat, basis[env, row].flat, strict=True):
                wire_heat[env, node] -= amount * share
            for node, share in zip(face, bary, strict=True):
                point_heat[env, node] += amount * share

    def settle(nodes, heat):
        reaction = np.where(nodes.fixed, -heat, 0)
        final = nodes.temperature.astype(float)
        final[~nodes.fixed] += heat[~nodes.fixed] / nodes.capacity[~nodes.fixed]
        return final, heat, reaction

    return coverage, length, basis, wire, point, transfer, settle(cable, wire_heat), settle(pbd, point_heat)


def _reference_check(actual, expected, dtype):
    assert actual.dtype == dtype and actual.shape == expected.shape
    ratio = abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * (1 + abs(expected)))
    assert ratio.max(initial=0) <= 1
    np.testing.assert_array_equal(actual[expected == 0], 0)


def _verify(data):
    expected = _reference(**data)
    result = run(**data)
    dtype = data['position'].dtype
    for actual, target in zip(result[:6], expected[:6], strict=True):
        _reference_check(actual, target, dtype)
    for name, side, reference in zip(('cable', 'pbd'), result[-2:], expected[-2:], strict=True):
        nodes = data[name]
        for actual, target in zip(side, reference, strict=True):
            _reference_check(actual, target, dtype)
        unchanged = nodes.fixed | (reference[1] == 0)
        assert side.temperature[unchanged].tobytes() == nodes.temperature[unchanged].tobytes()
        np.testing.assert_array_equal(side.fixed_heat[nodes.fixed], -side.heat[nodes.fixed])
    balance = sum(side.heat.sum(axis=1, dtype=float) for side in result[-2:])
    scale = sum(abs(side[1]).sum(axis=1) for side in expected[-2:])
    assert np.all(abs(balance) <= 16 * np.finfo(dtype).eps * (1 + scale))
    return result


@pytest.mark.parametrize('bounds, length, sample', [
    ((0, 2), 2, 10), ((0, 1), 1, 11), ((2, 1), 1, 9), ((1, 3.5), 2.5, 8.1),
    ((-3, 1), 1, 11), ((2, 2), 0, 0), ((9, 12), 0, 0), ((-4, -1), 0, 0),
])
def test_arc(dtype, bounds, length, sample):
    data = _reference_case(dtype)
    data['intervals'][0, 0] = bounds
    data['contact_valid'][:, 1:] = False
    result = _verify(data)
    assert result.length[0, 0] == length
    _reference_check(result.cable_temperature[:, 0], np.array([sample]), dtype)
    if bounds == (0, 1):
        np.testing.assert_array_equal(result.endpoint_weights[0, 0, 0], [.75, .25])


@pytest.mark.parametrize('fixed', ['none', 'cable', 'pbd', 'both', 'partial'])
def test_shared_boundaries(dtype, fixed):
    data = _reference_case(dtype)
    for name in ('cable', 'pbd'):
        nodes = data[name]
        nodes.fixed[:] = fixed in (name, 'both')
        if fixed == 'partial':
            nodes.fixed[:, ::2] = True
        nodes.capacity[nodes.fixed] = 0
    result = _verify(data)
    assert result.heat[0, 0] > 0 > result.heat[0, 1]
    assert result.cable.heat[0, 0] != 0 and result.pbd.heat[0, 2] != 0


def test_reverse_path(dtype):
    data = _reference_case(dtype)
    original = _verify(data)
    data['edges'] = data['edges'][::-1, ::-1]
    data['intervals'] = 9 - data['intervals']
    reverse = _verify(data)
    _reference_check(reverse.cable.heat, original.cable.heat.astype(float), dtype)


def test_reservoir_balance(dtype):
    data = _reference_case(dtype)
    data['contact_valid'][:, 1:] = False
    data['intervals'][0, 0] = [0, 1]
    data['weights'][0, 0] = [.25, .75, 0]
    for name in ('cable', 'pbd'):
        data[name].fixed[0, 2] = True
        data[name].capacity[:] = 2
        data[name].temperature.flags.writeable = False
    result = _verify(data)
    amount = (11 - 2.25) / 16
    np.testing.assert_array_equal(result.cable.heat[0], [-amount / 4, 0, -3 * amount / 4, 0])
    np.testing.assert_array_equal(result.pbd.heat[0], [0, 0, amount / 4, 3 * amount / 4])
    stored = sum(((side.temperature - data[name].temperature) * data[name].capacity).sum()
                 for name, side in [('cable', result.cable), ('pbd', result.pbd)])
    assert stored == result.cable.fixed_heat.sum() + result.pbd.fixed_heat.sum() == amount / 2


def test_inactive_gap(dtype):
    data = _reference_case(dtype)
    data['edge_valid'][0, 1] = False
    data['contact_valid'][0, 0] = False
    for key in ('weights', 'resistance', 'intervals'):
        data[key][0, 0] = np.nan
    result = _verify(data)
    np.testing.assert_array_equal(result.coverage[0, 1], [1, 0, 3])
    data['edge_valid'][:] = False
    _verify(data)


@pytest.mark.parametrize('mode', ['collapsed', 'equilibrium', 'zero_dt', 'empty', 'no_edges'])
def test_no_transfer(dtype, mode):
    data = _reference_case(dtype)
    if mode == 'collapsed':
        data['position'][:] = 1
    elif mode == 'equilibrium':
        data['cable'].temperature[:] = data['pbd'].temperature[:] = 8
    elif mode == 'zero_dt':
        data['dt'][:] = 0
    elif mode == 'no_edges':
        data['edges'] = data['edges'][:0]
        data['edge_valid'] = data['edge_valid'][:, :0]
    else:
        data['faces'] = data['faces'][:0]
        for key in ('weights', 'intervals', 'resistance', 'contact_valid'):
            data[key] = data[key][:, :0]
    result = _verify(data)
    np.testing.assert_array_equal(result.heat, 0)


@pytest.mark.parametrize('count', [7, 129])
def test_deformation_and_isolation(dtype, count):
    data = _reference_case(dtype, count)
    rng = np.random.default_rng(5401)
    data['edge_valid'][:] = rng.random((count, 3)) > .2
    data['contact_valid'][:] = rng.random((count, 3)) > .15
    data['dt'][:] = rng.uniform(.01, .1, count)
    data['resistance'][:] = rng.uniform(1, 5, (count, 3))
    for name in ('cable', 'pbd'):
        data[name].temperature[:] += rng.uniform(-1, 1, (count, 4)).astype(dtype)
        data[name].fixed[:] = rng.random((count, 4)) < .25
    data['edge_valid'][-1] = data['contact_valid'][-1] = True
    for step in range(4):
        data['position'][:, 1, 0] += rng.uniform(-1, 1, count).astype(dtype)
        data['position'][:, 0, 0] += dtype(.25)
        result = _verify(data)
        assert result.coverage[-1, 0, 0] == 1.75 + .25 * step
        for name, side in zip(('cable', 'pbd'), result[-2:], strict=True):
            data[name] = data[name]._replace(temperature=side.temperature)
    before = _verify(data)
    data['pbd'].temperature[-1] += 2
    after = _verify(data)
    assert not np.array_equal(after.heat[-1], before.heat[-1])
    for old, new in zip((*before[:6], *before.cable, *before.pbd), (*after[:6], *after.cable, *after.pbd), strict=True):
        np.testing.assert_array_equal(old[:-1], new[:-1])


@pytest.mark.parametrize('field', ['weights', 'resistance', 'capacity', 'dt'])
def test_invalid(dtype, field):
    data = _reference_case(dtype)
    if field == 'capacity':
        data['cable'].capacity[0, 0] = 0
    else:
        data[field].flat[0] = -1
    with pytest.raises(ValueError):
        run(**data)


def _kernel_case(mode, count):
    def batch(values):
        return np.repeat(np.array([values], np.float32), count, axis=0)

    def nodes(values):
        temp = batch(values)
        return numpy_ref.Nodes(temp, np.full_like(temp, 3), np.zeros_like(temp, bool))

    cable = nodes([9, 2, 14, 6])
    pbd = nodes([1, 11, 3, 4, 7])
    position = batch([[2, 0, 0], [2, 3, 4], [0, 0, 0], [2, 3, 0]])
    edges = np.array([[2, 0], [0, 3], [3, 1]])
    faces = np.array([[2, 3, 0], [1, 2, 3], [0, 1, 2]])
    intervals = batch([[.25, 4], [8, 1], [4, 11]])
    weights = batch([[.25, .625, .125], [1, 0, 0], [.5, 0, .5]])
    resistance = batch([2, 4, 3])
    dt = np.full(count, .125, np.float32)
    edge_valid = np.ones((count, len(edges)), bool)
    contact_valid = np.ones((count, len(faces)), bool)
    if mode == 'reverse':
        edges = edges[::-1, ::-1]
        intervals = 9 - intervals
    elif mode == 'inactive':
        edge_valid[:, 1] = False
        contact_valid[:, 1] = False
        intervals[:, 1] = weights[:, 1] = resistance[:, 1] = np.nan
        intervals[:, 2] = [2, 5]
    elif mode == 'fixed':
        for side in (cable, pbd):
            side.fixed[:, 2] = True
            side.capacity[:, 2] = 0
        edges, faces = edges[:1], faces[:1]
        intervals, weights, resistance = batch([[0, 1]]), weights[:, :1], resistance[:, :1]
        edge_valid, contact_valid = edge_valid[:, :1], contact_valid[:, :1]
    elif mode == 'collapsed':
        position[:, 3] = position[:, 0]
        intervals[:, 1:] = [[-3, 0], [12, 19]]
    elif mode == 'shared':
        faces[1] = [2, 3, 2]
        weights[:, 1] = [.25, .25, .5]
        intervals[:, 2] = [0, 9]
    elif mode in ('tail', 'deform'):
        rng = np.random.default_rng(154)
        for side in (cable, pbd):
            side.temperature[:] += rng.uniform(-1, 1, side.temperature.shape).astype(np.float32)
            side.fixed[:] = rng.random(side.fixed.shape) < .2
            side.capacity[:] = rng.uniform(2, 5, side.capacity.shape)
        edge_valid[:-1] = rng.random(edge_valid[:-1].shape) > .2
        contact_valid[:-1] = rng.random(contact_valid[:-1].shape) > .15
        intervals[:, 0, 0] = rng.uniform(.1, .8, count)
        resistance[:] = rng.uniform(1, 5, resistance.shape)
        dt[:] = rng.uniform(.01, .1, count)
        dt[0] = 0
        position[:, 1, 0] += rng.uniform(-1, 1, count).astype(np.float32)
    return dict(position=position, edges=edges, cable=cable, pbd=pbd, faces=faces, intervals=intervals,
                weights=weights, resistance=resistance, dt=dt, edge_valid=edge_valid, contact_valid=contact_valid)


def _compiled(kernel, data, folder):
    from neuron_sim.coupling.deformable.cable_pbd_heat import kernel as device

    from tests.support import compiled

    chunks = []
    for index, args in enumerate(kernel.batches(data)):
        artifacts = folder / str(index)
        artifacts.mkdir(parents=True)
        neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        for output, name in zip(outputs, kernel.writes, strict=True):
            assert output.dtype == np.float32 and output.shape[:2] == (128, kernel.G)
            assert output[0, 0].size == getattr(data, name)[0].size
        chunks.append(outputs)
    fields = {}
    for name, parts in zip(kernel.writes, zip(*chunks, strict=True), strict=True):
        shape = getattr(data, name).shape
        fields[name] = np.concatenate(parts).reshape(-1, *shape[1:])[:data.nenv]
    return device.unpack(data.replace(**fields))


def _kernel_check(actual, expected, inputs):
    from neuron_sim.coupling.deformable.cable_pbd_heat import kernel as device

    peak = 0.
    for name, got, want in zip(device.BINDING.writes, (*actual[:6], *actual.cable, *actual.pbd),
                               (*expected[:6], *expected.cable, *expected.pbd), strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype == np.float32
        ref = want.astype(np.float64)
        ratio = abs(got - ref) / ((1 + abs(ref)) * (16 * np.finfo(np.float32).eps))
        assert ratio.max() <= 1, (name, np.unravel_index(ratio.argmax(), ratio.shape), ratio.max())
        peak = max(peak, ratio.max())
        np.testing.assert_array_equal(got[want == 0], 0)
    for key in ('cable', 'pbd'):
        nodes = inputs[key]
        side = getattr(actual, key)
        unchanged = nodes.fixed | (getattr(expected, key).heat == 0)
        assert side.temperature[unchanged].tobytes() == nodes.temperature[unchanged].tobytes()
        np.testing.assert_array_equal(side.fixed_heat[nodes.fixed], -side.heat[nodes.fixed])


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize(('mode', 'count'), [('cross', 1), ('reverse', 7), ('inactive', 7), ('fixed', 1),
                                             ('collapsed', 1), ('shared', 7), ('deform', 7), ('tail', 129)])
def test_exchange(level, mode, count, tmp_path, monkeypatch):
    from neuron_sim.coupling.deformable.cable_pbd_heat import kernel as device

    inputs = _kernel_case(mode, count)
    reference = inputs.copy()
    if level == 'trn2':
        kernel = device.build(inputs['position'].shape[1], inputs['pbd'].temperature.shape[1],
                              inputs['edges'], inputs['faces'])
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    for step in range(3 if mode == 'deform' else 1):
        if step:
            inputs['position'][:, 0, 0] += .25
            inputs['position'][:, 1, 2] -= .375
            inputs['intervals'][:, 1, 0] -= .5
            inputs['contact_valid'][:, 2] = step == 2
        expected = numpy_ref.run(**reference)
        if level == 'nki':
            actual = device.run(**inputs)
        else:
            actual = _compiled(kernel, device.prepare(**inputs), tmp_path / str(step))
        _kernel_check(actual, expected, inputs)
        if mode == 'fixed':
            bound = 16 * np.finfo(np.float32).eps
            np.testing.assert_allclose(actual.endpoint_weights[0, 0, 0], [.75, .25], rtol=bound, atol=bound)
        if mode == 'tail':
            assert not actual.heat[0].any() and actual.heat[-1].any()
        for key in ('cable', 'pbd'):
            inputs[key] = inputs[key]._replace(temperature=getattr(actual, key).temperature)
            reference[key] = reference[key]._replace(temperature=getattr(expected, key).temperature)


@pytest.mark.simulator
def test_nki_reject_swapped_endpoints(monkeypatch):
    from neuron_sim.coupling.deformable.cable_pbd_heat import kernel as device

    inputs = _kernel_case('cross', 1)
    scatter = device._cable_heat

    def swapped(cx, edges, contacts):
        return scatter(cx, [edge[::-1] for edge in edges], contacts)

    monkeypatch.setattr(device, '_cable_heat', swapped)
    wrong = device.run(**inputs)
    with pytest.raises(AssertionError, match='cable_temp'):
        _kernel_check(wrong, numpy_ref.run(**inputs), inputs)
