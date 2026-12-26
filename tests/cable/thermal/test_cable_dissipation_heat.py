"""Replay independent thermal histories in both NKI simulators."""

import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.cable.thermal.cable_dissipation_heat.reference import run
from neuron_sim.cable.thermal.cable_dissipation_heat.reference import run as reference
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def axial(dtype, *values):
    return np.array([[[value, 0, 0] for value in values]], dtype=dtype)


@pytest.mark.parametrize('speeds,fixed,damping,dt,rate,elastic,power,heat', [
    pytest.param((1, 3), False, 3, 0.5, 2, 8, 12, 6, id='stretch'),
    pytest.param((3, 1), False, 3, 0.5, -2, -8, 12, 6, id='release'),
    pytest.param((3, 3), False, 3, 0.5, 0, 0, 0, 0, id='translation'),
    pytest.param((1, 3), False, 0, 0.5, 2, 8, 0, 0, id='spring-only'),
    pytest.param((7, 2), [True, False], 3, 0.5, 2, 8, 12, 6, id='support'),
    pytest.param((1, 3), True, 3, 0.5, 0, 0, 0, 0, id='clamped'),
    pytest.param((1, 3), False, 3, 0, 2, 8, 12, 0, id='instantaneous'),
])
def test_segment(dtype, speeds, fixed, damping, dt, rate, elastic, power, heat):
    result = run(axial(dtype, 0, 3), axial(dtype, *speeds), [[0, 1]], 2, 4, damping, 0.125,
                 [18, 22], 20, [1, 3], dt, fixed)
    expected = ([rate], [elastic], [power], [heat], [heat / 2, heat / 2],
                [18 + heat / 2, 22 + heat / 6], [2 + heat / 12])
    for actual, values in zip(result, expected, strict=True):
        np.testing.assert_array_equal(actual, np.array([values], dtype=dtype), strict=True)


def test_transverse_and_coincident(dtype):
    velocity = np.array([[[0, 0, 0], [0, 4, -2], [7, 0, 1]]], dtype=dtype)
    result = run(axial(dtype, 1, 3, 3), velocity, [[0, 1], [1, 2]], 1, 4, 3, 0.25, 5, 4, 1, 2)
    for field in result[:5]:
        np.testing.assert_array_equal(field, 0)
    np.testing.assert_array_equal(result.temperature, [[5, 5, 5]])
    np.testing.assert_array_equal(result.reference_length, [[1.25, 1.25]])


def test_shared_node(dtype):
    capacity = np.array([7, 4, 4, 3, 1], dtype=dtype)
    result = run(axial(dtype, 0, 3, 4, -2, 9), axial(dtype, 0, 2, -1, -3, 5),
                 [[0, 1], [0, 2], [3, 0]], [2, 4, 1], [3, 1, 2], [2, 4, 1],
                 [0.25, -0.125, 0], 20, 20, capacity, 2)
    np.testing.assert_array_equal(result.elastic_power, [[6, 0, 6]])
    np.testing.assert_array_equal(result.dissipation_power, [[8, 4, 9]])
    np.testing.assert_array_equal(result.edge_heat, [[16, 8, 18]])
    np.testing.assert_array_equal(result.node_heat, [[21, 8, 4, 9, 0]])
    np.testing.assert_array_equal(result.temperature, [[23, 22, 21, 23, 20]])
    np.testing.assert_array_equal(result.reference_length, [[3.25, 3, 1]])
    assert np.sum(capacity * (result.temperature - 20)) == 42


def test_two_steps(dtype):
    temperature = np.array([[10, 10]], dtype=dtype)
    for length, elastic, updated, ref in [(3, 8, 11, 2.25), (4, 14, 12, 2.5)]:
        result = run(axial(dtype, 0, length), axial(dtype, 0, 2), [[0, 1]], 2, 4, 2, 0.125,
                     temperature, 10, 2, 0.5)
        np.testing.assert_array_equal(temperature, [[updated - 1, updated - 1]])
        np.testing.assert_array_equal(result.elastic_power, [[elastic]])
        np.testing.assert_array_equal(result.temperature, [[updated, updated]])
        np.testing.assert_array_equal(result.reference_length, [[ref]])
        temperature = result.temperature


def check(actual, expected, dtype):
    assert actual.dtype == dtype and actual.shape == expected.shape
    bound = 16 * np.finfo(dtype).eps * (np.abs(expected) + 1)
    ratio = np.max(np.abs(actual.astype(np.float64) - expected) / bound)
    assert ratio <= 1


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_spatial_batch(dtype, nenv):
    rng = np.random.default_rng(3907)
    edges = np.array([[2, 0], [1, 2], [2, 3], [4, 1]])
    position = rng.uniform(-1, 1, (nenv, 5, 3)).astype(dtype)
    velocity = rng.uniform(-0.5, 0.5, position.shape).astype(dtype)
    fixed = rng.random((nenv, 5)) < 0.2
    temperature = rng.uniform(1, 3, (nenv, 5)).astype(dtype)
    baseline = np.array([1, 1.5, 2, 2.5, 3], dtype=dtype)
    capacity = rng.uniform(1, 4, (nenv, 5)).astype(dtype)
    dt = rng.uniform(0.1, 0.5, (nenv, 1)).astype(dtype)
    rest, stiffness, damping, expansion = np.array([
        [1, 0.5, 1.25, 0.75], [1, 2, 0, 1.5], [2, 1, 0.5, 0], [0.125, -0.0625, 0, 0.25],
    ], dtype=dtype)
    expected = np.empty((5, nenv, len(edges)))
    rates, elastic, power, heat, reference = expected
    node_heat = np.zeros((nenv, 5))
    updated = temperature.astype(float)
    for env in range(nenv):
        points = position[env].astype(float)
        speeds = velocity[env].astype(float)
        speeds[fixed[env]] = 0
        for edge, (start, end) in enumerate(edges):
            length = math.dist(points[start], points[end])
            relative = speeds[end] - speeds[start]
            rate = float(relative @ (points[end] - points[start])) / length
            rates[env, edge] = rate
            offsets = updated[env, [start, end]] - baseline[[start, end]]
            initial = float(rest[edge]) * (1 + float(expansion[edge]) * offsets.mean())
            elastic[env, edge] = float(stiffness[edge]) * (length - initial) * rate
            power[env, edge] = float(damping[edge]) * rate**2
            heat[env, edge] = power[env, edge] * float(dt[env, 0])
            for node in (start, end):
                node_heat[env, node] += heat[env, edge] / 2
        updated[env] += node_heat[env] / capacity[env]
        for edge, nodes in enumerate(edges):
            change = (updated[env, nodes] - baseline[nodes]).mean()
            reference[env, edge] = float(rest[edge]) * (1 + float(expansion[edge]) * change)

    result = run(position, velocity, edges, rest, stiffness, damping, expansion,
                 temperature, baseline, capacity, dt, fixed)
    for actual, target in zip(result, (rates, elastic, power, heat, node_heat, updated, reference), strict=True):
        check(actual, target, dtype)
    check(result.node_heat.sum(axis=1), heat.sum(axis=1), dtype)
    np.testing.assert_array_equal(result.temperature[node_heat == 0], temperature[node_heat == 0])
    assert np.all(result.dissipation_power >= 0)


@pytest.mark.parametrize('field,value', [('heat_capacity', 0), ('damping', -1), ('dt', -1),
                                         ('temperature', np.nan), ('expansion', -2)])
def test_invalid_thermal_step(dtype, field, value):
    params = dict(heat_capacity=1, damping=1, dt=1, temperature=0, expansion=0)
    params[field] = value
    with pytest.raises(ValueError):
        run(axial(dtype, 0, 1), axial(dtype, 0, 1), [[0, 1]], 1, 1, reference_temperature=0, **params)


def _frame(case, nenv):
    if case in ('shared', 'duplicates', 'spatial', 'history'):
        rng = np.random.default_rng(139)
        edges = [[2, 0], [1, 2], [2, 3], [4, 1]]
        if case == 'duplicates':
            edges = [[0, 1], [0, 1], [1, 0], [1, 1]]

        def sample(low, high, *shape):
            return rng.uniform(low, high, (nenv, *shape)).astype(np.float32)

        return dict(position=sample(-1, 1, 5, 3), velocity=sample(-0.5, 0.5, 5, 3), edges=edges,
                    rest_length=sample(0.5, 1.5, 4), stiffness=sample(0.5, 2, 4), damping=sample(1, 3, 4),
                    expansion=[0.125, -0.0625, 0, 0.25], temperature=sample(1, 3, 5),
                    reference_temperature=[1, 1.5, 2, 2.5, 3], heat_capacity=sample(1, 4, 5),
                    dt=sample(0.1, 0.5, 1), fixed=sample(0, 1, 5) < 0.2)

    position = np.array([[[0, 0, 0], [3, 0, 0]]], np.float32)
    velocity = np.array([[[1, 0, 0], [3, 0, 0]]], np.float32)
    frame = dict(position=position, velocity=velocity, edges=[[0, 1]], rest_length=2, stiffness=4,
                 damping=3, expansion=0.125, temperature=[18, 22], reference_temperature=20,
                 heat_capacity=[1, 3], dt=0.5, fixed=False)
    if case == 'translation':
        velocity[:] = [2, -3, 1]
    elif case == 'release':
        velocity[0, 1, 0] = -1
    elif case == 'transverse':
        velocity[0, 1] = [1, 4, -2]
    elif case == 'coincident':
        position.fill(0)
    elif case == 'fixed':
        frame.update(fixed=[True, False])
    elif case == 'clamped':
        frame.update(fixed=True)
    elif case == 'spring':
        frame.update(damping=0)
    elif case == 'instant':
        frame.update(dt=0)
    elif case == 'damper':
        frame.update(stiffness=0)
    elif case == 'isolated':
        frame.update(edges=np.empty((0, 2), np.int32))
    return frame


def _compiled(kernel, frame, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.cable.thermal.cable_dissipation_heat import kernel as heat
    from tests.support import compiled

    nenv = len(frame['position'])
    fields = {}
    for name, shape in zip(kernel.input_names, kernel.shapes, strict=True):
        tail = shape[2:] if shape[-1] == 3 else shape[2:3]
        fields[name] = np.broadcast_to(frame[name], (nenv, *tail))
    chunks = []
    for batch, args in enumerate(kernel.batches(SimpleNamespace(nenv=nenv, **fields))):
        artifacts = folder / str(batch)
        artifacts.mkdir(parents=True)
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts),
                                                  simulate_compiled=True)
        stats = resources(artifacts)
        assert Path(neff).stat().st_size == stats['neff_bytes'] > 0
        assert 0 < stats['sbuf_bytes_per_partition'] <= kernel.sbuf_peak <= _conv.CAPACITY
        assert stats['instructions']['DMA'] == kernel.instructions['DMA']
        rows = {}
        for name, output in zip(kernel.output_names, outputs, strict=True):
            width = frame['position'].shape[1] if name in ('temperature', 'node_heat') else len(frame['edges'])
            assert output.shape == (128, kernel.G, width, 1) and output.dtype == np.float32
            rows[name] = output.reshape(128 * kernel.G, width)
        chunks.append(rows)
    result = []
    for name in kernel.writes:
        if name in kernel.output_names:
            result.append(np.concatenate([chunk[name] for chunk in chunks])[:nenv])
        else:
            assert not len(frame['edges'])
            result.append(np.empty((nenv, 0), np.float32))
    return heat.CableDissipationHeat(*result)


def _check(actual, expected, initial):
    assert actual._fields == expected._fields
    for name, got, want in zip(expected._fields, actual, expected, strict=True):
        assert got.dtype == want.dtype == np.float32 and got.shape == want.shape
        ref = want.astype(np.float64)
        ratio = np.max(np.abs(got - ref) / (16 * np.finfo(np.float32).eps * (np.abs(ref) + 1)), initial=0.)
        assert ratio <= 1, (name, ratio)
        np.testing.assert_array_equal(got[want == 0], 0)
    inactive = expected.node_heat == 0
    np.testing.assert_array_equal(actual.temperature[inactive], initial[inactive])
    assert (actual.dissipation_power >= 0).all()


@pytest.mark.parametrize('tier', [pytest.param('nki', marks=pytest.mark.simulator),
                                  pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,nenv', [
    ('stretch', 1), ('release', 1), ('spring', 1), ('damper', 1), ('instant', 1), ('translation', 1),
    ('fixed', 1), ('clamped', 1), ('transverse', 1), ('coincident', 1), ('isolated', 1),
    ('shared', 7), ('duplicates', 7), ('spatial', 129), ('feedback', 1), ('history', 7),
])
def test_step(tier, case, nenv, tmp_path, monkeypatch):
    import nki

    from neuron_sim.cable.thermal.cable_dissipation_heat import kernel as heat

    frame = _frame(case, nenv)
    nnode = frame['position'].shape[1]
    if tier == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        kernel = heat.build(nnode, frame['edges'])
    target_temperature = frame['temperature']
    for step in range(2 if case in ('feedback', 'history') else 1):
        if step:
            frame['position'][:, 1, 0] += 1
            frame['velocity'] *= -0.75
            frame.update(damping=2, dt=0.25)
        initial = np.broadcast_to(np.asarray(frame['temperature'], np.float32), (nenv, nnode)).copy()
        if tier == 'nki':
            with patch.object(nki, 'simulate', wraps=nki.simulate) as simulate, \
                    patch('neuron_sim.cable.thermal.cable_dissipation_heat.reference.run', side_effect=AssertionError):
                actual = heat.run(**frame)
            assert simulate.call_count == (nenv + 127) // 128
        else:
            actual = _compiled(kernel, frame, tmp_path / str(step))
        expected = reference(**dict(frame, temperature=target_temperature))
        _check(actual, expected, initial)
        np.testing.assert_array_equal(initial, np.broadcast_to(frame['temperature'], initial.shape))
        frame['temperature'] = actual.temperature
        target_temperature = expected.temperature
