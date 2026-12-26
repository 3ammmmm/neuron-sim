"""Closed-form frusta and independent quadrature of graded cable networks.

The kernel cases check all section and node outputs in both simulation tiers.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.cable.core.cable_tapered_section import reference as numpy_ref
from neuron_sim.cable.core.cable_tapered_section.reference import run
from tests.support.chip_probe import resources


def _case(kind, nenv):
    rng = np.random.default_rng(1330 + nenv)
    reference = np.array([[0, 0, 0], [1, 1, 0], [1, 2, 1], [2, 0, 1], [4, 5, 6]], np.float32)
    edges = np.array([[3, 1], [0, 1], [1, 2]])
    if kind in ('uniform', 'frustum', 'compression', 'loads'):
        edges = np.array([[0, 1]])
        reference[1] = [2, 0, 0]
    if kind == 'chain':
        edges = np.array([[0, 1], [1, 2], [2, 3]])
    position = (reference + rng.uniform(-0.4, 0.4, (nenv, 5, 3))).astype(np.float32)
    shape = (nenv, len(edges), 2)
    radius = rng.uniform(0.1, 0.45, shape).astype(np.float32)
    density = rng.uniform(0, 3, shape).astype(np.float32)
    young = rng.uniform(1, 4, shape).astype(np.float32)
    endpoint = rng.uniform(-2, 2, (*shape, 3)).astype(np.float32)
    gravity = rng.uniform(-1, 1, (nenv, 3)).astype(np.float32)
    if kind == 'uniform':
        radius, density, young = 0.25, 3, 8
        position[:, :2] = [[0, 0, 0], [3, 0, 0]]
    elif kind == 'frustum':
        radius, density, young = [0.1, 0.8], 2, 5
    elif kind == 'compression':
        position[:, :2] = [[0, 0, 0], [1, 0, 0]]
        density = 0
    elif kind == 'loads':
        position[:, :2] = [[0, 0, 0], [3, 0, 0]]
        endpoint = [[1, 0, -1], [7, 2, 3]]
    elif kind == 'degenerate':
        reference[3] = reference[1]
        position[:, 2] = position[:, 1]
    elif kind == 'near':
        young = radius * np.array([8, 8.00001], np.float32)
        young[0] = 8 * radius[0]
    elif kind == 'reverse':
        edges = edges[:, ::-1]
        radius, density, young = (value[..., ::-1] for value in (radius, density, young))
        endpoint = endpoint[:, :, ::-1]
    elif kind == 'contrast':
        young = [0.002, 20.]
    elif kind == 'dynamic':
        reference = (reference + rng.uniform(-0.2, 0.2, position.shape)).astype(np.float32)
        density = density[..., :1]
    return dict(reference_position=reference, position=position, edges=edges, radius=radius, density=density,
                young=young, edge_load=[0.5, -1, 0], endpoint_load=endpoint, acceleration=gravity)


def _compiled(inputs, folder, monkeypatch):
    from nki import _config

    from neuron_sim.cable.core.cable_tapered_section import kernel as device
    from neuron_sim.runtime import conv as _conv
    from tests.support import compiled

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    compiler = compiled.namespace()
    kernel, data = device.prepare(**inputs)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    batches = []
    for index, args in enumerate(kernel.batches(data)):
        artifacts = folder / str(index)
        artifacts.mkdir()
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compiler['compile_trn2'](kernel.function, *args, artifacts_dir=str(artifacts),
                                                      simulate_compiled=True)
        stats = resources(artifacts)
        assert '--target trn2' in (artifacts / 'log-neuron-cc.txt').read_text()
        assert Path(neff).stat().st_size > 0 and stats['instructions']['Vector'] > 0
        assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        batch = []
        for name, tile in zip(kernel.writes, outputs, strict=True):
            host = getattr(data, name)
            assert tile.dtype == (np.int32 if name == 'edge_valid' else np.float32)
            assert tile.shape[:2] == (128, 1)
            if name == 'edge_valid':
                assert np.isin(tile, [0, 1]).all()
            batch.append(tile.reshape(128, *host.shape[1:]).astype(host.dtype, copy=False))
        batches.append(batch)
    assert len(batches) == (data.nenv + 127) // 128
    return device.CableTaperedSection(*(np.concatenate(parts)[:data.nenv] for parts in zip(*batches, strict=True)))


def _check(actual, expected, inputs):
    assert actual._fields == expected._fields
    start, end = inputs['edges'].T
    position = inputs['position']
    reference = np.broadcast_to(inputs['reference_position'], position.shape)
    rest = np.hypot.reduce(reference[:, end] - reference[:, start], axis=-1)
    length = np.hypot.reduce(position[:, end] - position[:, start], axis=-1)
    scales = {'tension': expected.stiffness.astype(np.float64) * (rest.astype(np.float64) + length),
              'node_force': sum(abs(value.astype(np.float64)) for value in
                                (expected.body_force, expected.distributed_force, expected.axial_force))}
    ratios = {}
    for name, got, target in zip(expected._fields, actual, expected, strict=True):
        assert got.shape == target.shape and got.dtype == target.dtype
        if name == 'edge_valid':
            np.testing.assert_array_equal(got, target, strict=True)
            continue
        assert np.isfinite(target).all() and np.isfinite(got).all()
        target = target.astype(np.float64)
        bound = 16 * np.finfo(np.float32).eps * (1 + scales.get(name, abs(target)))
        ratios[name] = float(np.max(abs(got - target) / bound))
        assert ratios[name] <= 1, (name, ratios)
    np.testing.assert_array_equal(actual.tension[~expected.edge_valid], 0.)
    for name in expected._fields[6:]:
        np.testing.assert_array_equal(getattr(actual, name)[:, 4], 0.)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('kind,nenv', [('uniform', 1), ('frustum', 7), ('compression', 7), ('loads', 1),
                                       ('shared', 7), ('reverse', 7), ('chain', 7), ('degenerate', 7),
                                       ('near', 7), ('contrast', 7), ('dynamic', 7), ('network', 129)])
def test_section(level, kind, nenv, tmp_path, monkeypatch):
    from neuron_sim.cable.core.cable_tapered_section import kernel as device

    inputs = _case(kind, nenv)
    expected = numpy_ref.run(**inputs)
    monkeypatch.setattr(numpy_ref, 'run', lambda *args, **kwargs: pytest.fail('device called reference'))
    actual = device.run(**inputs) if level == 'nki' else _compiled(inputs, tmp_path, monkeypatch)
    _check(actual, expected, inputs)
    if kind == 'loads':
        np.testing.assert_array_equal(actual.distributed_force[0, :2], [[5.25, -0.5, 0.5], [8.25, 0.5, 2.5]])
    if kind == 'degenerate':
        for field in (actual.edge_mass, actual.compliance, actual.stiffness):
            np.testing.assert_array_equal(field[:, 0], 0.)
    if kind == 'compression':
        assert (actual.tension < 0).all()
        np.testing.assert_array_equal(actual.node_mass, 0.)


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', 'trn2'])
@pytest.mark.parametrize('name,bad', [('radius', 0), ('radius', np.nan), ('density', -1), ('young', np.inf),
                                     ('young', 0), ('edges', [[0, 5]]), ('edges', [[0., 1.]])])
def test_invalid(level, name, bad):
    from neuron_sim.cable.core.cable_tapered_section import kernel as device

    inputs = _case('shared', 7)
    if name == 'edges':
        inputs[name] = bad
    else:
        inputs[name][-1, -1, 1] = bad
    for runner in (numpy_ref.run, device.run if level == 'nki' else device.prepare):
        with pytest.raises(ValueError):
            runner(**inputs)


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def check(actual, expected, dtype, scale=None):
    expected = np.asarray(expected, dtype=np.float64)
    assert actual.dtype == dtype and actual.shape == expected.shape
    assert np.isfinite(actual).all()
    if scale is None:
        scale = abs(expected)
    ratio = abs(actual.astype(np.float64) - expected) / (16 * np.finfo(dtype).eps * (1 + scale))
    assert ratio.max() <= 1, ratio.max()


@pytest.mark.parametrize('left,right', [(0.5, 0.5), (0.125, 2), (2, 0.125)])
def test_frustum(dtype, left, right):
    position = np.array([[[1, 2, 0], [4, 6, 0]]], dtype=dtype)
    result = run([[0, 0, 0], [0, 0, 4]], position, [[0, 1]], [left, right], 3, 8,
                 edge_load=[0, 0, 2], endpoint_load=[[0, 6, 0], [0, 0, 0]], acceleration=[0, 0, -1])
    area_sum = left**2 + left * right + right**2
    mass = 4 * np.pi * area_sum
    fraction = (left**2 + 2 * left * right + 3 * right**2) / (4 * area_sum)
    stiffness = 2 * np.pi * left * right
    masses = np.array([[mass * (1 - fraction), mass * fraction]])
    axial = stiffness * np.array([[[0.6, 0.8, 0], [-0.6, -0.8, 0]]])
    distributed = np.array([[[0, 10, 5], [0, 5, 5]]])
    body = masses[..., None] * [0, 0, -1]
    check(result.edge_mass, [[mass]], dtype)
    check(result.center_of_mass, [[[1 + 3 * fraction, 2 + 4 * fraction, 0]]], dtype)
    check(result.compliance, [[1 / stiffness]], dtype)
    check(result.stiffness, [[stiffness]], dtype)
    check(result.tension, [[stiffness]], dtype)
    check(result.node_mass, masses, dtype)
    check(result.axial_force, axial, dtype)
    check(result.body_force, body, dtype)
    check(result.distributed_force, distributed, dtype)
    check(result.node_force, axial + body + distributed, dtype, abs(axial) + abs(body) + abs(distributed))
    np.testing.assert_array_equal(result.edge_valid, [[True]], strict=True)


@pytest.mark.parametrize('rest,length', [(0, 0), (2, 0), (0, 3)])
def test_zero_length(dtype, rest, length):
    position = np.array([[[1, 0, 0], [1, length, 0]]], dtype=dtype)
    with np.errstate(all='raise'):
        result = run([[0, 0, 0], [rest, 0, 0]], position, [[0, 1]], [1, 2], 1, 2, edge_load=[2, 0, 0])
    np.testing.assert_array_equal(result.edge_valid, [[False]], strict=True)
    for field in (result.tension, result.axial_force, result.body_force):
        np.testing.assert_array_equal(field, 0)
    check(result.edge_mass, [[rest * 7 * np.pi / 3]], dtype)
    check(result.compliance, [[rest / (4 * np.pi)]], dtype)
    check(result.stiffness, [[4 * np.pi / rest if rest else 0]], dtype)
    check(result.center_of_mass, [[[1, length / 2, 0]]], dtype)
    check(result.node_force, [[[length, 0, 0], [length, 0, 0]]], dtype)


@pytest.mark.parametrize('name,bad', [('radius', 0), ('radius', -1), ('radius', np.nan), ('radius', np.inf),
                                      ('density', -1), ('density', np.nan), ('young', 0), ('young', np.inf)])
def test_bad_section(dtype, name, bad):
    position = np.zeros((7, 3, 3), dtype=dtype)
    fields = {key: np.ones((7, 2, 2), dtype=dtype) for key in ('radius', 'density', 'young')}
    fields[name][-1, 1, 0] = bad
    with pytest.raises(ValueError, match=name):
        run(position, position, [[0, 1], [1, 2]], **fields)


def test_massless_compression(dtype):
    position = np.array([[[0, 0, 0], [1, 0, 0]]], dtype=dtype)
    result = run(2 * position, position, [[1, 0]], 1, 0, [2, 4], acceleration=[0, 1, 0])
    stiffness = np.pi / np.log(2)
    check(result.tension, [[-stiffness]], dtype)
    check(result.node_force, [[[-stiffness, 0, 0], [stiffness, 0, 0]]], dtype)
    check(result.center_of_mass, [[[0.5, 0, 0]]], dtype)
    np.testing.assert_array_equal(result.node_mass, 0)


@pytest.mark.parametrize('reverse', [False, True])
def test_network_quadrature(dtype, reverse):
    rng = np.random.default_rng(3309)
    edges = np.array([[3, 1], [0, 1], [1, 2]])
    reference = np.array([[0, 0, 0], [1, 1, 0], [1, 2, 1], [2, 0, 1], [5, 5, 5]], dtype=dtype)
    position = (reference + rng.uniform(-0.45, 0.45, (129, 5, 3))).astype(dtype)
    radius = rng.uniform(0.1, 0.45, (129, 3, 2)).astype(dtype)
    density = rng.uniform(0, 3, radius.shape).astype(dtype)
    young = rng.uniform(1, 4, radius.shape).astype(dtype)
    young[0] = 8 * radius[0]
    loads = rng.uniform(-2, 2, (129, 3, 2, 3)).astype(dtype)
    gravity = rng.uniform(-1, 1, (129, 3)).astype(dtype)
    order = slice(None, None, -1 if reverse else 1)
    result = run(reference, position, edges[:, order], radius[..., order], density[..., order],
                 young[..., order], endpoint_load=loads[:, :, order], acceleration=gravity)

    reference, position, radius, density, young, loads, gravity = (
        value.astype(np.float64) for value in (reference, position, radius, density, young, loads, gravity))
    points, weights = np.polynomial.legendre.leggauss(32)
    basis = np.stack((1 - points, 1 + points), axis=1) / 2
    weights /= 2
    mass = np.zeros(position.shape[:2])
    axial = np.zeros_like(position)
    distributed = np.zeros_like(position)
    axial_scale = np.zeros_like(position)
    load_scale = np.zeros_like(position)
    np.testing.assert_array_equal(result.edge_valid, np.ones((129, 3), dtype=bool), strict=True)
    for edge, (start, end) in enumerate(edges):
        rest = np.linalg.norm(reference[end] - reference[start])
        delta = position[:, end] - position[:, start]
        length = np.linalg.norm(delta, axis=-1)
        area = np.pi * (radius[:, edge] @ basis.T)**2
        samples = rest * weights * area * (density[:, edge] @ basis.T)
        total = samples.sum(axis=1)
        coordinates = basis @ position[:, [start, end]]
        center = (samples[..., None] * coordinates).sum(axis=1) / total[:, None]
        compliance = (rest * weights / (area * (young[:, edge] @ basis.T))).sum(axis=1)
        tension = (length - rest) / compliance
        check(result.edge_mass[:, edge], total, dtype)
        check(result.center_of_mass[:, edge], center, dtype)
        check(result.compliance[:, edge], compliance, dtype)
        check(result.stiffness[:, edge], 1 / compliance, dtype)
        check(result.tension[:, edge], tension, dtype, (length + rest) / compliance)
        for side, node in enumerate((start, end)):
            mass[:, node] += samples @ basis[:, side]
            force = (1 - 2 * side) * tension[:, None] * delta / length[:, None]
            load = length[:, None] * ((weights * basis[:, side]) @ (basis @ loads[:, edge]))
            axial[:, node] += force
            axial_scale[:, node] += abs(force)
            distributed[:, node] += load
            load_scale[:, node] += abs(load)
    body = mass[..., None] * gravity[:, None]
    check(result.node_mass, mass, dtype)
    check(result.body_force, body, dtype)
    check(result.axial_force, axial, dtype, axial_scale)
    check(result.distributed_force, distributed, dtype, load_scale)
    check(result.node_force, axial + distributed + body, dtype, axial_scale + load_scale + abs(body))
    np.testing.assert_array_equal(result.node_force[:, 4], 0)
