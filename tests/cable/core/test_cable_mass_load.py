"""Closed forms and independent Simpson integration of cable line loads, then the same cable graphs in NKI and the lowered trn2 program."""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.cable.core.cable_mass_load import reference as numpy_ref
from neuron_sim.cable.core.cable_mass_load.reference import run
from tests.support import compiled
from tests.support.chip_probe import resources
from tests.support.fixtures import assert_fields


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def check(actual, expected, dtype):
    assert_fields({'qfrc_spring': actual}, {'qfrc_spring': np.asarray(expected, dtype=np.float64)},
                  'passive', dtype=dtype)


@pytest.mark.parametrize('rest, current', [(2, 6), (6, 2), (2, 0), (0, 2), (0, 0)])
def test_reference_and_current_lengths(dtype, rest, current):
    reference = np.array([[0, 0, 0], [rest, 0, 0]], dtype=dtype)
    position = np.array([[[1, 1, 1], [1, 1, 1 + current]]], dtype=dtype)
    with np.errstate(all='raise'):
        result = run(reference, position, np.array([[0, 1]]), 2, [0, 4, 0], acceleration=[-1, 0, 0],
                     fixed=[False, True])
    np.testing.assert_array_equal(result.node_mass, [[rest, rest]])
    check(result.inv_mass, [[1 / rest if rest else 0, 0]], dtype)
    np.testing.assert_array_equal(result.node_force, [[[-rest, 2 * current, 0]] * 2])
    np.testing.assert_array_equal(result.support_load, [[[0, 0, 0], [-rest, 2 * current, 0]]])


@pytest.mark.parametrize('reverse', [False, True])
def test_triangular_load(dtype, reverse):
    position = np.array([[[0, 0, 0], [6, 0, 0]]], dtype=dtype)
    edges = np.array([[1, 0] if reverse else [0, 1]])
    result = run(position, position, edges, 0, endpoint_load=[[0, 0, 0], [0, 3, -6]])
    expected = [[0, 3, -6], [0, 6, -12]]
    np.testing.assert_array_equal(result.node_force[0], expected[::-1] if reverse else expected)
    np.testing.assert_array_equal(result.inv_mass, 0)
    moment = np.cross(position, result.node_force).sum(axis=1)
    np.testing.assert_array_equal(moment, [[0, 36, 18]] if reverse else [[0, 72, 36]])


def integrate(reference, position, edges, density, uniform, endpoint, acceleration):
    reference, position, density, uniform, endpoint, acceleration = (
        value.astype(np.float64) for value in (reference, position, density, uniform, endpoint, acceleration)
    )
    mass = np.zeros(position.shape[:2])
    distributed = np.zeros_like(position)
    total_mass = np.zeros(len(position))
    resultant = np.zeros_like(acceleration)
    moment = np.zeros_like(acceleration)
    for edge, (start, end) in enumerate(edges):
        rest = np.linalg.norm(reference[end] - reference[start])
        length = np.linalg.norm(position[:, end] - position[:, start], axis=1)
        for fraction, weight in ((0, 1 / 6), (0.5, 4 / 6), (1, 1 / 6)):
            basis = np.array([1 - fraction, fraction])
            point = basis @ position[:, [start, end]]
            dm = weight * rest * (density[:, edge] @ basis)
            force = weight * length[:, None] * (uniform[edge] + basis @ endpoint[:, edge])
            for node, share in zip((start, end), basis, strict=True):
                mass[:, node] += share * dm
                distributed[:, node] += share * force
            applied = force + dm[:, None] * acceleration
            total_mass += dm
            resultant += applied
            moment += np.cross(point, applied)
    return mass, distributed, total_mass, resultant, moment


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('linear_density', [False, True])
def test_branch_integral(dtype, nenv, linear_density):
    edges = np.array([[2, 0], [3, 4], [1, 2], [2, 3], [4, 2]])
    reference = np.array([[1, 0, 0], [0, 2, 0], [0, 0, 0], [0, 0, 3], [1, 2, 2], [0, 0, 0]], dtype=dtype)
    rng = np.random.default_rng(8008)
    position = rng.uniform(-0.5, 0.5, (nenv, len(reference), 3)).astype(dtype)
    density = rng.uniform(0, 1, (nenv, len(edges), 2)).astype(dtype)
    if not linear_density:
        density[..., 1] = density[..., 0]
    uniform = rng.uniform(-0.5, 0.5, (len(edges), 3)).astype(dtype)
    endpoint = rng.uniform(-0.5, 0.5, (nenv, len(edges), 2, 3)).astype(dtype)
    acceleration = rng.uniform(-0.5, 0.5, (nenv, 3)).astype(dtype)
    fixed = rng.random(position.shape[:2]) < 0.5
    fixed[:, 2] = np.arange(nenv) % 2 == 0
    mass, distributed, total_mass, resultant, moment = integrate(
        reference, position, edges, density, uniform, endpoint, acceleration)
    with np.errstate(all='raise'):
        result = run(reference, position, edges, density if linear_density else density[..., 0],
                     uniform, endpoint, acceleration, fixed)
    body = mass[..., None] * acceleration[:, None]
    check(result.node_mass, mass, dtype)
    check(result.inv_mass, np.divide(1, mass, out=np.zeros_like(mass), where=~fixed & (mass > 0)), dtype)
    check(result.body_force, body, dtype)
    check(result.distributed_force, distributed, dtype)
    check(result.node_force, body + distributed, dtype)
    check(result.support_load, np.where(fixed[..., None], body + distributed, 0), dtype)
    check(result.node_mass.sum(axis=1), total_mass, dtype)
    check(result.node_force.sum(axis=1), resultant, dtype)
    check(np.cross(position, result.node_force).sum(axis=1), moment, dtype)
    np.testing.assert_array_equal(result.inv_mass[fixed], 0)
    np.testing.assert_array_equal(result.support_load[~fixed], 0)
    for field in result:
        np.testing.assert_array_equal(field[:, -1], 0)


@pytest.mark.parametrize('nnode', [0, 3])
def test_empty_topology(dtype, nnode):
    position = np.zeros((7, nnode, 3), dtype=dtype)
    result = run(position, position, np.empty((0, 2), dtype=int), 1, edge_load=2, acceleration=3)
    for field in result:
        assert field.shape[:2] == (7, nnode)
        assert field.dtype == dtype
        np.testing.assert_array_equal(field, 0)


@pytest.mark.parametrize('density', [-1, np.inf, np.nan])
def test_invalid_density(dtype, density):
    position = np.ones((1, 2, 3), dtype=dtype)
    with pytest.raises(ValueError, match='density'):
        run(position, position, np.array([[0, 1]]), density)


def _inputs(case, nenv):
    rng = np.random.default_rng(108 + nenv)
    edges = np.array([[2, 0], [1, 2], [2, 3], [4, 2], [3, 1]], np.int32)
    if case == 'parallel':
        edges = np.array([[1, 2], [1, 2], [2, 1], [2, 2]], np.int32)
    if case == 'empty':
        edges = np.empty((0, 2), np.int32)
    if case == 'triangle':
        pos = np.zeros((nenv, 3, 3), np.float32)
        pos[:, 1, 0] = 6
        endpoints = [[0, 0, 0], [0, 3, -6]]
        return (pos[0] / 2, pos, np.array([[1, 0]]), [[[2, 8]]], [0, 1, 0], endpoints, [1, 0, 0],
                [False, True, False])
    reference = rng.uniform(-1, 1, (nenv, 6, 3)).astype(np.float32)
    position = rng.uniform(-2, 2, reference.shape).astype(np.float32)
    shape = (nenv, len(edges))
    density = rng.uniform(0.1, 2, (*shape, 2)).astype(np.float32)
    uniform = rng.uniform(-1, 1, (*shape, 3)).astype(np.float32)
    endpoint = rng.uniform(-1, 1, (*shape, 2, 3)).astype(np.float32)
    acceleration = rng.uniform(-1, 1, (nenv, 3)).astype(np.float32)
    fixed = (np.arange(nenv)[:, None] + np.arange(6)) % 3 == 0
    if case == 'constant':
        density = density[..., 0]
        reference = reference[0]
        uniform = uniform[0]
        endpoint = 0
    if case == 'collapsed':
        position[:, 0] = position[:, 2]
        reference[:, 1] = reference[:, 2]
        endpoint[:, 0] = np.nan
    if case == 'massless':
        density = 0
    if case == 'bad':
        position[-1, 4, 1] = np.nan
        reference[0, 3, 2] = np.inf
        uniform[-1, 1, 2] = np.nan
        endpoint[0, 0, 0, 1] = np.inf
        acceleration[nenv // 2, 0] = -np.inf
    return reference, position, edges, density, uniform, endpoint, acceleration, fixed


def _compiled(kernel, data, folder):
    from nki import _config
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.cable.core.cable_mass_load import kernel as cable

    tools = compiled.namespace()
    chunks = []
    for batch, args in enumerate(kernel.batches(data)):
        path = folder / str(batch)
        path.mkdir(parents=True)
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = tools['compile_trn2'](kernel.function, *args, artifacts_dir=str(path),
                                                  simulate_compiled=True)
        assert neff and Path(neff).stat().st_size > 0
        log = (path / 'log-neuron-cc.txt').read_text()
        assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
        stats = resources(path)
        assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        for output, width in zip(outputs, (1, 1, 3, 3, 3, 3), strict=True):
            assert output.dtype == np.float32 and output.shape == (128, 1, data.position.shape[1], width)
        chunks.append(outputs)
    assert len(chunks) == (data.nenv + 127) // 128
    return cable.CableMassLoad(*(np.concatenate(parts)[:data.nenv].reshape(getattr(data, name).shape)
                                for name, parts in zip(kernel.writes, zip(*chunks, strict=True), strict=True)))


def _compare(actual, expected, fixed, label):
    limit = 16 * np.finfo(np.float32).eps
    worst = (-1., '')
    for name, got, ref in zip(expected._fields, actual, expected, strict=True):
        assert got.shape == ref.shape and got.dtype == ref.dtype == np.float32
        finite = np.isfinite(ref)
        np.testing.assert_array_equal(np.isfinite(got), finite, err_msg=name)
        np.testing.assert_array_equal(got[~finite], ref[~finite], err_msg=name)
        ratio = np.zeros(ref.shape, np.float64)
        target = ref[finite].astype(np.float64)
        ratio[finite] = np.abs(got[finite] - target) / ((np.abs(target) + 1) * limit)
        index = tuple(map(int, np.unravel_index(ratio.argmax(), ratio.shape)))
        report = f'{label} {name} env={index[0]} component={index[1:]} bound_ratio={ratio[index]:.10g}'
        assert ratio[index] <= 1, report
        worst = max(worst, (ratio[index], report))
    fixed = np.broadcast_to(fixed, expected.node_mass.shape)
    np.testing.assert_array_equal(actual.inv_mass == 0, expected.inv_mass == 0)
    np.testing.assert_array_equal(actual.support_load[fixed], actual.node_force[fixed])
    np.testing.assert_array_equal(actual.support_load[~fixed], 0)
    for got, ref in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(got[ref == 0], 0)


@pytest.mark.parametrize('level', [pytest.param('level1', marks=pytest.mark.simulator),
                                   pytest.param('level2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('case', ['triangle', 'branch', 'constant', 'collapsed', 'parallel', 'massless', 'bad',
                                  'empty'])
def test_mass_load(level, nenv, case, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.cable.core.cable_mass_load import kernel as cable

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    inputs = _inputs(case, nenv)
    edges = inputs[2]
    snapshot = edges.copy()
    kernel = cable.build(inputs[1].shape[1], edges)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    frames = [inputs]
    if case == 'branch':
        ref, pos, _, density, uniform, endpoint, acc, fixed = inputs
        frames.append((ref, pos, edges, density * 2, -uniform, endpoint / 2, -acc, ~fixed))
    for frame, values in enumerate(frames):
        with np.errstate(invalid='ignore'):
            expected = numpy_ref.run(*values)
            data = cable._data(*values)
            np.testing.assert_array_equal(data.fixed, np.broadcast_to(values[-1], data.fixed.shape), strict=True)
            if level == 'level1':
                result = kernel.simulate(data)
                actual = cable.CableMassLoad(*(getattr(result, name) for name in kernel.writes))
            else:
                actual = _compiled(kernel, data, tmp_path / str(frame))
        _compare(actual, expected, values[-1], f'{level} {case} {nenv=} {frame=}')
        np.testing.assert_array_equal(edges, snapshot, strict=True)
        if case == 'triangle':
            np.testing.assert_array_equal(actual.node_mass, np.tile([9, 6, 0], (nenv, 1)))
            forces = [[9, 9, -12], [6, 6, -6], [0, 0, 0]]
            np.testing.assert_array_equal(actual.node_force, np.tile(forces, (nenv, 1, 1)))


@pytest.mark.simulator
def test_level1_run_defaults():
    from neuron_sim.cable.core.cable_mass_load import kernel as cable

    reference, position, edges, density, *_ = _inputs('branch', 7)
    args = reference, position, edges, density
    _compare(cable.run(*args), numpy_ref.run(*args), False, 'defaults')
    with pytest.raises(ValueError, match='density'):
        cable.run(reference, position, edges, -1)
    with pytest.raises(ValueError, match='node index'):
        cable.run(reference, position, edges + 6, 1)
