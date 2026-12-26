"""Run the same signed region budgets through NKI and compiled trn2 simulation.

Analytic budgets and independent determinant/cofactor replay.
"""

from dataclasses import replace
from itertools import count as counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.pbd.shape.pbd_region_volume.reference import _geometry, project

KERNEL_CELLS = np.array([[0, 1, 2, 3], [0, 2, 1, 4], [1, 2, 3, 5]])
KERNEL_POINTS = np.array([[0, 0, 0], [3, 0, 0], [0, 2, 0], [0, 0, 1], [0, 0, -1], [1, 2, 1]], np.float32)
CASES = [('predict', 7, 0), ('shared', 1, 1), ('signed', 7, 1), ('fixed', 7, 2), ('soft', 7, 3),
         ('overlap', 129, 2), ('reverse', 7, 2), ('disabled', 7, 1), ('invalid', 7, 1),
         ('immobile', 1, 2), ('collapsed', 7, 1), ('switch', 1, 2)]


def _kernel_case(label, count):
    rng = np.random.default_rng(122 + count)
    position = np.tile(KERNEL_POINTS, (count, 1, 1))
    velocity, acceleration = rng.uniform(-.1, .1, (2, *position.shape)).astype(np.float32)
    weights = rng.uniform(.25, 2, position.shape[:2]).astype(np.float32)
    valid = np.ones_like(weights, bool)
    membership = np.array([[1, 1, 0], [0, 1, 1], [0, 0, 0]], bool)
    target = rng.uniform(.8, 2.3, (count, 3)).astype(np.float32)
    compliance = rng.uniform(.01, .2, target.shape).astype(np.float32)
    enabled = np.ones_like(target, bool)
    if label in ('shared', 'signed', 'fixed', 'soft', 'switch'):
        membership = membership[:1]
        target, compliance, enabled = (field[:, :1] for field in (target, compliance, enabled))
    if label == 'shared':
        velocity.fill(0)
        acceleration.fill(0)
        weights.fill(1)
        compliance.fill(0)
        target.fill(3)
    elif label == 'signed':
        position[:, :, 2] *= -1
        target *= -1
    elif label == 'fixed':
        weights[:, :3] = 0
        position[:, 0, 0] = -0.
        compliance.fill(0)
    elif label == 'reverse':
        membership = membership[::-1]
        target, compliance, enabled = (field[:, ::-1] for field in (target, compliance, enabled))
    elif label == 'disabled':
        enabled[::2, 0] = False
        enabled[1::2, 1] = False
        target[~enabled] = np.nan
        compliance[~enabled] = np.inf
    elif label == 'invalid':
        valid[::2, 0] = False
        valid[1::2, 5] = False
        position[~valid] = np.nan
        weights[~valid] = np.nan
    elif label == 'immobile':
        weights.fill(0)
    elif label == 'collapsed':
        position.fill(1)
        velocity.fill(0)
        acceleration.fill(0)
    elif label in ('overlap', 'predict'):
        weights[::3, 1] = 0
        valid[1::4, 5] = False
        enabled[2::5, 0] = False
        compliance[::2, 1] = 0
    data = SimpleNamespace(nenv=count, timestep=np.full((count, 3), .5, np.float32), position=position,
                           velocity=velocity, acceleration=acceleration, inv_mass=weights, valid=valid,
                           rest_volume=target, compliance=compliance, constraint_valid=enabled)
    return data, membership


def _compare(outputs, data, membership, rounds):
    expected = project(data.timestep[0, 0], data.position, data.velocity, data.acceleration, data.inv_mass,
                       data.rest_volume, data.compliance, KERNEL_CELLS, membership, data.valid,
                       data.constraint_valid, rounds)
    inactive = ~data.constraint_valid
    for region, members in enumerate(membership):
        nodes = np.unique(KERNEL_CELLS[members])
        inactive[:, region] |= (~data.valid[:, nodes].all(axis=1) | ~(data.inv_mass[:, nodes] > 0).any(axis=1))
    fixed = ~data.valid | (data.inv_mass == 0)
    for name, chunks, reference in zip(expected._fields, zip(*outputs, strict=True), expected, strict=True):
        actual = np.concatenate(chunks).reshape(-1, *reference.shape[1:])[:data.nenv]
        assert actual.shape == reference.shape and actual.dtype == reference.dtype == np.float32
        assert np.isfinite(reference).all() and np.isfinite(actual).all()
        exact = inactive.copy() if name == 'multiplier' else fixed.copy()
        if name == 'multiplier':
            exact |= reference == 0
        elif name == 'position':
            exact |= (reference == expected.predicted_position).all(axis=-1)
        np.testing.assert_array_equal(actual[exact].view(np.uint32), reference[exact].view(np.uint32))
        error = np.abs(actual.astype(np.float64) - reference)
        bound = 16 * np.finfo(np.float32).eps * (1 + np.abs(reference.astype(np.float64)))
        ratio = (error / bound).max()
        assert ratio <= 1, (name, ratio)


def _run(label, count, rounds, compiled=None):
    from neuron_sim.runtime import conv
    from neuron_sim.pbd.shape.pbd_region_volume import kernel

    data, membership = _kernel_case(label, count)
    program = kernel.build(KERNEL_CELLS, membership, len(KERNEL_POINTS), rounds)
    assert 0 < program.sbuf_peak <= conv.CAPACITY
    for frame in range(3 if label == 'switch' else 1):
        if frame == 1:
            data.rest_volume += .75
        elif frame == 2:
            data.inv_mass[:, [0, 2]] = 0
        outputs = []
        for args in program.batches(data):
            result = program.simulate_batch(*args) if compiled is None else compiled(program.function, args)
            assert [part.shape for part in result] == ([(128, 1, len(KERNEL_POINTS), 3)] * 3
                                                       + [(128, 1, len(membership), 1)])
            outputs.append(result)
        assert len(outputs) == (count + 127) // 128
        _compare(outputs, data, membership, rounds)


@pytest.mark.simulator
@pytest.mark.parametrize('label,count,rounds', CASES)
def test_level1(label, count, rounds):
    _run(label, count, rounds)


@pytest.mark.compiled
@pytest.mark.parametrize('label,count,rounds', CASES)
def test_level2(label, count, rounds, tmp_path, monkeypatch):
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    from tests.support import compiled

    from tests.support.chip_probe import resources

    compile_neff = compiled._compile_bir_to_neff
    batches = counter()

    def observe(graph, options, inputs):
        flags = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
        return compile_neff(graph, replace(options, neuronx_cc_args=flags), inputs)

    monkeypatch.setattr(compiled, '_compile_bir_to_neff', observe)

    def compile_batch(function, args):
        from neuron_sim.runtime import conv

        folder = tmp_path / str(next(batches))
        folder.mkdir()
        neff, outputs = compiled.compile_trn2(function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        stats = resources(folder)
        assert 0 < stats['sbuf_bytes_per_partition'] <= conv.CAPACITY
        return outputs

    _run(label, count, rounds, compile_batch)


POINTS = [[0, 0, 0], [3, 0, 0], [0, 2, 0], [0, 0, 1], [0, 0, -1]]
CELLS = np.array([[0, 1, 2, 3], [0, 2, 1, 4]])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _case(dtype, count=1):
    position = np.tile(np.array(POINTS, dtype), (count, 1, 1))
    return dict(timestep=dtype(.5), position=position, velocity=np.zeros_like(position),
                acceleration=np.zeros_like(position), inv_mass=np.ones(position.shape[:2], dtype),
                valid=np.ones(position.shape[:2], bool), endpoints=CELLS.copy(), membership=np.ones((1, 2), bool),
                rest_volume=np.full((count, 1), 2, dtype), compliance=np.zeros((count, 1), dtype),
                constraint_valid=np.ones((count, 1), bool), iterations=1)


def _check(actual, expected, dtype):
    assert actual.dtype == dtype and actual.shape == expected.shape
    error = np.abs(actual.astype(np.float64) - expected)
    bound = 16 * np.finfo(dtype).eps * (np.abs(expected) + 1)
    assert np.all(error <= bound), np.max(error / bound)


def _determinants(points, cells):
    matrices = np.ones((len(points), len(cells), 4, 4))
    matrices[..., 1:] = points[:, cells]
    volume = np.linalg.det(matrices).sum(axis=1) / 6
    gradient = np.zeros_like(points, dtype=np.float64)
    for cell, vertices in enumerate(cells):
        for row, node in enumerate(vertices):
            opposite = np.delete(matrices[:, cell], row, axis=1)
            for column in (1, 2, 3):
                minor = np.delete(opposite, column, axis=2)
                gradient[:, node, column - 1] += (-1)**(row + column) * np.linalg.det(minor) / 6
    return volume, gradient


@pytest.mark.parametrize('heights,volume', [((1, -1), 2), ((2, .5), 1.5), ((-1, 2), -3), ((1, 1), 0)])
def test_shared_face_geometry(dtype, heights, volume):
    points = np.array(POINTS, dtype)
    points[3:, 2] = heights
    batch = np.stack([points, points * 2 + np.array([1, -2, 3], dtype)])
    actual, gradient = _geometry(batch, CELLS)
    np.testing.assert_array_equal(actual, np.array([volume, volume * 8], dtype), strict=True)
    _check(gradient, _determinants(batch, CELLS)[1], dtype)


@pytest.mark.parametrize('iterations', [1, 5])
def test_exchange_within_budget(dtype, iterations):
    inputs = _case(dtype)
    inputs['iterations'] = iterations
    inputs['velocity'][0, 3:, 2] = 1
    expected = inputs['position'] + inputs['velocity'] / 2
    result = project(**inputs)
    np.testing.assert_array_equal(result.position, expected, strict=True)
    np.testing.assert_array_equal(result.velocity, inputs['velocity'], strict=True)
    np.testing.assert_array_equal(result.multiplier, np.zeros((1, 1), dtype), strict=True)


@pytest.mark.parametrize('target,softness', [(3, 0), (-1, .25), (1.5, .125)])
def test_fixed_base(dtype, target, softness):
    inputs = _case(dtype)
    inputs['inv_mass'][0] = [0, 0, 0, 1, 2]
    inputs['rest_volume'].fill(target)
    inputs['compliance'].fill(softness)
    inputs['iterations'] = 4
    change = (target - 2) / (3 + 4 * softness)
    displacement = np.zeros((1, 5, 3))
    displacement[0, 3:, 2] = [change, -2 * change]
    result = project(**inputs)
    _check(result.position, inputs['position'] + displacement, dtype)
    _check(result.velocity, 2 * displacement, dtype)
    _check(result.multiplier, np.array([[change]]), dtype)


@pytest.mark.parametrize('mode', ['fixed', 'opposite', 'collapsed', 'empty', 'disabled', 'padding'])
def test_no_response(dtype, mode):
    inputs = _case(dtype)
    inputs['iterations'] = 3
    inputs['compliance'].fill(.125)
    inputs['rest_volume'].fill(4)
    if mode == 'fixed':
        inputs['inv_mass'].fill(0)
        inputs['velocity'].fill(2)
    elif mode == 'opposite':
        inputs['endpoints'][1] = [0, 2, 1, 3]
    elif mode == 'collapsed':
        inputs['position'].fill(1)
    elif mode == 'empty':
        inputs['membership'].fill(False)
    elif mode == 'disabled':
        inputs['constraint_valid'].fill(False)
        inputs['rest_volume'].fill(np.nan)
    else:
        inputs['valid'][0, 4] = False
        inputs['position'][0, 4] = np.nan
    result = project(**inputs)
    expected = np.where(inputs['valid'][..., None], inputs['position'], 0)
    for actual in (result.position, result.predicted_position):
        np.testing.assert_array_equal(actual, expected, strict=True)
    np.testing.assert_array_equal(result.velocity, np.zeros_like(expected), strict=True)
    np.testing.assert_array_equal(result.multiplier, np.zeros((1, 1), dtype), strict=True)


def _replay(timestep, position, velocity, acceleration, inv_mass, rest_volume, compliance,
            endpoints, membership, valid, constraint_valid, iterations):
    initial = position.astype(np.float64)
    mobile = valid & (inv_mass > 0)
    predicted = np.where(valid[..., None], initial, 0)
    predicted[mobile] += timestep * (velocity[mobile].astype(np.float64) + timestep * acceleration[mobile])
    final = predicted.copy()
    totals = np.zeros(rest_volume.shape)
    for _ in range(iterations):
        for region, members in enumerate(membership):
            cells = endpoints[members]
            volume, gradient = _determinants(final, cells)
            for env in range(len(final)):
                if not constraint_valid[env, region] or not valid[env, cells].all():
                    continue
                weighted = gradient[env] * inv_mass[env, :, None]
                response = np.vdot(weighted, gradient[env])
                if response > 0:
                    alpha = float(compliance[env, region]) / float(timestep)**2
                    error = volume[env] - rest_volume[env, region] + alpha * totals[env, region]
                    delta = -error / (response + alpha)
                    final[env] += weighted * delta
                    totals[env, region] += delta
    return predicted, final, (final - np.where(valid[..., None], initial, 0)) / timestep, totals


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('iterations', [0, 1, 4])
def test_overlapping_regions(dtype, count, iterations):
    inputs = _case(dtype, count)
    rng = np.random.default_rng(220)
    for name in ('velocity', 'acceleration'):
        inputs[name][:] = rng.integers(-4, 5, inputs[name].shape) / 16
    inputs['inv_mass'][:] = rng.choice([.5, 1, 2], (count, 5))
    inputs['inv_mass'][::2, 1] = 0
    inputs['valid'][3::5, 4] = False
    inputs.update(iterations=iterations, membership=np.array([[1, 1], [0, 1], [1, 0]], bool),
                  rest_volume=(rng.integers(-4, 5, (count, 3)) / 8 + [2, 1, 1]).astype(dtype),
                  compliance=rng.choice([0, .125, .25], (count, 3)).astype(dtype),
                  constraint_valid=np.ones((count, 3), bool))
    inputs['constraint_valid'][2::3, 0] = False
    snapshot = {name: value.copy() for name, value in inputs.items() if isinstance(value, np.ndarray)}
    expected = _replay(**inputs)
    result = project(**inputs)
    for actual, reference in zip(result, expected, strict=True):
        _check(actual, reference, dtype)
    stationary = ~inputs['valid'] | (inputs['inv_mass'] == 0)
    np.testing.assert_array_equal(result.position[stationary], expected[1][stationary])
    np.testing.assert_array_equal(result.velocity[stationary], 0)
    np.testing.assert_array_equal(result.multiplier[~inputs['constraint_valid']], 0)
    for name, original in snapshot.items():
        np.testing.assert_array_equal(inputs[name], original, strict=True)
