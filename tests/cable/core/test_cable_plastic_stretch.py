"""Closed-form axial return and independent node-by-node load checks, then fresh NKI and compiled launches with independent history streams."""

import math
from collections import Counter
from itertools import count
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.cable.core.cable_plastic_stretch import reference as numpy_ref
from neuron_sim.cable.core.cable_plastic_stretch.reference import run
from tests.support.compiled import fresh


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def axial(length, dtype):
    return np.array([[[0, 0, 0], [length, 0, 0]]], dtype=dtype)


@pytest.mark.parametrize(('length', 'threshold', 'hardening', 'trial', 'permanent', 'tension'), [
    pytest.param(0.75, 2, 4, 0, 0, 0, id='slack'),
    pytest.param(1.25, 2, 4, 1, 0, 1, id='elastic'),
    pytest.param(1.5, 2, 4, 2, 0, 2, id='at-yield'),
    pytest.param(2.5, 2, 4, 6, 0.5, 4, id='hardening'),
    pytest.param(2.5, 2, 0, 6, 1, 2, id='perfect'),
    pytest.param(2.5, 0, 0, 6, 1.5, 0, id='free-flow'),
])
def test_single(dtype, length, threshold, hardening, trial, permanent, tension):
    result = run(axial(length, dtype), [[0, 1]], 1, 4, threshold, hardening, 0)
    for field, expected in zip(result[:7], (length, trial, permanent > 0, permanent, 1 + permanent,
                                           tension / 4, tension), strict=True):
        np.testing.assert_array_equal(field, np.array([[expected]], bool if type(expected) is bool else dtype),
                                      strict=True)
    np.testing.assert_array_equal(result.no_response, [[False]], strict=True)
    np.testing.assert_array_equal(result.force_start, [[[tension, 0, 0]]])
    np.testing.assert_array_equal(result.force_end, [[[-tension, 0, 0]]])
    np.testing.assert_array_equal(result.node_force, [[[tension, 0, 0], [-tension, 0, 0]]])


def test_unload_and_reload(dtype):
    history = np.zeros((1, 1), dtype=dtype)
    for length, trial, yielded, permanent, tension in [
        (2.5, 6, True, 0.5, 4), (2, 2, False, 0.5, 2), (1.5, 0, False, 0.5, 0),
        (1.25, 0, False, 0.5, 0), (0, 0, False, 0.5, 0), (2.25, 3, False, 0.5, 3),
        (2.5, 4, False, 0.5, 4), (3, 6, True, 0.75, 5), (3, 5, False, 0.75, 5),
    ]:
        history.flags.writeable = False
        result = run(axial(length, dtype), [[0, 1]], 1, 4, 2, 4, history)
        np.testing.assert_array_equal(result.trial_tension, [[trial]])
        np.testing.assert_array_equal(result.yielded, [[yielded]])
        np.testing.assert_array_equal(result.no_response, [[length == 0]])
        np.testing.assert_array_equal(result.plastic_stretch, [[permanent]])
        np.testing.assert_array_equal(result.rest_length, [[1 + permanent]])
        np.testing.assert_array_equal(result.tension, [[tension]])
        np.testing.assert_array_equal(result.node_force, [[[tension, 0, 0], [-tension, 0, 0]]])
        history = result.plastic_stretch


def test_zero_strength_has_no_residual_load(dtype):
    position = np.zeros((2, 2, 3), dtype=dtype)
    position[:, 1, 0] = [1.83, 1.8]
    result = run(position, [[0, 1]], 0.3, 3, 0, 0, 0.1)
    np.testing.assert_array_equal(result.yielded, True)
    np.testing.assert_array_equal(result.elastic_stretch, 0)
    np.testing.assert_array_equal(result.tension, 0)
    np.testing.assert_array_equal(result.node_force, 0)


def test_reference_no_response(dtype):
    position = np.array([[[0, 0, 0], [0, 0, 0], [4, 0, 0], [8, 0, 0]]], dtype=dtype)
    history = np.array([[0.25, 0.5, 0.75]], dtype=dtype)
    with np.errstate(all='raise'):
        result = run(position, [[0, 1], [1, 2], [2, 3]], 1, [4, 0, 4], 0, 0, history, [True, True, False])
    np.testing.assert_array_equal(result.no_response, [[True, True, True]], strict=True)
    np.testing.assert_array_equal(result.plastic_stretch, history, strict=True)
    np.testing.assert_array_equal(result.rest_length, 1 + history, strict=True)
    for field in (result.trial_tension, result.yielded, result.elastic_stretch, result.tension,
                  result.force_start, result.force_end, result.node_force):
        np.testing.assert_array_equal(field, 0)


def test_shared_node(dtype):
    position = np.array([[[0, 0, 0], [2.5, 0, 0], [2.5, 3, 0], [2.5, 0, 2]]], dtype=dtype)
    result = run(position, [[1, 2], [0, 1], [1, 3]], [2, 1, 1], [2, 4, 8], [5, 2, 2], [0, 4, 0], [0, 0, 0.5])
    np.testing.assert_array_equal(result.plastic_stretch, [[0, 0.5, 0.75]])
    np.testing.assert_array_equal(result.tension, [[2, 4, 2]])
    np.testing.assert_array_equal(result.node_force, [[[4, 0, 0], [-4, 2, 2], [0, -2, 0], [0, 0, -2]]])


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_series(dtype, nenv):
    rng = np.random.default_rng(1509)
    edges = np.array([[2, 3], [1, 0], [1, 2], [4, 3]])
    position = rng.uniform(-1, 1, (nenv, 6, 3)).astype(dtype)
    history = rng.uniform(0, 0.4, (nenv, len(edges))).astype(dtype)
    material = np.array([[0.7, 1.25, 0.25, 0.5], [1, 2, 0.75, 0],
                         [0.5, 3, 1, 1.5], [1.25, 1, 0.5, 2]], dtype=dtype)
    valid = rng.random(history.shape) > 0.1
    result = run(position, edges, *material.T, history, valid)
    expected = np.zeros((6, nenv, len(edges)))
    lengths, trials, permanent, rests, elastic, tensions = expected
    loads = np.zeros((nenv, len(edges), 3))
    nodes = np.zeros_like(position, dtype=float)
    magnitude = np.zeros_like(nodes)
    near = 0
    for env, points in enumerate(position.astype(float)):
        for edge, (start, end) in enumerate(edges):
            reference, stiffness, limit, slope = material[edge].tolist()
            previous = float(history[env, edge])
            length = math.dist(points[start], points[end])
            lengths[env, edge] = length
            total = length - reference
            trial = stiffness * max(total - previous, 0) if valid[env, edge] else 0
            trials[env, edge] = trial
            threshold = limit + slope * previous
            near += int(abs(trial - threshold) < 16 * np.finfo(dtype).eps * (threshold + 1))
            assert result.yielded[env, edge] == (trial > threshold)
            if trial > threshold:
                plastic = (stiffness * total - limit) / (stiffness + slope)
                tension = limit + slope * plastic
            else:
                plastic, tension = previous, trial
            permanent[env, edge] = plastic
            rests[env, edge] = reference + plastic
            elastic[env, edge] = tension / stiffness
            tensions[env, edge] = tension
            force = (points[end] - points[start]) * (tension / length)
            loads[env, edge] = force
            nodes[env, start] += force
            nodes[env, end] -= force
            magnitude[env, [start, end]] += abs(force)

    assert near == 0
    np.testing.assert_array_equal(result.no_response, ~valid, strict=True)
    np.testing.assert_array_equal(result.plastic_stretch[~valid], history[~valid], strict=True)
    np.testing.assert_array_equal(result.tension[tensions == 0], 0)
    for name, target, scale in [
        ('length', lengths, lengths), ('trial_tension', trials, (lengths + material[:, 0] + history) * material[:, 1]),
        ('plastic_stretch', permanent, permanent), ('rest_length', rests, rests),
        ('elastic_stretch', elastic, lengths + rests), ('tension', tensions, (lengths + rests) * material[:, 1]),
        ('force_start', loads, abs(loads)), ('force_end', -loads, abs(loads)), ('node_force', nodes, magnitude),
    ]:
        actual = getattr(result, name)
        assert actual.dtype == dtype and actual.shape == target.shape
        ratio = abs(actual - target) / (16 * np.finfo(dtype).eps * (scale + 1))
        assert ratio.max() <= 1


BOUND = 16 * np.finfo(np.float32).eps


@pytest.fixture(params=[pytest.param('level1', marks=pytest.mark.simulator),
                        pytest.param('level2', marks=pytest.mark.compiled)])
def launch(request, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.cable.core.cable_plastic_stretch import kernel as cable

    if request.param == 'level1':
        return cable.run
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    compiler = fresh()
    launches = count()

    def compiled(position, edges, reference, stiffness, threshold, slope, history, valid):
        nenv, nnode, _ = position.shape
        kernel = cable.build(edges, nnode)
        assert kernel.writes == numpy_ref.PlasticStretch._fields
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        data = SimpleNamespace(nenv=nenv, position=position, reference_length=reference, stiffness=stiffness,
                               yield_tension=threshold, hardening=slope, plastic_stretch=history, valid=valid)
        batches = []
        for args in kernel.batches(data):
            folder = tmp_path / str(next(launches))
            folder.mkdir()
            neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            size = Path(neff).stat().st_size
            counts = Counter()
            for line in (folder / 'sg00/instruction_stats.txt').read_text().splitlines():
                cells = [cell.strip() for cell in line.split('│')]
                if len(cells) >= 3 and cells[2].isdigit():
                    counts[cells[1]] += int(cells[2])
            assert size > 0 and counts['TENSOR_TENSOR'] > 0
            batch = []
            for name, array in zip(kernel.writes, outputs, strict=True):
                rows = nnode if name == 'node_force' else len(edges)
                width = 3 if name in ('node_force', 'force_start', 'force_end') else 1
                assert array.shape == (128, 1, rows, width)
                if name in ('yielded', 'no_response'):
                    assert array.dtype == np.int32 and np.all((array == 0) | (array == 1))
                    array = array.astype(bool)
                else:
                    assert array.dtype == np.float32
                batch.append(array[:, 0] if width == 3 else array[:, 0, :, 0])
            batches.append(batch)
        assert len(batches) == (nenv + 127) // 128
        return cable.PlasticStretch(*(np.concatenate(parts)[:nenv] for parts in zip(*batches, strict=True)))

    return compiled


def _check(actual, expected, edges, material, history, previous, step):
    reference, stiffness, threshold, slope = material
    limit = threshold + slope * previous
    near = np.count_nonzero(abs(expected.trial_tension - limit) < BOUND * (limit + 1))
    assert near <= limit.size * .01
    assert actual._fields == expected._fields
    unchanged = ~expected.yielded
    np.testing.assert_array_equal(actual.plastic_stretch[unchanged], history[unchanged], strict=True)
    for name in ('trial_tension', 'elastic_stretch', 'tension', 'force_start', 'force_end'):
        np.testing.assert_array_equal(getattr(actual, name)[expected.no_response], 0)
    magnitude = np.zeros_like(expected.node_force, dtype=float)
    for index, (start, end) in enumerate(edges):
        magnitude[:, [start, end]] += abs(expected.force_start[:, index, None].astype(float))
    length = expected.length.astype(float)
    scales = {'trial_tension': (length + reference + previous) * stiffness,
              'elastic_stretch': length + expected.rest_length,
              'tension': (length + expected.rest_length) * stiffness, 'node_force': magnitude}
    for name, value, target in zip(expected._fields, actual, expected, strict=True):
        assert value.shape == target.shape and value.dtype == target.dtype
        if target.dtype == bool:
            np.testing.assert_array_equal(value, target, strict=True)
            continue
        target = target.astype(float)
        bound = BOUND * (scales.get(name, abs(target)) + 1) * (step if name in scales else 1)
        ratio = np.abs(value - target) / bound
        assert ratio.max() <= 1, (name, np.unravel_index(ratio.argmax(), ratio.shape))


def _frames(launch, frames, edges, parameters, initial=0, valid=True):
    shape = (len(frames[0]), len(edges))
    material = tuple(np.broadcast_to(np.asarray(param, np.float32), shape) for param in parameters)
    valid = np.broadcast_to(valid, shape)
    previous = np.broadcast_to(np.asarray(initial, np.float32), shape)
    history = previous.copy()
    for step, position in enumerate(frames, 1):
        history.flags.writeable = False
        snapshot = position.copy()
        expected = numpy_ref.run(position, edges, *material, previous, valid)
        actual = launch(position, edges, *material, history, valid)
        np.testing.assert_array_equal(position, snapshot, strict=True)
        _check(actual, expected, edges, material, history, previous, step)
        history, previous = actual.plastic_stretch, expected.plastic_stretch
        yield actual


def test_load_unload_retighten(launch):
    frames = [np.array([[[0, 0, 0], [length, 0, 0]]], np.float32) for length in (2.5, 1.25, 2.25)]
    for result, tension, yielded in zip(_frames(launch, frames, [[0, 1]], (1, 4, 2, 4)),
                                        (4, 0, 3), (True, False, False), strict=True):
        assert result.yielded.item() == yielded
        assert abs(result.plastic_stretch.item() - .5) <= BOUND * 1.5
        np.testing.assert_array_equal(result.node_force[0, :, 0], [tension, -tension])


def test_fixed_support_and_junction(launch):
    position = np.array([[[0, 0, 0], [2.5, 0, 0], [2.5, 3, 0], [2.5, 0, 2], [7, 8, 9]]], np.float32)
    parameters = ([2, 1, 1], [2, 4, 8], [5, 2, 2], [0, 4, 0])
    result, = _frames(launch, [position], [[1, 2], [0, 1], [1, 3]], parameters, [0, 0, .5])
    np.testing.assert_array_equal(result.node_force[0], [[4, 0, 0], [-4, 2, 2], [0, -2, 0], [0, 0, -2], [0, 0, 0]])


def test_two_fixed_ends(launch):
    frames = []
    for middle in (2.5, 1.25, 3):
        position = np.zeros((64, 3, 3), np.float32)
        position[:, 1, 0] = middle
        position[:, 2, 0] = 4
        frames.append(position)
    initial = np.arange(64, dtype=np.float32)[:, None] / 128
    results = _frames(launch, frames, [[0, 1], [1, 2]], (1, 4, 2, 4), initial)
    for result, loads in zip(results, ([4, -2, -2], [0, 4.5, -4.5], [5, -5, 0]), strict=True):
        np.testing.assert_array_equal(result.node_force[0, :, 0], loads)


def test_kernel_no_response(launch):
    position = np.zeros((7, 5, 3), np.float32)
    position[:, 2:, 1] = [3, 6, 9]
    edges = [[0, 1], [1, 2], [2, 3], [3, 4]]
    history = np.arange(28, dtype=np.float32).reshape(7, 4) / 32
    result, = _frames(launch, [position], edges, (1, [4, 4, 0, 5], 1, [1, 0, 0, 2]), history,
                      [True, False, True, True])
    np.testing.assert_array_equal(result.no_response[:, :3], True)
    np.testing.assert_array_equal(result.node_force[:, :3], 0)


def test_free_flow_and_perfect_plasticity(launch):
    position = np.zeros((7, 3, 3), np.float32)
    position[:, 1:, 2] = [2.3, 5.1]
    result, = _frames(launch, [position], [[2, 1], [1, 0]], (.7, [3.7, 4], [0, 2], 0), .1)
    np.testing.assert_array_equal(result.yielded, True)
    np.testing.assert_array_equal(result.tension[:, 0], 0)


def test_yield_equality_and_tail(launch):
    position = np.zeros((129, 2, 3), np.float32)
    position[:, 1, 0] = 1 + np.arange(129) / 128
    result, = _frames(launch, [position], [[1, 0]], (1, 4, 2, 4))
    np.testing.assert_array_equal(result.yielded[:, 0], np.arange(129) > 64)
    np.testing.assert_array_equal(result.node_force[-1, :, 0], [3, -3])


def test_heterogeneous_series(launch):
    rng = np.random.default_rng(1509)
    edges = [[2, 3], [1, 0], [1, 2], [4, 3]]
    position = rng.uniform(-1, 1, (129, 6, 3)).astype(np.float32)
    history = rng.uniform(0, .4, (129, 4)).astype(np.float32)
    parameters = ([.7, 1, .5, 1.25], [1.25, 2, 3, 1], [.25, .75, 1, .5], [.5, 0, 1.5, 2])
    result, = _frames(launch, [position], edges, parameters, history, rng.random(history.shape) > .1)
    assert result.yielded.any() and result.no_response.any()
    np.testing.assert_array_equal(result.node_force[:, 5], 0)
