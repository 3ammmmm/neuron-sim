"""Closed-form cable limits and an independent scalar force recurrence, then the kernel against the reference.

The kernel cases run the same sweep prefixes and closed forms through both NKI execution paths.
"""

import math
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pytest

from neuron_sim.cable.core.cable_tension_limit.reference import run
from neuron_sim.cable.core.cable_tension_limit.reference import run as reference
from tests.support.fixtures import assert_fields


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def along_x(values, dtype):
    return np.array([[[value, 0, 0] for value in values]], dtype=dtype)


@pytest.mark.parametrize(('weights', 'limit', 'rounds', 'final', 'tension', 'reaction'), [
    pytest.param([1, 1], 5, 3, [0, 4], 0, [0, 0], id='slack'),
    pytest.param([1, 1], 4, 1, [0, 4], 0, [0, 0], id='at-limit'),
    pytest.param([1, 1], 2, 0, [0, 4], 0, [0, 0], id='predict-only'),
    pytest.param([1, 1], 2, 4, [1, 3], 4, [0, 0], id='equal'),
    pytest.param([1, 3], 2, 1, [0.5, 2.5], 2, [0, 0], id='unequal'),
    pytest.param([0, 2], 1, 2, [0, 1], 6, [-6, 0], id='fixed-start'),
    pytest.param([2, 0], 1, 2, [3, 4], 6, [0, 6], id='fixed-end'),
    pytest.param([0, 0], 1, 2, [0, 4], 0, [0, 0], id='both-fixed'),
    pytest.param([1, 1], 0, 3, [2, 2], 8, [0, 0], id='zero-limit'),
])
def test_single_edge(dtype, weights, limit, rounds, final, tension, reaction):
    position = along_x([0, 4], dtype)
    result = run(position, np.zeros_like(position), weights, [[0, 1]], limit, 0, 0.5, rounds)
    expected = along_x(final, dtype)
    np.testing.assert_array_equal(result.predicted_position, position, strict=True)
    np.testing.assert_array_equal(result.position, expected, strict=True)
    np.testing.assert_array_equal(result.velocity, (expected - position) * 2, strict=True)
    np.testing.assert_array_equal(result.tension, np.array([[tension]], dtype=dtype), strict=True)
    np.testing.assert_array_equal(result.reaction, along_x(reaction, dtype), strict=True)


@pytest.mark.parametrize('limit', [0, 2])
def test_coincident(dtype, limit):
    position = along_x([2, 2], dtype)
    with np.errstate(all='raise'):
        result = run(position, np.zeros_like(position), [0, 1], [[1, 0]], limit, 0, 1, 3)
    np.testing.assert_array_equal(result.predicted_position, position)
    np.testing.assert_array_equal(result.position, position)
    for field in (result.velocity, result.tension, result.reaction):
        np.testing.assert_array_equal(field, 0)


def test_slack_tight_slack(dtype):
    position = along_x([0, 0.5], dtype)
    velocity = along_x([9, 0], dtype)
    for force, prediction, end, speed, tension in [(2, 1, 1, 1, 0), (4, 2.5, 2, 2, 2), (-8, 1, 1, -2, 0)]:
        result = run(position, velocity, [0, 1], [[0, 1]], 2, along_x([3, force], dtype), 0.5, 2)
        np.testing.assert_array_equal(result.predicted_position, along_x([0, prediction], dtype))
        np.testing.assert_array_equal(result.position, along_x([0, end], dtype))
        np.testing.assert_array_equal(result.velocity, along_x([0, speed], dtype))
        np.testing.assert_array_equal(result.tension, [[tension]])
        np.testing.assert_array_equal(result.reaction, along_x([-3 - tension, 0], dtype))
        position, velocity = result.position, result.velocity


@pytest.mark.parametrize(('rounds', 'tensions'), [(1, [1, 1.5]), (2, [0, 2.5]), (5, [0, 2.5])])
def test_release_within_sweep_sequence(dtype, rounds, tensions):
    position = along_x([0, 3, -1.5], dtype)
    result = run(position, np.zeros_like(position), [0, 1, 0], [[0, 1], [1, 2]], 2, 0, 1, rounds)
    np.testing.assert_array_equal(result.position, along_x([0, 0.5, -1.5], dtype))
    np.testing.assert_array_equal(result.velocity, along_x([0, -2.5, 0], dtype))
    np.testing.assert_array_equal(result.tension, [tensions])
    np.testing.assert_array_equal(result.reaction, along_x([-tensions[0], 0, -tensions[1]], dtype))


class Trace(NamedTuple):
    positions: np.ndarray
    multipliers: np.ndarray
    increments: np.ndarray
    support: np.ndarray


def scalar_chain(position, velocity, weights, edges, limits, force, step, rounds):
    coords = position.astype(float)
    for node, weight in enumerate(weights):
        if weight:
            for axis in range(3):
                speed = float(velocity[node, axis]) + step * float(weight) * float(force[node, axis])
                coords[node, axis] += step * speed
    positions = [coords.copy()]
    tensions = np.zeros(len(edges))
    multipliers = np.zeros((rounds + 1, len(edges)))
    increments = np.zeros((rounds, len(edges)))
    support = np.zeros((rounds, len(edges), *coords.shape))
    mobility = [float(weight) * step**2 for weight in weights]
    for sweep in range(rounds):
        for edge, (left, right) in enumerate(edges):
            distance = math.dist(coords[left], coords[right])
            compliance = mobility[left] + mobility[right]
            if not compliance:
                continue
            increment = (distance - float(limits[edge])) / compliance
            if increment < -tensions[edge]:
                increment = -tensions[edge]
            tensions[edge] += increment
            increments[sweep, edge] = increment * step**2
            if not distance:
                continue
            for axis in range(3):
                pull = increment * (coords[right, axis] - coords[left, axis]) / distance
                for node, load in ((left, pull), (right, -pull)):
                    if mobility[node]:
                        coords[node, axis] += mobility[node] * load
                    else:
                        support[sweep, edge, node, axis] = -load
        positions.append(coords.copy())
        multipliers[sweep + 1] = tensions * step**2
    return Trace(np.stack(positions), multipliers, increments, support)


def check32(name, actual, reference, magnitude=None, count=1):
    assert actual.shape == reference.shape and actual.dtype == np.float32
    if magnitude is None:
        magnitude = np.abs(reference)
    bound = 16 * np.finfo(np.float32).eps * count * (1 + magnitude)
    ratio = np.abs(actual - reference) / bound
    index = np.unravel_index(ratio.argmax(), ratio.shape)
    assert ratio[index] <= 1, (name, index, actual[index], reference[index], bound[index])


def check_sweeps(results, trace, position, weights, force, step):
    fixed = weights == 0
    external = np.where(fixed[..., None], -force.astype(float), 0)
    predicted = trace.positions[:, 0]
    previous = np.zeros_like(results[0].tension)
    for count, result in enumerate(results, 1):
        projected = trace.positions[:, count]
        current = trace.multipliers[:, count]
        tension = current / step**2
        displacement = projected - position
        support = trace.support[:, :count]
        reaction = external + support.sum(axis=(1, 2))
        for field in result:
            assert field.dtype == position.dtype and np.isfinite(field).all()
        assert np.all(result.tension >= 0)
        np.testing.assert_array_equal(result.predicted_position[fixed], position[fixed])
        np.testing.assert_array_equal(result.position[fixed], position[fixed])
        np.testing.assert_array_equal(result.velocity[fixed], 0)
        np.testing.assert_array_equal(result.reaction[~fixed], 0)
        np.testing.assert_array_equal(result.tension[tension == 0], 0)
        unloaded = ~support.any(axis=(1, 2, 4)) & fixed
        np.testing.assert_array_equal(result.reaction[unloaded], -force[unloaded])
        if position.dtype == np.float64:
            for actual, ref, field in zip(result, (predicted, projected, displacement / step, tension, reaction),
                                                ('qpos', 'qpos', 'qvel', 'qfrc_spring', 'qfrc_spring'), strict=True):
                segment = 'passive' if field == 'qfrc_spring' else 'step'
                assert_fields({field: actual}, {field: ref}, segment, dtype=np.float64)
            continue

        multiplier = result.tension * step**2
        prior = trace.multipliers[:, count - 1]
        accumulated = np.abs(trace.increments[:, :count]).sum(axis=1)
        check32('multiplier', multiplier, current, accumulated, count)
        check32('increment', multiplier - previous, trace.increments[:, count - 1],
                np.abs(current) + np.abs(prior), count)
        previous = multiplier
        check32('predicted_position', result.predicted_position, predicted)
        check32('position', result.position, projected)
        check32('projection', result.position - result.predicted_position, projected - predicted,
                np.abs(projected) + np.abs(predicted), count)
        check32('displacement', result.position - position, displacement, np.abs(projected) + np.abs(position), count)
        check32('velocity', result.velocity, displacement / step)
        check32('tension_sum', result.tension, tension, accumulated / step**2, count)
        check32('tension', result.tension, tension)
        check32('reaction', result.reaction, reaction, np.abs(external) + np.abs(support).sum(axis=(1, 2)), count)


@pytest.mark.parametrize(('nenv', 'rounds'), [(1, 1), (7, 2), (7, 5), (129, 2), (129, 5)])
def test_oblique_chain(dtype, nenv, rounds):
    rng = np.random.default_rng(1109)
    position, velocity, force = rng.uniform(-1, 1, (3, nenv, 5, 3)).astype(dtype)
    weights = rng.uniform(0.5, 2, (nenv, 5)).astype(dtype)
    weights[:, [0, 4]] = 0
    weights[::2, 2] = 0
    edges = np.array([[2, 1], [3, 4], [0, 1], [2, 3]])
    limits = rng.uniform(0.5, 1.5, (nenv, 4)).astype(dtype)
    inputs = (position, velocity, weights, edges, limits, force)
    saved = [array.copy() for array in inputs]
    expected = [scalar_chain(position[env], velocity[env], weights[env], edges, limits[env], force[env], 0.5, rounds)
                for env in range(nenv)]
    trace = Trace(*(np.stack(values) for values in zip(*expected, strict=True)))
    results = [run(*inputs, 0.5, count) for count in range(1, rounds + 1)]
    for original, current in zip(saved, inputs, strict=True):
        np.testing.assert_array_equal(current, original, strict=True)
    check_sweeps(results, trace, position, weights, force, 0.5)


def _compiled(args, folder):
    from neuron_sim.cable.core.cable_tension_limit import kernel as cable
    from tests.support import compiled

    kernel, data = cable.prepare(*args)
    chunks = []
    for batch, inputs in enumerate(kernel.batches(data)):
        artifacts = folder / str(batch)
        artifacts.mkdir(parents=True)
        neff, outputs = compiled.compile_trn2(kernel.function, *inputs, artifacts_dir=str(artifacts),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        count = min(128, data.nenv - 128 * batch)
        fields = []
        for name, output in zip(kernel.writes, outputs, strict=True):
            shape = getattr(data, name).shape[1:]
            physical = (*shape, 1) if name == 'tension' else shape
            assert output.shape == (128, 1, *physical)
            field = output[:count].reshape(count, *shape)
            fields.append(field[:, :len(args[3])] if name == 'tension' else field)
        chunks.append(fields)
    return cable.CableTensionLimit(*(np.concatenate(parts) for parts in zip(*chunks, strict=True)))


def _check(actual, expected, weights):
    fixed = np.broadcast_to(weights, expected.position.shape[:2]) == 0
    for name, got, ref in zip(expected._fields, actual, expected, strict=True):
        assert got.shape == ref.shape and got.dtype == ref.dtype == np.float32
        if not ref.size:
            continue
        finite = np.isfinite(ref)
        np.testing.assert_array_equal(np.isfinite(got), finite)
        np.testing.assert_array_equal(got[~finite], ref[~finite])
        ratio = np.zeros(ref.shape, np.float64)
        values = ref[finite].astype(np.float64)
        ratio[finite] = np.abs(got[finite] - values) / (np.abs(values) + 1)
        index = tuple(map(int, np.unravel_index(ratio.argmax(), ratio.shape)))
        assert ratio[index] <= 16 * np.finfo(np.float32).eps, (name, index, got[index], ref[index])
        if name in ('predicted_position', 'position', 'velocity'):
            np.testing.assert_array_equal(got[fixed], ref[fixed])
        elif name == 'reaction':
            np.testing.assert_array_equal(got[~fixed], ref[~fixed])
            np.testing.assert_array_equal(got[ref == 0], 0)
        else:
            assert np.all(got[finite] >= 0)
            np.testing.assert_array_equal(got[ref == 0], 0)
    inactive = np.all(expected.tension == 0, axis=1)
    for got, ref in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(got[inactive], ref[inactive])


@pytest.fixture(params=['level1', pytest.param('level2', marks=pytest.mark.compiled)])
def solve(request, tmp_path, monkeypatch):
    from neuron_sim.cable.core.cable_tension_limit import kernel as cable

    frame = 0

    def execute(*args):
        nonlocal frame
        frame += 1
        expected = reference(*args)
        actual = cable.run(*args) if request.param == 'level1' else _compiled(args, tmp_path / str(frame))
        _check(actual, expected, args[2])
        return actual

    return execute


def _along_x(values):
    result = np.zeros((1, len(values), 3), np.float32)
    result[0, :, 0] = values
    return result


@pytest.mark.simulator
@pytest.mark.parametrize(('rounds', 'tension'), [(1, [1, 1.5]), (2, [0, 2.5]), (3, [0, 2.5])])
def test_release(solve, rounds, tension):
    position = _along_x([0, 3, -1.5])
    result = solve(position, np.zeros_like(position), [0, 1, 0], [[0, 1], [1, 2]], 2, 0, 1, rounds)
    np.testing.assert_array_equal(result.tension, [tension])
    np.testing.assert_array_equal(result.reaction, _along_x([-tension[0], 0, -tension[1]]))
    np.testing.assert_array_equal(result.position, _along_x([0, 0.5, -1.5]))


@pytest.mark.simulator
def test_continuous_switch(solve):
    position, velocity = _along_x([0, 0.5]), _along_x([9, 0])
    for force, tension, end, speed in ((2, 0, 1, 1), (4, 2, 2, 2), (-8, 0, 1, -2)):
        result = solve(position, velocity, [0, 1], [[0, 1]], 2, _along_x([3, force]), 0.5, 2)
        np.testing.assert_array_equal(result.tension, [[tension]])
        np.testing.assert_array_equal(result.position, _along_x([0, end]))
        np.testing.assert_array_equal(result.velocity, _along_x([0, speed]))
        position, velocity = result.position, result.velocity


@pytest.mark.simulator
def test_no_edges(solve):
    position = _along_x([0, 1])
    result = solve(position, _along_x([1, 2]), [0, 2], np.empty((0, 2), np.int32), 0, 4, 0.25, 3)
    assert result.tension.shape == (1, 0)
    np.testing.assert_array_equal(result.position, [[[0, 0, 0], [2, 0.5, 0.5]]])


@pytest.mark.simulator
def test_oblique_loaded_support(solve):
    position = np.array([[[1, 2, 3], [4, 6, 3], [5, 6, 7]]], np.float32)
    velocity = np.array([[[3, 4, 0], [0, -1, 2], [1, 2, -1]]], np.float32)
    solve(position, velocity, [0, 1.5, 2], [[1, 2], [0, 1]], [2, 3], [1, 2, 3], 0.3, 2)


@pytest.mark.simulator
@pytest.mark.parametrize('rounds', [0, 1, 2])
def test_mixed_rows(solve, rounds):
    position = np.repeat(_along_x([0, 4]), 7, axis=0)
    position[4, 1] = position[4, 0]
    weights = [[1, 3], [0, 2], [2, 0], [0, 0], [1, 1], [1, 1], [1, 1]]
    limits = [[2], [1], [1], [1], [0], [4], [0]]
    result = solve(position, np.zeros_like(position), weights, [[0, 1]], limits, 0, 0.5, rounds)
    np.testing.assert_array_equal(result.tension[:, 0], [2, 6, 6, 0, 0, 0, 8] if rounds else np.zeros(7))


@pytest.mark.simulator
def test_nonfinite_isolation(solve):
    position = np.repeat(_along_x([0, 4, 2]), 7, axis=0)
    force = np.ones_like(position)
    force[1, 0, 2] = np.inf
    force[2, 1, 1] = -np.inf
    force[3, 2, 1] = np.nan
    force[4, 1, 0] = np.nan
    force[5, 2, 0] = -np.inf
    force[6, 1] = [np.inf, 0, 0]
    result = solve(position, np.zeros_like(position), [0, 1, 2], [[0, 1]], 2, force, 0.5, 1)
    bad = np.any(~np.isfinite(result.position) | ~np.isfinite(result.reaction), axis=(1, 2))
    np.testing.assert_array_equal(np.flatnonzero(bad), [1, 2, 3, 4, 5, 6])


@pytest.mark.simulator
@pytest.mark.parametrize(('nenv', 'rounds'), [(1, 1), (7, 1), (7, 2), *((129, count) for count in range(1, 6))])
def test_shared_sweep_prefix(solve, nenv, rounds):
    rng = np.random.default_rng(1109)
    position, velocity, force = rng.uniform(-1, 1, (3, nenv, 5, 3)).astype(np.float32)
    weights = rng.uniform(0.5, 2, (nenv, 5)).astype(np.float32)
    weights[:, [0, 4]] = 0
    weights[::2, 2] = 0
    edges = np.array([[2, 1], [3, 4], [0, 1], [2, 3]])
    limits = rng.uniform(0.5, 1.5, (nenv, 4)).astype(np.float32)
    solve(position, velocity, weights, edges, limits, force, 0.5, rounds)
