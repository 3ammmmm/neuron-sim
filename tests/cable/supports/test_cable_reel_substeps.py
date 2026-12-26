"""Closed-form drum paths and an independent scalar force-space replay.

Check all drum histories and committed states on both execution paths.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.cable.supports.cable_reel_substeps import static
from neuron_sim.cable.supports.cable_reel_substeps import reference as reel
from neuron_sim.cable.supports.cable_winch import reference as cable_winch
from neuron_sim.cable.supports.cable_reel_substeps.reference import run as reference


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def line(dtype, command, *, force=2, substeps=4, iterations=3, **kwargs):
    position = np.array([[[0, 0, 0], [2, 0, 0]]], dtype=dtype)
    return reel.run(position, np.zeros_like(position), [0, 1], [[0, 1]], 2, command, 1, 2.5,
                    [[0, 0, 0], [force, 0, 0]], substeps, substeps, iterations, **kwargs)


def history(result, lengths, tensions, works):
    for field, expected in [(result.length_history, lengths), (result.change_history, np.diff([2, *lengths])),
                            (result.tension_history, tensions), (result.work_history, works)]:
        values = np.array(expected, dtype=result.position.dtype)[None, :, None]
        np.testing.assert_array_equal(field, values, strict=True)
    np.testing.assert_array_equal(result.work, [[sum(works)]])
    np.testing.assert_array_equal(result.actual_change, [[lengths[-1] - 2]])
    np.testing.assert_array_equal(result.length, [[lengths[-1]]])
    np.testing.assert_array_equal(result.tension, [[tensions[-1]]])


@pytest.mark.parametrize('iterations', [1, 2, 5])
def test_reference_reverse(dtype, iterations):
    result = line(dtype, [1, 2], iterations=iterations)
    history(result, [1.5, 1, 1.5, 2], [2.5, 2, 1, 2], [1.25, 1, -0.5, -1])
    np.testing.assert_array_equal(result.velocity[0, :, 0], [0, 0.5])
    np.testing.assert_array_equal(result.reaction[0, :, 0], [-2, 0])


def test_sample_before_clipping(dtype):
    result = line(dtype, [0, 4])
    history(result, [1, 1, 2, 2.5], [3, 1, 1, 2.5], [3, 0, -1, -1.25])


def test_off_grid_reversal(dtype):
    result = line(dtype, [1.25, 2.5], knot_times=[0.375, 1])
    history(result, [1.5, 1.5, 2, 2.5], [2.5, 1.5, 1.5, 2], [1.25, 0, -0.75, -1])


def test_slack_tight_slack(dtype):
    result = line(dtype, [2.5, 2, 1.5, 2.5], force=0)
    history(result, [2.5, 2, 1.5, 2.5], [0, 0, 0.5, 0], [0, 0, 0.25, 0])
    np.testing.assert_array_equal(result.position[0, :, 0], [0, 1])


def test_slack_after_take_up(dtype):
    result = line(dtype, [1, 3], force=0)
    history(result, [1.5, 1, 2, 2.5], [0.5, 0, 0, 0], [0.25, 0, 0, 0])
    np.testing.assert_array_equal(result.position, 0)
    np.testing.assert_array_equal(result.velocity[0, :, 0], [0, -0.5])


def test_reference_no_sweeps(dtype):
    result = line(dtype, [1], iterations=0)
    history(result, [1.75, 1.5, 1.25, 1], [0]*4, [0]*4)
    np.testing.assert_array_equal(result.position[0, :, 0], [0, 22])
    np.testing.assert_array_equal(result.velocity[0, :, 0], [0, 8])


@pytest.mark.parametrize('speed', [-4, -0.5, 0, 2])
def test_single_step(dtype, speed):
    position = np.array([[[0, 0, 0], [2, 0, 0], [3, 1, 0]]], dtype=dtype)
    inputs = (position, position / 4, [0, 1, 0.5], [[0, 1], [1, 2]], 2)
    params = (1, 2.5, [1, 0, 0], 0.5)
    result = reel.run(*inputs, 2 + speed / 2, *params, 1, 3)
    expected = cable_winch.run(*inputs, speed, *params, 3)
    for name in expected._fields:
        np.testing.assert_array_equal(getattr(result, name), getattr(expected, name), strict=True)


def test_reference_fixed_pair(dtype):
    position = np.array([[[0, 0, 0], [3, 2, 1]]], dtype=dtype)
    with np.errstate(all='raise'):
        result = reel.run(position, position, 0, [[0, 1]], 2, [1, 2], 1, 3, position, 1, 4, 5)
    history(result, [1.5, 1, 1.5, 2], [0]*4, [0]*4)
    np.testing.assert_array_equal(result.position, position, strict=True)
    np.testing.assert_array_equal(result.velocity, 0)
    np.testing.assert_array_equal(result.reaction, -position, strict=True)
    np.testing.assert_array_equal(result.no_response, [[True]])


def replay(position, velocity, weights, edges, initial, command, lower, upper, force, step, steps, rounds, times):
    previous = initial.copy()
    records = []
    increments = np.zeros((steps, len(edges)))
    for index in range(1, steps + 1):
        lengths = np.array([np.interp(index / steps, [0, *times], [start, *path])
                            for start, path in zip(initial, command, strict=True)])
        lengths = np.minimum(upper, np.maximum(lower, lengths))
        predicted = position + step * velocity + step**2 * weights[:, None] * force
        predicted[weights == 0] = position[weights == 0]
        tension = np.zeros(len(edges))
        balance = -force.copy()
        for _ in range(rounds):
            for edge, (start, end) in enumerate(edges):
                span = predicted[end] - predicted[start]
                distance = math.hypot(*span)
                compliance = (weights[start] + weights[end]) * step**2
                if not compliance:
                    continue
                delta = max(-tension[edge], (distance - lengths[edge]) / compliance)
                tension[edge] += delta
                increments[index - 1, edge] += abs(delta)
                pull = delta * span / distance if distance else np.zeros(3)
                for node, load in ((start, pull), (end, -pull)):
                    predicted[node] += step**2 * weights[node] * load
                    balance[node] -= load
        balance[weights > 0] = 0
        velocity = (predicted - position) / step
        position = predicted
        change = lengths - previous
        records.append((lengths, change, tension, -change * tension))
        previous = lengths
    paths = np.array(records).transpose(1, 0, 2)
    outputs = (lengths, lengths - initial, tension, paths[3].sum(axis=0), balance, position, velocity,
               np.all(weights[edges] == 0, axis=1), *paths)
    return outputs, increments


@pytest.mark.parametrize(('batch', 'steps', 'rounds'), [(1, 1, 3), (7, 4, 1), (129, 3, 5)])
def test_shared_chain(dtype, batch, steps, rounds):
    rng = np.random.default_rng(54054)
    edges = np.array([[0, 1], [1, 2], [2, 3]])
    shape = (batch, 4, 3)
    position = rng.uniform(-0.1, 0.1, shape)
    position[..., 0] += np.arange(4) * 0.375
    weights = rng.choice([0.5, 1, 2], size=shape[:2])
    weights[:, 0] = 0
    weights[::3, 1] = 0
    weights[1::2, -1] = 0
    times = [0.25, 0.75, 1]
    arrays = [position, rng.uniform(-0.1, 0.1, shape), weights, rng.uniform(0.3, 0.5, (batch, 3)),
              rng.uniform(0.125, 0.625, (batch, 3, 3)), np.full((batch, 3), 0.25),
              np.full((batch, 3), 0.5), rng.uniform(-0.125, 0.125, shape)]
    inputs = [array.astype(dtype) for array in arrays]
    for array in inputs:
        array.flags.writeable = False
    result = reel.run(*inputs[:3], edges, *inputs[3:], steps * 0.5, steps, rounds, times)
    assert static.BINDING is reel.BINDING and static.BINDING.writes == result._fields
    references = []
    for env in range(batch):
        row = [array[env].astype(np.float64) for array in inputs]
        references.append(replay(*row[:3], edges, *row[3:], 0.5, steps, rounds, times))
    outputs, increments = zip(*references, strict=True)
    for name, actual, values in zip(result._fields, result, zip(*outputs, strict=True), strict=True):
        expected = np.stack(values)
        if name == 'no_response':
            np.testing.assert_array_equal(actual, expected, strict=True)
            continue
        assert actual.dtype == dtype and actual.shape == expected.shape
        scale = 1 + abs(expected)
        if dtype == np.float32 and name in ('tension', 'tension_history'):
            scale = rounds * (1 + np.stack(increments))
            if name == 'tension':
                scale = scale[:, -1]
        ratio = abs(actual.astype(np.float64) - expected) / (16 * np.finfo(dtype).eps * scale)
        assert ratio.max() <= 1, name
    fixed = weights == 0
    np.testing.assert_array_equal(result.position[fixed], inputs[0][fixed], strict=True)
    np.testing.assert_array_equal(result.velocity[fixed], 0)
    np.testing.assert_array_equal(result.reaction[~fixed], 0)
    for field in (result.tension_history, result.work_history):
        np.testing.assert_array_equal(field.transpose(0, 2, 1)[result.no_response], 0)


@pytest.mark.parametrize(('command', 'kwargs'), [
    ([], {}), ([np.nan], {}), ([1], {'substeps': 0}), ([2], {'substeps': True}),
    ([1, 2], {'knot_times': [0, 1]}), ([1, 2], {'knot_times': [1, 1]}), ([1], {'knot_times': [0.75]}),
])
def test_invalid_path(dtype, command, kwargs):
    with pytest.raises(ValueError):
        line(dtype, command, **kwargs)


def _compiled(args, folder):
    from neuron_sim.cable.supports.cable_reel_substeps import kernel as reel
    from tests.support import compiled

    model, data = reel.bind(*args)
    kernel = reel.build(model)
    assert kernel.sbuf_peak <= 212984
    chunks = {name: [] for name in kernel.writes}
    for batch, inputs in enumerate(kernel.batches(data)):
        artifacts = folder / str(batch)
        artifacts.mkdir()
        neff, outputs = compiled.compile_trn2(kernel.function, *inputs, artifacts_dir=str(artifacts),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        for name, output in zip(kernel.writes, outputs, strict=True):
            host = getattr(data, name)
            assert output.shape[:2] == (128, 1) and output.dtype == np.float32
            if name == 'no_response':
                assert np.isin(output, [0, 1]).all()
            chunks[name].append(output.reshape(128, *host.shape[1:]).astype(host.dtype))
    result = data.replace(**{name: np.concatenate(parts)[:data.nenv] for name, parts in chunks.items()})
    return reel.unpack(model, result)


def _check(actual, expected, weights):
    assert actual._fields == expected._fields
    fixed = np.broadcast_to(weights, expected.position.shape[:2]) == 0
    for name, got, ref in zip(expected._fields, actual, expected, strict=True):
        assert got.shape == ref.shape and got.dtype == ref.dtype
        if name == 'no_response':
            np.testing.assert_array_equal(got, ref)
            continue
        assert got.dtype == np.float32 and np.isfinite(got).all() and np.isfinite(ref).all()
        error = np.abs(got.astype(np.float64) - ref)
        ratio = error / ((np.abs(ref.astype(np.float64)) + 1) * (16 * np.finfo(np.float32).eps))
        assert ratio.max(initial=0) <= 1, name
        if name in ('position', 'velocity'):
            np.testing.assert_array_equal(got[fixed], ref[fixed])
        elif name == 'reaction':
            np.testing.assert_array_equal(got[~fixed], ref[~fixed])
        else:
            mask = expected.no_response if ref.ndim == 2 else expected.no_response[:, None, :]
            exact = np.broadcast_to(mask, ref.shape) | (ref == 0)
            np.testing.assert_array_equal(got[exact], ref[exact])


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def solve(request, tmp_path, monkeypatch):
    from neuron_sim.cable.supports.cable_reel_substeps import kernel as reel

    def execute(*args):
        expected = reference(*args)
        actual = reel.run(*args) if request.param == 'nki' else _compiled(args, tmp_path)
        _check(actual, expected, args[2])
        return actual

    return execute


def _line(values):
    position = np.zeros((1, len(values), 3), np.float32)
    position[0, :, 0] = values
    return position


def test_kernel_reverse(solve):
    result = solve(_line([0, 2]), _line([7, 0]), [0, 1], [[0, 1]], 2, [1, 2], 1, 2.5, _line([0, 2]), 4, 4, 2)
    np.testing.assert_array_equal(result.length_history.ravel(), [1.5, 1, 1.5, 2])
    np.testing.assert_array_equal(result.tension_history.ravel(), [2.5, 2, 1, 2])
    np.testing.assert_array_equal(result.work_history.ravel(), [1.25, 1, -.5, -1])
    assert result.actual_change.item() == 0 and result.work.item() == .75


def test_clip_after_sampling(solve):
    result = solve(_line([0, 2]), _line([0, 0]), [0, 1], [[0, 1]], 2, [0, 4], 1, 2.5, _line([0, 2]), 4, 4, 1)
    np.testing.assert_array_equal(result.length_history.ravel(), [1, 1, 2, 2.5])
    np.testing.assert_array_equal(result.work_history.ravel(), [3, 0, -1, -1.25])


def test_nonuniform_slack(solve):
    result = solve(_line([0, 2]), _line([0, 0]), [0, 1], [[0, 1]], 2, [1.25, 2.5], 1, 3,
                   _line([0, .5]), 4, 4, 1, [.375, 1])
    np.testing.assert_array_equal(result.length_history.ravel(), [1.5, 1.5, 2, 2.5])
    assert result.tension_history[0, 0, 0] > 0 and result.tension_history[0, 2, 0] == 0


def test_shared_node_release(solve):
    result = solve(_line([0, 3, -1.5]), _line([0, 0, 0]), [0, 1, 0], [[0, 1], [1, 2]], 2,
                   [[2, 1.5], [2, 2.5]], 1, 3, 0, 2, 2, 2)
    np.testing.assert_array_equal(result.tension_history[0, 0], [0, 2.5])


def test_oblique(solve):
    position = np.array([[[1, 2, 3], [4, 6, 3], [5, 6, 7]]], np.float32)
    solve(position, _line([1, -1, 2]), [0, 1.5, 2], [[1, 2], [0, 1]], [3, 4], [[2, 3], [3, 2]],
          1, 5, [1, 2, 3], 1, 2, 2)


def test_kernel_no_sweeps(solve):
    result = solve(_line([0, 2]), _line([3, 1]), [0, 2], [[0, 1]], 2, 1, 0, 3, _line([1, 2]), .75, 3, 0)
    assert result.position[0, 1, 0] > 2 and result.work.item() == 0


def test_kernel_fixed_pair(solve):
    result = solve(_line([0, 3]), _line([1, 2]), 0, [[0, 1]], 2, [1, 0], 0, 2, [1, 2, 3], 1, 2, 1)
    assert result.no_response.item() and result.actual_change.item() == -2 and result.work.item() == 0


@pytest.mark.parametrize('nenv', [7, 129])
def test_runtime_paths(solve, nenv):
    rng = np.random.default_rng(154)
    position = np.repeat(_line([0, 2, 4]), nenv, axis=0)
    weights = rng.integers(0, 3, (nenv, 3)).astype(np.float32)
    command = rng.uniform(.5, 3, (nenv, 2, 2)).astype(np.float32)
    initial = rng.uniform(1, 2, (nenv, 2)).astype(np.float32)
    solve(position, np.zeros_like(position), weights, [[0, 1], [1, 2]], initial, command, 1, 2.5,
          _line([0, 1, 2]), 3, 3, 1)


def test_empty_edges(solve):
    result = solve(_line([0, 2]), _line([1, 2]), [0, 1], np.empty((0, 2), np.int32), 2, 1, 0, 3, 1, 1, 2, 2)
    assert result.length_history.shape == (1, 2, 0)
