"""Closed-form drum steps and independent force-space cable sweeps, then float32 winch checks shared by the
simulator and compiled program, with each frame and each tail batch run through trn2 instruction simulation.
"""

import math
from itertools import count
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.cable.supports.cable_winch import reference as numpy_ref
from neuron_sim.cable.supports.cable_winch.reference import run


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def reference_along_x(values, dtype):
    vectors = np.zeros((1, len(values), 3), dtype=dtype)
    vectors[0, :, 0] = values
    return vectors


@pytest.mark.parametrize(('initial', 'speed', 'length', 'change', 'tension', 'work'), [
    pytest.param(1.75, -1, 1.25, -0.5, 3, 1.5, id='reel'),
    pytest.param(1, 1, 1.5, 0.5, 2, -1, id='loaded-payout'),
    pytest.param(1.5, 0, 1.5, 0, 2, 0, id='hold'),
    pytest.param(1.5, -4, 1, -0.5, 4, 2, id='lower-clip'),
    pytest.param(1, -1, 1, 0, 4, 0, id='lower-stop'),
    pytest.param(1.5, 4, 1.75, 0.25, 1, -0.25, id='upper-clip'),
    pytest.param(1.75, 1, 1.75, 0, 1, 0, id='upper-stop'),
])
def test_loaded(dtype, initial, speed, length, change, tension, work):
    position = reference_along_x([0, 2], dtype)
    result = run(position, reference_along_x([7, 0], dtype), [0, 1], [[0, 1]], initial, speed, 1, 1.75,
                 reference_along_x([1, 0], dtype), 0.5, 3)
    for field, expected in zip(result[:4], (length, change, tension, work), strict=True):
        np.testing.assert_array_equal(field, np.array([[expected]], dtype=dtype), strict=True)
    np.testing.assert_array_equal(result.position, reference_along_x([0, length], dtype), strict=True)
    np.testing.assert_array_equal(result.velocity, reference_along_x([0, -tension / 2], dtype), strict=True)
    np.testing.assert_array_equal(result.reaction, reference_along_x([-1 - tension, 0], dtype), strict=True)
    np.testing.assert_array_equal(result.no_response, [[False]])


def test_take_up_and_release(dtype):
    position = reference_along_x([0, 2], dtype)
    velocity = np.zeros_like(position)
    length = 3
    for speed, available, end, rate, tension, work in [
        (-1, 2.5, 2, 0, 0, 0), (-1, 2, 2, 0, 0, 0), (-1, 1.5, 1.5, -1, 2, 1), (2, 2.5, 1, -1, 0, 0),
    ]:
        result = run(position, velocity, [0, 1], [[0, 1]], length, speed, 0, 3, 0, 0.5, 2)
        np.testing.assert_array_equal(result.length, [[available]])
        np.testing.assert_array_equal(result.actual_change, [[speed / 2]])
        np.testing.assert_array_equal(result.tension, [[tension]])
        np.testing.assert_array_equal(result.work, [[work]])
        np.testing.assert_array_equal(result.position, reference_along_x([0, end], dtype))
        np.testing.assert_array_equal(result.velocity, reference_along_x([0, rate], dtype))
        np.testing.assert_array_equal(result.reaction, reference_along_x([-tension, 0], dtype))
        length, position, velocity = result.length, result.position, result.velocity


def test_no_response(dtype):
    position = reference_along_x([0, 3], dtype)
    force = reference_along_x([2, -4], dtype)
    with np.errstate(all='raise'):
        result = run(position, force, 0, [[0, 1]], 2, -4, 1, 3, force, 0.5, 4)
    np.testing.assert_array_equal(result.no_response, [[True]])
    np.testing.assert_array_equal(result.position, position, strict=True)
    np.testing.assert_array_equal(result.velocity, 0)
    np.testing.assert_array_equal(result.reaction, -force, strict=True)
    np.testing.assert_array_equal(result.length, [[1]])
    np.testing.assert_array_equal(result.actual_change, [[-1]])
    np.testing.assert_array_equal(result.tension, 0)
    np.testing.assert_array_equal(result.work, 0)


def test_release_in_second_sweep(dtype):
    position = reference_along_x([0, 3, -1.5], dtype)
    result = run(position, np.zeros_like(position), [0, 1, 0], [[0, 1], [1, 2]],
                 [3, 1.5], [-1, 0.5], 1, 3, 0, 1, 2)
    np.testing.assert_array_equal(result.tension, [[0, 2.5]])
    np.testing.assert_array_equal(result.work, [[0, -1.25]])
    np.testing.assert_array_equal(result.reaction, reference_along_x([0, 0, -2.5], dtype))
    np.testing.assert_array_equal(result.position, reference_along_x([0, 0.5, -1.5], dtype))


@pytest.mark.parametrize(('length', 'speed', 'lower', 'upper'), [
    (1, np.nan, 0, 2), (1, 0, -1, 2), (1, 0, 2, 3), (3, 0, 1, 2), (1, 0, 2, 0),
])
def test_invalid_drum(dtype, length, speed, lower, upper):
    position = reference_along_x([0, 1], dtype)
    with pytest.raises(ValueError):
        run(position, np.zeros_like(position), 1, [[0, 1]], length, speed, lower, upper, 0, 1, 1)


def scalar_step(position, velocity, mass_inv, edges, old, speed, lower, upper, force, step, rounds):
    lengths = []
    for segment, initial in enumerate(old):
        target = float(initial) + step * float(speed[segment])
        lengths.append(max(float(lower[segment]), min(float(upper[segment]), target)))
    change = np.array(lengths) - old
    coords = position.astype(float)
    reaction = np.zeros_like(coords)
    mobility = [float(weight) * step**2 for weight in mass_inv]
    for node, response in enumerate(mobility):
        if response:
            coords[node] += step * velocity[node].astype(float) + response * force[node].astype(float)
        else:
            reaction[node] = -force[node]
    tension = np.zeros(len(edges))
    inactive = [not (mobility[left] or mobility[right]) for left, right in edges]
    for _ in range(rounds):
        for segment, (left, right) in enumerate(edges):
            if inactive[segment]:
                continue
            distance = math.dist(coords[left], coords[right])
            needed = (distance - lengths[segment]) / (mobility[left] + mobility[right])
            delta = max(-tension[segment], needed)
            tension[segment] += delta
            if not distance:
                continue
            pull = (delta / distance) * (coords[right] - coords[left])
            for node, load in ((left, pull), (right, -pull)):
                if mobility[node]:
                    coords[node] += mobility[node] * load
                else:
                    reaction[node] -= load
    return lengths, change, tension, -change * tension, reaction, coords, (coords - position) / step, inactive


@pytest.mark.parametrize(('count', 'rounds'), [(1, 1), (7, 2), (129, 1), (129, 5)])
def test_shared_chain(dtype, count, rounds):
    rng = np.random.default_rng(12012)
    edges = np.array([[0, 1], [2, 1], [2, 3], [3, 0]])
    position = rng.uniform(-0.125, 0.125, (count, 4, 3)).astype(dtype)
    position[:, :, 0] += [-1.5, -0.5, 0.5, 1.5]
    velocity = rng.uniform(-0.1, 0.1, position.shape).astype(dtype)
    weights = np.tile(np.array([0, 1, 0.5, 0], dtype=dtype), (count, 1))
    weights[1::3, 3] = 1
    lower = np.array([0.5, 0.625, 0.75, 2.5], dtype=dtype)
    upper = lower + 0.5
    length = lower + rng.uniform(0, 0.5, weights.shape).astype(dtype)
    command = rng.uniform(-0.5, 0.5, weights.shape).astype(dtype)
    for speed in (command, -command, np.zeros_like(command)):
        force = rng.uniform(-0.125, 0.125, position.shape).astype(dtype)
        inputs = position, velocity, weights, edges, length, speed, lower, upper, force
        saved = [value.copy() for value in inputs]
        result = run(*inputs, 0.75, rounds)
        for value, original in zip(inputs, saved, strict=True):
            np.testing.assert_array_equal(value, original, strict=True)
        references = [scalar_step(position[env], velocity[env], weights[env], edges, length[env],
                                  speed[env], lower, upper, force[env], 0.75, rounds) for env in range(count)]
        expected = list(map(np.stack, zip(*references, strict=True)))
        np.testing.assert_array_equal(result.no_response, expected[-1], strict=True)
        fixed = weights == 0
        np.testing.assert_array_equal(result.position[fixed], position[fixed], strict=True)
        np.testing.assert_array_equal(result.velocity[fixed], 0)
        np.testing.assert_array_equal(result.reaction[~fixed], 0)
        np.testing.assert_array_equal(result.tension[expected[2] == 0], 0)
        np.testing.assert_array_equal(result.work[expected[3] == 0], 0)
        assert np.all(result.tension >= 0)
        for name, actual, reference in zip(result._fields[:-1], result[:-1], expected[:-1], strict=True):
            assert actual.dtype == dtype and actual.shape == reference.shape
            bound = 16 * np.finfo(dtype).eps * (1 + np.abs(reference))
            ratio = np.abs(actual - reference) / bound
            assert ratio.max() <= 1, (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
        position, velocity, length = result.position, result.velocity, result.length


def kernel_along_x(values):
    position = np.zeros((1, len(values), 3), np.float32)
    position[0, :, 0] = values
    return position


def check(actual, expected, weights):
    fixed = np.broadcast_to(weights, expected.position.shape[:2]) == 0
    assert actual._fields == expected._fields
    np.testing.assert_array_equal(actual.no_response, expected.no_response, strict=True)
    for name, got, ref in zip(expected._fields[:-1], actual[:-1], expected[:-1], strict=True):
        assert got.dtype == ref.dtype == np.float32 and got.shape == ref.shape
        finite = np.isfinite(ref)
        np.testing.assert_array_equal(np.isfinite(got), finite)
        np.testing.assert_array_equal(got[~finite], ref[~finite])
        values = ref[finite].astype(np.float64)
        error = np.abs(got[finite] - values)
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + np.abs(values)))
        assert np.all(ratio <= 1), (name, ratio.max(), ratio.argmax())
        if name in ('position', 'velocity'):
            exact = fixed
        elif name == 'reaction':
            exact = ~fixed | expected.no_response.all(axis=1, keepdims=True)
        else:
            exact = expected.no_response
        np.testing.assert_array_equal(got[exact].view(np.uint32), ref[exact].view(np.uint32))
        if name in ('tension', 'work'):
            np.testing.assert_array_equal(got[ref == 0], 0)
    assert np.all(actual.tension >= 0)


class WinchChecks:
    @pytest.fixture
    def solve(self, execute):
        def step(*args):
            saved = [np.copy(value) for value in args]
            expected = numpy_ref.run(*args)
            with patch.object(numpy_ref, 'run', side_effect=AssertionError('unexpected reference call')):
                actual = execute(*args)
            for value, original in zip(args, saved, strict=True):
                np.testing.assert_array_equal(value, original)
            check(actual, expected, args[2])
            return actual

        return step

    @pytest.mark.parametrize(('old', 'command', 'available'), [
        (1.75, -1, 1.25), (1, 1, 1.5), (1.5, 0, 1.5), (1.5, -4, 1), (1, -1, 1),
        (1.5, 4, 1.75), (1.75, 1, 1.75), (1.125, 0.5, 1.375),
    ])
    def test_loaded(self, solve, old, command, available):
        result = solve(kernel_along_x([0, 2]), kernel_along_x([7, 0]), [0, 1], [[0, 1]], old, command, 1, 1.75,
                       kernel_along_x([1, 0]), 0.5, 1)
        tension = 4 * (2 - available)
        np.testing.assert_array_equal(result.length, [[available]])
        np.testing.assert_array_equal(result.tension, [[tension]])
        np.testing.assert_array_equal(result.work, [[tension * (old - available)]])
        np.testing.assert_array_equal(result.reaction, kernel_along_x([-1 - tension, 0]))

    @pytest.mark.parametrize('weights', [[0, 1], [1, 0], [0, 0]])
    def test_switch(self, solve, weights):
        position = kernel_along_x([0, 2])
        velocity = kernel_along_x([0 if weight else 9 for weight in weights])
        length = 2.25
        for speed, available, load in [(1, 2.5, 0), (-3, 1.5, 2), (1, 2, 0)]:
            result = solve(position, velocity, weights, [[0, 1]], length, speed, 1.5, 2.5, 0, 0.5, 2)
            np.testing.assert_array_equal(result.length, [[available]])
            np.testing.assert_array_equal(result.tension, [[load if any(weights) else 0]])
            position, velocity, length = result.position, result.velocity, result.length

    @pytest.mark.parametrize(('rounds', 'load'), [(0, [0, 0]), (1, [1, 1.5]), (2, [0, 2.5])])
    def test_sweep_release(self, solve, rounds, load):
        position = kernel_along_x([0, 3, -1.5])
        result = solve(position, np.zeros_like(position), [0, 1, 0], [[0, 1], [1, 2]],
                       [3, 1.5], [-1, 0.5], 1, 3, 0, 1, rounds)
        np.testing.assert_array_equal(result.tension, [load])
        np.testing.assert_array_equal(result.work, [[load[0], -load[1] / 2]])

    @pytest.mark.parametrize(('count', 'rounds'), [(1, 1), (7, 2), (129, 3)])
    def test_chain(self, solve, count, rounds):
        rng = np.random.default_rng(112)
        edges = np.array([[0, 1], [2, 1], [2, 3], [3, 0]])
        position = rng.uniform(-0.125, 0.125, (count, 4, 3)).astype(np.float32)
        position[:, :, 0] += [-1.5, -0.5, 0.5, 1.5]
        velocity = rng.uniform(-0.1, 0.1, position.shape).astype(np.float32)
        weights = np.tile(np.array([0, 1, 0.5, 0], np.float32), (count, 1))
        weights[1::3, 3] = 1
        lower = np.array([0.5, 0.625, 0.75, 2.5], np.float32)
        upper = lower + 0.5
        length = lower + rng.uniform(0, 0.5, weights.shape).astype(np.float32)
        command = rng.uniform(-0.5, 0.5, weights.shape).astype(np.float32)
        for speed in (command, -command, command):
            force = rng.uniform(-0.125, 0.125, position.shape).astype(np.float32)
            result = solve(position, velocity, weights, edges, length, speed, lower, upper, force, 0.75, rounds)
            position, velocity, length = result.position, result.velocity, result.length

    def test_empty_edges(self, solve):
        position = kernel_along_x([0, 1])
        result = solve(position, position, [0, 1], np.empty((0, 2), np.int32), 0, 0, 0, 1, 2, 0.5, 1)
        assert result.length.shape == (1, 0)

    def test_mixed_supports(self, solve):
        position = np.repeat(kernel_along_x([1, 4]), 7, axis=0)
        position[4, 1] = position[4, 0]
        weights = [[0, 0], [0, 1], [2, 0], [1, 1], [1, 1], [0, 0], [0, 1]]
        force = np.zeros_like(position)
        force[[0, 5]] = [[1, -2, 3], [-3, 4, -5]]
        lower = np.arange(7, dtype=np.float32)[:, None] / 8
        lower[4] = 0
        result = solve(position, np.zeros_like(position), weights, [[0, 1]], 1, -4, lower, 1, force, 0.5, 2)
        np.testing.assert_array_equal(result.length, lower)
        np.testing.assert_array_equal(result.reaction[[0, 5]], -force[[0, 5]])
        np.testing.assert_array_equal(result.tension[[0, 4, 5]], 0)


@pytest.mark.simulator
class TestSimulator(WinchChecks):
    @pytest.mark.parametrize(('old', 'speed', 'lower', 'upper'), [
        (1, np.nan, 0, 2), (1, 1, -1, 2), (1, 0, 2, 3), (3, 0, 0, 2), (1, 1, 0, np.inf),
    ])
    def test_invalid_drum(self, old, speed, lower, upper):
        from neuron_sim.cable.supports.cable_winch import kernel as cable_winch

        position = kernel_along_x([0, 2])
        with pytest.raises(ValueError, match='drum'):
            cable_winch.run(position, position, 1, [[0, 1]], old, speed, lower, upper, 0, 1, 1)

    @pytest.fixture
    def execute(self):
        import nki

        from neuron_sim.cable.supports.cable_winch import kernel as cable_winch

        def simulate(*args):
            with patch.object(nki, 'simulate', wraps=nki.simulate) as launch:
                result = cable_winch.run(*args)
            assert launch.call_count == (len(args[0]) + 127) // 128
            return result

        return simulate


@pytest.mark.compiled
class TestCompiled(WinchChecks):
    @pytest.fixture
    def execute(self, monkeypatch, tmp_path):
        from neuron_sim.cable.supports.cable_winch import kernel as cable_winch
        from tests.support import compiled as compiled_support

        launches = count()

        def compiled(*args):
            kernel, data = cable_winch.prepare(*args)
            chunks = {name: [] for name in kernel.writes}
            for batch, inputs in enumerate(kernel.batches(data)):
                folder = tmp_path / str(next(launches))
                folder.mkdir()
                neff, outputs = compiled_support.compile_trn2(kernel.function, *inputs, artifacts_dir=str(folder),
                                                              simulate_compiled=True)
                size = Path(neff).stat().st_size
                assert size > 0
                for name, output in zip(kernel.writes, outputs, strict=True):
                    host = getattr(data, name)
                    width = 3 if host.ndim == 3 else 1
                    assert output.shape == (128, 1, host.shape[1], width)
                    if name == 'no_response':
                        assert output.dtype == np.int32 and np.isin(output, [0, 1]).all()
                        output = output.astype(bool)
                    assert output.dtype == host.dtype
                    rows = output.reshape(128, *host.shape[1:])[:data.nenv - 128 * batch]
                    chunks[name].append(rows if width == 3 else rows[:, :len(args[3])])
            return cable_winch.CableWinch(**{name: np.concatenate(parts) for name, parts in chunks.items()})

        return compiled
