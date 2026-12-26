"""Independent scalar force balance and exact reel/slider histories.

The kernel cases compare every physical launch with the float32 reference projection.
"""

import inspect
from math import prod
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.cable.supports.cable_reel_buffer.static import BINDING, STAGES
from neuron_sim.cable.supports.cable_end_buffer import reference as cable_end_buffer
from neuron_sim.cable.supports.cable_reel_buffer import reference as cable_reel_buffer
from neuron_sim.cable.supports.cable_winch import reference as cable_winch
from neuron_sim.cable.supports.cable_reel_buffer import reference as numpy_ref


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def test_ports():
    assert STAGES == ()
    assert cable_reel_buffer.BINDING is BINDING
    assert BINDING.segment == 'cable_reel_buffer'
    assert tuple(inspect.signature(cable_reel_buffer.run).parameters) == BINDING.reads
    assert cable_reel_buffer.CableReelBuffer._fields == BINDING.writes


@pytest.mark.parametrize('command, reel, pending, offset, force, work', [
    (-4, 1, -1, 0.75, 5, 5),
    (-1, 1.5, 0, 0.75, 3, 1.5),
    (0, 2, 0, 0.5, 2, 0),
    (0.5, 2.25, 0, 0.375, 1.5, -0.375),
    (4, 2.5, 1.5, 0.25, 1, -0.5),
])
def test_joint_travel(dtype, command, reel, pending, offset, force, work):
    result = cable_reel_buffer.run(np.array([3], dtype), 1, 2, command, 1, 2.5, 0, 0, 1, 4, 0, 0, 0.75, 0.5)
    np.testing.assert_array_equal(result.length, [reel])
    np.testing.assert_array_equal(result.actual_change, [reel - 2])
    np.testing.assert_array_equal(result.unexecuted, [pending])
    np.testing.assert_array_equal(result.effective_length, [reel + offset])
    np.testing.assert_array_equal(result.effective_change, [reel + offset - 2])
    np.testing.assert_array_equal(result.tension, [force])
    np.testing.assert_array_equal(result.work, [work])
    np.testing.assert_array_equal(result.energy_change, [2 * offset**2])
    reaction = -force if offset == 0.75 else 0
    np.testing.assert_array_equal(result.support_work, [reaction * offset])
    np.testing.assert_array_equal(result.support_reaction, [reaction])


def test_hit_hold_reverse_release(dtype):
    state = 2, 0, 0
    for command, reel, offset, rate, force, reaction, released in [
        (-3, 1, 0.5, 0, 6, -6, False),
        (-1, 1, 0.5, 0, 6, -6, False),
        (5, 3.5, 0, -1, 0, -2, True),
        (0, 3.5, -0.25, 0, 0, 2, False),
        (-1, 3, 0, 0.5, 0, 1, True),
    ]:
        length, old, velocity = state
        result = cable_reel_buffer.run(np.array([3], dtype), 1, length, command, 1, 4, old, velocity,
                                       1, 4, 0, -0.25, 0.5, 0.5)
        state = result.length, result.displacement, result.buffer_speed
        np.testing.assert_array_equal(state, [[reel], [offset], [rate]])
        np.testing.assert_array_equal(result.tension, [force])
        np.testing.assert_array_equal(result.support_reaction, [reaction])
        np.testing.assert_array_equal(result.support_work, reaction * (offset - old))
        np.testing.assert_array_equal(result.energy_change, 2 * (offset**2 - old**2))
        np.testing.assert_array_equal(result.work, -force * (reel - length))
        np.testing.assert_array_equal(result.released, [released])


@pytest.mark.parametrize('weight', [0, 0.5, 2])
def test_locked_matches_winch(dtype, weight):
    span = np.array([[1], [2], [3], [4]], dtype)
    speeds = np.array([[-4], [-1], [1], [4]], dtype)
    position = np.zeros((4, 2, 3), dtype)
    position[:, 1, 0] = span[:, 0]
    reference = cable_winch.run(position, np.zeros_like(position), [0, weight], [[0, 1]], 2, speeds,
                                1, 3, 0, 0.5, 1)
    result = cable_reel_buffer.run(span, weight, 2, speeds, 1, 3, 0, 0, 1, 0, 0, 0, 0, 0.5)
    for name in ('length', 'actual_change', 'tension', 'work', 'no_response'):
        np.testing.assert_array_equal(getattr(result, name), getattr(reference, name), strict=True)
    np.testing.assert_array_equal(result.effective_length, reference.length)
    np.testing.assert_array_equal(result.support_reaction, -reference.tension)
    for field in (result.energy_change, result.support_work, result.displacement, result.buffer_speed):
        np.testing.assert_array_equal(field, 0)


def test_pull_away_from_lower_stop(dtype):
    span = np.array([2, 2.25, 2.5, 3], dtype)
    result = cable_reel_buffer.run(span, 1, 2, 0, 1, 3, 0, -1, 1, 0, 0, 0, 1, 0.5)
    np.testing.assert_array_equal(result.tension, [0, 1, 2, 3])
    np.testing.assert_array_equal(result.stop_force, [2, 1, 0, 0])
    np.testing.assert_array_equal(result.displacement, [0, 0, 0, 0.25])
    np.testing.assert_array_equal(result.buffer_speed, [0, 0, 0, 0.5])
    np.testing.assert_array_equal(result.released, [False, False, False, True])


def test_fixed_span(dtype):
    result = cable_reel_buffer.run(np.array([1, 2.25, 2.5, 3], dtype), 0, 2, 0, 1, 3,
                                   0, -1, 1, 0, 0, 0, 0.5, 0.5)
    np.testing.assert_array_equal(result.no_response, [False, False, False, True])
    np.testing.assert_array_equal(result.tension, [0, 3, 4, 0])
    np.testing.assert_array_equal(result.displacement, [0, 0.25, 0.5, 0])
    np.testing.assert_array_equal(result.buffer_speed, [0, 0.5, 0, 0])


def scalar(span, weight, old, speed, minimum, maximum, start, velocity, mass, spring, damping, low, high, dt):
    change = min(maximum - old, max(minimum - old, speed * dt))
    reel = old + change
    momentum = mass * velocity - dt * (spring * start + damping * velocity)

    def position(force):
        return start + (momentum + dt * force) * dt / mass

    force = 0.0
    if span > reel + min(high, max(low, position(0))):
        lower_force = (span - reel - low) / (weight * dt**2)
        upper_force = (span - reel - high) / (weight * dt**2)
        if position(lower_force) <= low:
            force = lower_force
        elif upper_force >= 0 and position(upper_force) >= high:
            force = upper_force
        else:
            force = (mass * (span - reel - start) / dt - momentum) / (dt * (1 + mass * weight))
    trial = position(force)
    end = min(high, max(low, trial))
    rate = (momentum + dt * force) / mass if low < trial < high else 0.0
    reaction = mass * (rate - velocity) / dt - force
    stop = reaction + spring * start + damping * velocity
    travel = end - start
    energy = spring * travel * (start + end) / 2
    support_work = (stop - damping * velocity) * travel - energy + spring * travel**2 / 2
    released = (start == low or start == high) and end != start
    return (reel, change, speed * dt - change, end, rate, reel + end, reel + end - old - start,
            force, -force * change, energy, stop, reaction, support_work, int(end == high) - int(end == low),
            released, False)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_scalar_history(dtype, nenv):
    rng = np.random.default_rng(5201)
    shape = (nenv, 2)

    def draw(low, high):
        return rng.uniform(low, high, shape).astype(dtype)

    length, offset, rate = draw(1, 3), draw(-0.25, 0.75), draw(-1, 1)
    span, spring, damping = draw(0.5, 4), draw(0, 4), draw(0, 1)
    peak = dict.fromkeys(BINDING.writes[:13], 0.0)
    for speed in (draw(-4, 0), draw(0, 4), draw(-2, 2), draw(1, 4)):
        inputs = (span, [1, 2], length, speed, 1, 3, offset, rate, [1, 2], spring, damping, -0.25, 0.75, 0.5)
        arrays = np.broadcast_arrays(*(np.asarray(value, dtype=dtype) for value in inputs))
        saved = [array.copy() for array in arrays]
        expected = [scalar(*map(float, row)) for row in zip(*(array.flat for array in arrays), strict=True)]
        result = cable_reel_buffer.run(*inputs)
        for before, after in zip(saved, arrays, strict=True):
            np.testing.assert_array_equal(after, before)
        for name, actual, values in zip(BINDING.writes, result, zip(*expected, strict=True), strict=True):
            reference = np.array(values).reshape(shape)
            if name not in peak:
                target = np.int8 if name == 'limit' else bool
                np.testing.assert_array_equal(actual, reference.astype(target), strict=True)
                continue
            assert actual.dtype == dtype and actual.shape == shape
            error = abs(actual.astype(float) - reference)
            ratio = error / (16 * np.finfo(dtype).eps * (1 + abs(reference)))
            peak[name] = max(peak[name], float(ratio.max()))
            assert np.all(ratio <= 1), (name, ratio.max())
            if name in ('tension', 'work', 'stop_force'):
                np.testing.assert_array_equal(actual[reference == 0], 0)
        length, offset, rate = result.length, result.displacement, result.buffer_speed


def test_endpoint_balance(dtype):
    span = np.array([0, 2, 3, 5], dtype)
    result = cable_reel_buffer.run(span, 1, 2, 0, 1, 3, 0.5, -1, 1, 4, 1, 0, 0.75, 0.5)
    pull = np.zeros((4, 3), dtype)
    pull[:, 0] = result.tension
    endpoint = cable_end_buffer.run(0, [1, 0, 0], 0.5, -1, pull, 1, 4, 1, 0, 0.75, 0.5)
    np.testing.assert_array_equal(result.support_reaction, endpoint.support_reaction[:, 0])
    np.testing.assert_array_equal(result.buffer_speed, endpoint.speed)
    for name in ('displacement', 'limit', 'released', 'stop_force'):
        np.testing.assert_array_equal(getattr(result, name), getattr(endpoint, name))


def _compiled(kernel, data, folder):
    from tests.support import compiled

    chunks = []
    for batch, inputs in enumerate(kernel.batches(data)):
        directory = folder / str(batch)
        directory.mkdir(parents=True)
        neff, outputs = compiled.compile_trn2(kernel.function, *inputs, artifacts_dir=str(directory),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        for name, output in zip(kernel.writes, outputs, strict=True):
            assert output.shape == kernel.shapes[0]
            assert output.dtype == (np.int32 if name in ('limit', 'released', 'no_response') else np.float32)
            if name in ('released', 'no_response'):
                assert np.isin(output, [0, 1]).all()
        chunks.append(outputs)
    fields = {}
    for name, pieces in zip(kernel.writes, zip(*chunks, strict=True), strict=True):
        host = getattr(data, name)
        fields[name] = np.concatenate(pieces).reshape(-1, *host.shape[1:])[:data.nenv].astype(host.dtype)
    return data.replace(**fields)


def _check(actual, expected):
    worst = (0., 'exact', 0)
    for name, got, ref in zip(expected._fields, actual, expected, strict=True):
        assert got.shape == ref.shape and got.dtype == ref.dtype
        if ref.dtype != np.float32:
            np.testing.assert_array_equal(got, ref, err_msg=name)
            continue
        assert np.isfinite(got).all()
        np.testing.assert_array_equal(got[expected.no_response], ref[expected.no_response], err_msg=name)
        values = ref.astype(np.float64)
        ratio = np.abs(got - values) / ((np.abs(values) + 1) * (16 * np.finfo(np.float32).eps))
        index = np.unravel_index(ratio.argmax(), ratio.shape)
        worst = max(worst, (float(ratio[index]), name, int(index[0])))
        assert ratio[index] <= 1, (name, index, got[index], ref[index])


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def solve(request, tmp_path, monkeypatch):
    from neuron_sim.cable.supports.cable_reel_buffer import kernel as cable

    reference = numpy_ref.run
    monkeypatch.setattr(numpy_ref, 'run', lambda *args, **kwargs: pytest.fail('kernel called the reference'))
    kernel = None
    frame = 0

    def execute(*args):
        nonlocal frame, kernel
        expected = reference(*args)
        data = cable._pack(*args)
        if kernel is None:
            kernel = cable.build(prod(args[0].shape[1:]))
            assert cable.BINDING is numpy_ref.BINDING
            assert kernel.reads == numpy_ref.BINDING.reads and kernel.writes == numpy_ref.BINDING.writes
            assert kernel.sbuf_peak <= 212984
        frame += 1
        result = (kernel.simulate(data) if request.param == 'nki'
                  else _compiled(kernel, data, tmp_path / str(frame)))
        actual = cable.CableReelBuffer(*(getattr(result, name) for name in kernel.writes))
        _check(actual, expected)
        return actual

    return execute


@pytest.mark.parametrize('command,reel,offset,pull,support_work', [
    (-4, 1, 0.75, 5, -3.75),
    (-1, 1.5, 0.75, 3, -2.25),
    (0, 2, 0.5, 2, 0),
    (4, 2.5, 0.25, 1, 0),
])
def test_joint_commit(solve, command, reel, offset, pull, support_work):
    result = solve(np.array([3], np.float32), 1, 2, command, 1, 2.5, 0, 0, 1, 4, 0, 0, 0.75, 0.5)
    assert result.effective_length.item() == reel + offset
    assert result.effective_change.item() == reel - 2 + offset
    assert result.work.item() == -pull * (reel - 2)
    assert result.support_work.item() == support_work


def test_reuse_reverse_unload(solve):
    length, offset, rate = 2, 0, 0
    for command, position, limit in [(-3, 0.5, 1), (-1, 0.5, 1), (5, 0, 0), (0, -0.25, -1), (-1, 0, 0)]:
        result = solve(np.array([3], np.float32), 1, length, command, 1, 4, offset, rate,
                       1, 4, 0, -0.25, 0.5, 0.5)
        assert result.displacement.item() == position and result.limit.item() == limit
        length, offset, rate = result.length, result.displacement, result.buffer_speed


def test_fixed_span_and_locked_stops(solve):
    span = np.array([1, 2.25, 2.5, 3, 3, 3, 2.125], np.float32)
    result = solve(span, [0, 0, 0, 0, 0, 1, 1], 2, 0, 1, 4, 0, [0, 0, 0, -0.25, 0, 0, -2],
                   1, 2, 0, [-0.25, 0, 0, -0.25, 0, 0, -0.25], [0.5, 0.5, 0.5, 0.5, 0, 0, 0.5], 0.5)
    np.testing.assert_array_equal(result.no_response, [False, False, False, True, True, False, False])
    np.testing.assert_array_equal(result.tension, [0, 1, 2, 0, 0, 4, 1.5])


@pytest.mark.parametrize('nenv', [7, 129])
def test_mixed_broadcast_and_tail(solve, nenv):
    rng = np.random.default_rng(152 + nenv)
    shape = (nenv, 2, 3)
    span = rng.uniform(0.5, 4, shape).astype(np.float32)
    solve(span, rng.uniform(0.4, 2, shape), rng.uniform(1, 3, shape), rng.uniform(-3, 3, shape), 1, 3,
          rng.uniform(-0.25, 0.5, shape), rng.uniform(-1, 1, shape), [1.1, 1.7, 2.3], [0, 2, 4],
          rng.uniform(0, 1, (nenv, 1, 1)), -0.25, 0.5, [[0.23], [0.41]])


@pytest.mark.simulator
def test_nki_public_run():
    from neuron_sim.cable.supports.cable_reel_buffer import kernel as cable

    args = (np.array([1, 3], np.float32), 1, 2, 0, 1, 3, 0, 0, 1, 4, 0, 0, 0.5, 0.5)
    _check(cable.run(*args), numpy_ref.run(*args))
