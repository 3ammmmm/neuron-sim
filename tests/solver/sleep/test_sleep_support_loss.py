"""Hand-built withdrawals and an independent per-load search for fixed ancestors.

Exercise both NKI execution paths against the reference on complete frames.
"""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.solver.sleep.sleep_support_loss import reference as sleep_support_loss
from neuron_sim.solver.sleep.sleep_support_loss import reference as numpy_ref
from tests.support import compiled


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_frame(dtype, rows, previous=None, awake=()):
    fixed = np.array([[True, True, False, False, False, False, False, False]])
    asleep = ~fixed
    asleep[:, list(awake)] = False
    timers = np.arange(8, dtype=dtype)[None] / 8
    ids = np.array([[row[0] for row in rows]], np.int64)
    body = np.array([row[1:3] for row in rows], np.int32).reshape(1, -1, 2)
    normal = np.zeros(ids.shape + (3,), dtype)
    force = np.ones(ids.shape, dtype)
    for slot, row in enumerate(rows):
        normal[0, slot] = row[3] if len(row) > 3 else (0, 0, 1)
        if len(row) > 4:
            force[0, slot] = row[4]
    return sleep_support_loss.run(fixed, asleep, timers, ids, body, ids >= 0, normal, force,
                                  np.array([[0, 0, 1]], dtype), previous, min_alignment=.5, min_force=.25)


def test_chain_direction_and_awake_bridge(dtype):
    rows = [(14, 4, 5), (13, 3, 4), (12, 2, 3), (11, 0, 2), (15, 2, 6)]
    first = _reference_frame(dtype, rows)
    assert not first.wake.any()
    assert_array_equal(first.supported, [[0, 0, 1, 1, 1, 1, 1, 0]])
    result = _reference_frame(dtype, rows[:2] + rows[3:], first.history, awake=(4,))
    assert_array_equal(result.removed, [[0, 0, 1, 0, 0]])
    assert_array_equal(result.lost, [[0, 0, 0, 1, 1, 1, 0, 0]])
    assert_array_equal(result.wake, [[0, 0, 0, 1, 0, 1, 0, 0]])
    assert_array_equal(result.asleep, [[0, 0, 1, 0, 0, 0, 1, 1]])
    assert_array_equal(result.quiet_time, np.array([[0, 1, 2, 0, 4, 0, 6, 7]], dtype) / 8)


@pytest.mark.parametrize('keep', [(), (0,), (1,), (0, 1)])
def test_redundant_and_simultaneous(dtype, keep):
    roots = [(8, 0, 2), (9, 1, 3)]
    links = [(10, 2, 4), (11, 3, 4), (12, 4, 5)]
    first = _reference_frame(dtype, roots + links)
    result = _reference_frame(dtype, links + [roots[index] for index in keep], first.history)
    assert_array_equal(result.wake, [[0, 0, 0 not in keep, 1 not in keep, not keep, not keep, 0, 0]])
    assert_array_equal(result.removed, [[0 not in keep, 1 not in keep, 0, 0, 0]])


def test_cycle_last_anchor_and_recovery(dtype):
    loop = [(3, 2, 3), (4, 3, 4), (5, 4, 2), (6, 4, 5)]
    anchors = [(1, 0, 2), (2, 1, 4)]
    first = _reference_frame(dtype, loop + anchors)
    single = _reference_frame(dtype, anchors[1:] + loop, first.history)
    assert not single.wake.any()
    free = _reference_frame(dtype, loop, single.history)
    assert_array_equal(free.wake, [[0, 0, 1, 1, 1, 1, 0, 0]])
    assert free.history.valid.all()
    unchanged = _reference_frame(dtype, loop, free.history)
    assert not unchanged.wake.any()
    restored = _reference_frame(dtype, anchors + loop, unchanged.history)
    assert not restored.wake.any()
    assert_array_equal(restored.supported, first.supported)
    assert_array_equal(_reference_frame(dtype, [], restored.history).wake, free.wake)


def test_identity_reorder_replacement_and_reuse(dtype):
    rows = [(2**40, 0, 2), (4, 0, 2), (7, 2, 3)]
    first = _reference_frame(dtype, rows)
    moved = _reference_frame(dtype, [(7, 3, 2, (0, 0, -1)), rows[0], rows[1]], first.history)
    assert not moved.removed.any()
    assert not moved.wake.any()
    assert_array_equal(moved.history.edges, [[[2, 3], [0, 2], [0, 2]]])
    new = _reference_frame(dtype, [(7, 2, 4), (13, 1, 3), rows[1]], moved.history)
    assert_array_equal(new.removed, [[1, 1, 0]])
    assert not new.wake.any()
    assert_array_equal(new.history.contact_id, [[7, 13, 4]])
    reversed_link = _reference_frame(dtype, [(7, 2, 4, (0, 0, -1)), (13, 1, 3), rows[1]], new.history)
    assert_array_equal(reversed_link.removed, [[1, 0, 0]])
    assert_array_equal(reversed_link.wake, [[0, 0, 0, 0, 1, 0, 0, 0]])


@pytest.mark.parametrize(('normal', 'force'), [((1, 0, 0), 50), ((.96, 0, .28), 2),
                                             ((0, 0, 1), 0), ((0, 0, 1), -3), ((0, 0, 1), .125)])
def test_nonbearing_cannot_rescue(dtype, normal, force):
    first = _reference_frame(dtype, [(1, 0, 2), (2, 2, 3)])
    rows = [(1, 0, 2, normal, force), (2, 2, 3), (3, 3, 3), (4, 2, 1), (-1, -88, 90, (np.nan,) * 3, np.inf)]
    result = _reference_frame(dtype, rows, first.history)
    assert_array_equal(result.wake, [[0, 0, 1, 1, 0, 0, 0, 0]])
    assert_array_equal(result.history.valid, [[0, 1, 0, 0, 0]])
    assert_array_equal(result.history.edges[~result.history.valid], -1)
    assert_array_equal(result.history.contact_id, [[-1, 2, -1, -1, -1]])
    assert not _reference_frame(dtype, [], result.history).wake.any()


def test_strict_cutoffs():
    rows = [(1, 0, 2, (0, 0, 1), .25), (2, 1, 3, (np.sqrt(.75), 0, -.5)),
            (3, 1, 4, (.8, 0, .6), np.nextafter(.25, 1.))]
    assert_array_equal(_reference_frame(np.float64, rows).history.valid, [[0, 0, 1]])


def test_side_removal_and_empty_frames(dtype):
    first = _reference_frame(dtype, [(1, 0, 2, (0, 1, 0)), (2, 2, 3, (0, 0, 1), 0)])
    empty = _reference_frame(dtype, [], first.history)
    assert not empty.removed.any()
    assert not empty.wake.any()
    again = _reference_frame(dtype, [], empty.history)
    assert again.removed.shape == (1, 0)
    assert not again.wake.any()
    added = _reference_frame(dtype, [(1, 0, 2)], again.history)
    assert added.supported[0, 2]
    assert not added.wake.any()


@pytest.mark.parametrize('rows', [[(1, 0, 2), (1, 0, 3)], [(3, -1, 2)], [(1, 1, 8)]])
def test_invalid_active_slots(dtype, rows):
    with pytest.raises(ValueError):
        _reference_frame(dtype, rows)


def _has_root(body, parents, fixed):
    pending = [body]
    seen = set()
    while pending:
        current = pending.pop()
        if fixed[current]:
            return True
        if current not in seen:
            seen.add(current)
            pending.extend(parents[current])
    return False


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_batched_frames(dtype, nenv):
    rng = np.random.default_rng(3801)
    nbody, nslot = 11, 25
    fixed = rng.random((nenv, nbody)) < .15
    fixed[:, 0] = True
    asleep = ~fixed & (rng.random(fixed.shape) < .8)
    timers = rng.random(fixed.shape).astype(dtype)
    axes = np.eye(3, dtype=dtype)
    up = axes[np.arange(nenv) % 3] * rng.choice([-1, 1], (nenv, 1)).astype(dtype)
    endpoints = rng.integers(0, nbody, (nenv, nslot, 2), dtype=np.int32)
    old = np.zeros_like(fixed)
    old_slots = np.full((nenv, nslot, 3), -1, np.int64)
    history = None
    for frame in range(10):
        ids = rng.permuted(np.tile(np.arange(nslot), (nenv, 1)), axis=1)
        pairs = endpoints[np.arange(nenv)[:, None], ids]
        valid = rng.random(ids.shape) < (.85 if frame % 2 == 0 else .55)
        normal = np.broadcast_to(up[:, None], pairs.shape[:2] + (3,)).copy()
        normal[rng.random(ids.shape) < .25] *= -1
        side = rng.random(ids.shape) < .15
        normal[side] = np.roll(normal[side], 1, axis=-1)
        force = rng.choice([-1., 0., 1., 2.], ids.shape, p=[.05, .1, .6, .25]).astype(dtype)
        slots = np.full_like(old_slots, -1)
        supported = np.zeros_like(fixed)
        removed = np.zeros_like(valid)
        for env in range(nenv):
            parents = [set() for _ in range(nbody)]
            for slot in np.flatnonzero(valid[env]):
                base, load = pairs[env, slot]
                if force[env, slot] <= .25 or base == load:
                    continue
                direction = normal[env, slot]
                if np.array_equal(direction, -up[env]):
                    base, load = load, base
                elif not np.array_equal(direction, up[env]):
                    continue
                if not fixed[env, load]:
                    parents[load].add(base)
                    slots[env, slot] = ids[env, slot], base, load
            current = set(map(tuple, slots[env]))
            for slot, edge in enumerate(old_slots[env]):
                removed[env, slot] = edge[0] >= 0 and tuple(edge) not in current
            for body in np.flatnonzero(~fixed[env]):
                supported[env, body] = _has_root(body, parents, fixed[env])

        inputs = (fixed, asleep, timers, ids, pairs, valid, normal, force, up)
        for field in (*inputs, *(history or ())):
            field.flags.writeable = False
        result = sleep_support_loss.run(*inputs, history, min_alignment=.5, min_force=.25)
        lost = old & ~supported
        wake = asleep & lost
        asleep = asleep & ~wake
        timers = np.where(wake, 0, timers)
        expected = (removed, supported, lost, wake, asleep, timers, slots[..., 0], slots[..., 1:], slots[..., 0] >= 0)
        for actual, reference in zip((*result[:-1], *result.history), expected, strict=True):
            assert_array_equal(actual, reference)
        assert result.quiet_time.dtype == dtype
        history, old, old_slots = result.history, supported, slots
        asleep = asleep | (~fixed & (rng.random(fixed.shape) < .3))
        timers = timers + dtype(.125)


LIMITS = dict(min_alignment=.5, min_force=.25)
CHAIN = [(10 + index, index, index + 1) for index in reversed(range(5))]


def _kernel_frame(rows, envs=1):
    fixed = np.zeros((envs, 6), bool)
    fixed[:, 0] = True
    asleep = ~fixed
    asleep[:, 3] = False
    timers = np.arange(fixed.size, dtype=np.float32).reshape(fixed.shape) / 7
    ids = np.empty((envs, len(rows)), np.int64)
    body = np.empty((*ids.shape, 2), np.int32)
    normal = np.zeros((*ids.shape, 3), np.float32)
    force = np.ones(ids.shape, np.float32)
    up = np.eye(3, dtype=np.float32)[np.arange(envs) % 3]
    for slot, row in enumerate(rows):
        ids[:, slot] = row[0]
        body[:, slot] = row[1:3]
        normal[:, slot] = up * (row[3] if len(row) > 3 else 1)
        if len(row) > 4:
            force[:, slot] = row[4]
    return fixed, asleep, timers, ids, body, ids >= 0, normal, force, up


def _compare(actual, expected):
    for name in expected._fields[:-1]:
        assert_array_equal(getattr(actual, name), getattr(expected, name), strict=True, err_msg=name)
    for value, reference in zip(actual.history, expected.history, strict=True):
        assert_array_equal(value, reference, strict=True)


def _thresholds(frame, min_alignment=0., min_force=0.):
    valid = frame[5]
    projection = np.abs(np.sum(frame[6] * frame[8][:, None], axis=-1))
    eps = 16 * np.finfo(np.float32).eps
    near = valid & ((abs(projection - min_alignment) < eps * (1 + min_alignment))
                    | (abs(frame[7] - min_force) < eps * (1 + min_force)))
    assert 100 * near.sum() <= valid.sum()


@pytest.fixture(params=[pytest.param('nki', marks=[pytest.mark.simulator, pytest.mark.compiled]),
                        pytest.param('compiled', marks=pytest.mark.compiled)])
def evaluate(request, tmp_path):
    from neuron_sim.solver.sleep.sleep_support_loss import kernel

    level = request.param
    tools = compiled.namespace()
    launches = 0

    def check(frame, previous=None, group=1):
        spec, data = kernel.bind(*frame, previous, **LIMITS)
        program = kernel.build(spec, G=group)
        simulate = program.simulate_batch
        assert program.sbuf_peak <= 212984

        def launch(*args):
            nonlocal launches
            launches += 1
            if level == 'compiled':
                folder = tmp_path / str(launches)
                folder.mkdir()
                neff, result = tools['compile_trn2'](program.function, *args, artifacts_dir=str(folder),
                                                     simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
            else:
                result = simulate(*args)
            for name, field in zip(program.writes, result, strict=True):
                if getattr(data, name).dtype == np.bool_:
                    assert field.dtype == np.int32 and np.isin(field, [0, 1]).all()
            return result

        with patch.object(program, 'simulate_batch', side_effect=launch) as batches:
            actual = kernel.unpack(program.simulate(data), frame[3], previous)
        assert batches.call_count == (len(frame[0]) + 128 * group - 1) // (128 * group)
        expected = numpy_ref.run(*frame, previous, **LIMITS)
        _compare(actual, expected)
        _thresholds(frame, **LIMITS)
        return actual

    return check


def test_chain_commit(evaluate):
    first = evaluate(_kernel_frame(CHAIN))
    assert_array_equal(first.supported, [[0, 1, 1, 1, 1, 1]])
    assert not first.wake.any()
    second = evaluate(_kernel_frame(CHAIN[:-1]), first.history)
    assert_array_equal(second.removed, [[0, 0, 0, 0, 1]])
    assert_array_equal(second.wake, [[0, 1, 1, 0, 1, 1]])
    assert second.quiet_time[0, 3] == first.quiet_time[0, 3]
    frame = _kernel_frame(CHAIN[:-1])
    third = evaluate((frame[0], second.asleep, second.quiet_time, *frame[3:]), second.history)
    assert not third.lost.any()


def test_cycle_redundant_roots(evaluate):
    cycle = [(3, 1, 2), (4, 2, 3), (5, 3, 1), (6, 3, 4)]
    roots = [(1, 0, 1), (2, 0, 3)]
    previous = numpy_ref.run(*_kernel_frame(roots + cycle), **LIMITS).history
    retained = evaluate(_kernel_frame(cycle + roots[1:]), previous)
    assert not retained.lost.any()
    free = evaluate(_kernel_frame(cycle), retained.history)
    assert_array_equal(free.lost, [[0, 1, 1, 1, 1, 0]])
    assert free.history.valid.all()


def test_reordered_ids_and_endpoints(evaluate):
    large = 2**60 + 2**31 + 17
    previous = numpy_ref.run(*_kernel_frame([(large, 0, 1), (large + 1, 0, 1), (7, 1, 2), (17, 2, 4)]),
                             **LIMITS).history
    result = evaluate(_kernel_frame([(7, 2, 1, -1), (large, 1, 0, -1), (17, 4, 2), (large + 1 + 2**32, 0, 1)]),
                      previous)
    assert_array_equal(result.removed, [[0, 1, 0, 1]])
    assert_array_equal(result.wake, [[0, 0, 0, 0, 1, 0]])


def test_screen_nonbearing(evaluate):
    frame = _kernel_frame([(1, 0, 1), (2, 1, 0), (3, 1, 1), (4, 0, 2, 1, .1), (5, 0, 3), (-1, -9, 71)], 7)
    frame[6][:, 4] = np.roll(frame[8], 1, axis=1)
    frame[6][:, 5] = np.nan
    frame[7][:, 5] = np.inf
    result = evaluate(frame, group=2)
    assert_array_equal(result.history.valid, np.tile([1, 0, 0, 0, 0, 0], (7, 1)))


def test_empty_recovery(evaluate):
    previous = numpy_ref.run(*_kernel_frame(CHAIN), **LIMITS).history
    frame = _kernel_frame([])
    empty = evaluate((*frame[:4], frame[4].astype(np.int64), *frame[5:]), previous)
    assert empty.removed.all() and empty.history.edges.shape == (1, 0, 2)
    assert not evaluate(_kernel_frame(CHAIN), empty.history).wake.any()


@pytest.mark.simulator
@pytest.mark.parametrize('envs,bodies,group', [(1, 1, 1), (7, 4, 2), (129, 11, 1)])
def test_nki_stream(envs, bodies, group):
    from neuron_sim.solver.sleep.sleep_support_loss import kernel

    rng = np.random.default_rng(138)
    fixed = rng.random((envs, bodies)) < .15
    fixed[:, 0] = True
    asleep = ~fixed
    timers = rng.random(fixed.shape, dtype=np.float32)
    history = None
    for slots in (0, 1, 25, 25, 13, 0):
        ids = rng.permuted(np.tile(np.arange(slots, dtype=np.int64) + 2**50, (envs, 1)), axis=1)
        up = rng.normal(size=(envs, 3)).astype(np.float32)
        up /= np.linalg.norm(up, axis=-1, keepdims=True)
        normals = rng.normal(size=(envs, slots, 3)).astype(np.float32)
        normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
        frame = (fixed, asleep, timers, ids, rng.integers(0, bodies, (envs, slots, 2)), rng.random(ids.shape) < .85,
                 normals, rng.random(ids.shape, dtype=np.float32), up, history)
        actual = kernel.run(*frame, G=group)
        _compare(actual, numpy_ref.run(*frame))
        _thresholds(frame)
        history, asleep, timers = actual.history, actual.asleep, actual.quiet_time


def test_batch_tail_and_cutoffs(evaluate):
    rng = np.random.default_rng(138)
    frame = _kernel_frame(CHAIN, 129)
    previous = numpy_ref.run(*frame, **LIMITS).history
    frame[4][1:128] = rng.integers(0, 6, (127, 5, 2))
    frame[0][1:128, 2] = True
    frame[5][1:128] = rng.random((127, 5)) > .15
    frame[6][1:128] *= rng.choice([-1, 1], (127, 5, 1))
    frame[7][-1, -1] = .25
    frame[6][0, 0] = [.5, .5 * np.sqrt(3), 0]
    result = evaluate(frame, previous)
    assert_array_equal(result.lost[[0, 128]], [[0, 0, 0, 0, 0, 1], [0, 1, 1, 1, 1, 1]])


@pytest.mark.simulator
def test_missing_layer_detected(evaluate):
    from neuron_sim.solver.sleep.sleep_support_loss import kernel

    reach = kernel._reach

    def truncated(cx, indices, base, load, valid, depth):
        return reach(cx, indices, base, load, valid, depth - 1)

    with patch.object(kernel, '_reach', truncated), pytest.raises(AssertionError, match='supported'):
        evaluate(_kernel_frame(CHAIN))
