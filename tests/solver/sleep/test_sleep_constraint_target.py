"""Replay independent target streams through one physical build at each level.

Then an independent identity map and component traversal for constraint wakeup.
"""

from contextlib import nullcontext

import numpy as np
import pytest

from neuron_sim.solver.sleep.sleep_constraint_target import reference as numpy_ref
from neuron_sim.solver.sleep.sleep_constraint_target.reference import ConstraintTargets, run
from tests.render.export.test_render_basis_exchange import compile_replay


def _scene(nenv=1):
    def batch(values, dtype):
        return np.repeat(np.array([values], dtype), nenv, axis=0)

    base = 2**54 + 2**25
    old = numpy_ref.ConstraintTargets(batch([base, base + 1, base + 2**32], np.int64),
                                 batch([[0, -1], [1, 3], [5, 5]], np.int32),
                                 batch([1, -2, 3], np.float32), batch([0, 2, -1], np.float32),
                                 batch([True, True, True], bool))
    current = numpy_ref.ConstraintTargets(*(field.copy() for field in old))
    return dict(current=current, history=old, body_island=batch([9, 9, -1, 0, 2, 9], np.int32),
                quiet_time=batch([1, 2, 3, 4, 5, 6], np.float32), asleep=batch([True] * 6, bool),
                edges=batch([[2, 0], [4, 2], [1, 3], [4, 3], [99, -1]], np.int32),
                valid=batch([True, True, True, False, False], bool), selected=np.ones(nenv, bool))


def _check(actual, expected):
    for name, got, wanted in zip(expected._fields, actual, expected, strict=True):
        if name == 'history':
            _check(got, wanted)
        else:
            np.testing.assert_array_equal(got, wanted, strict=True, err_msg=name)


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def execute(request, tmp_path_factory):
    from neuron_sim.solver.sleep.sleep_constraint_target import kernel as device
    from tests.support import kernel_contract_checks as _testing

    kernel = device.build(nslot=3, nbody=6, nedge=5)
    launch = kernel.simulate_batch
    if request.param == 'trn2':
        sample = _scene(7)
        sample['current'].position[3, 2] += 1
        initial, launch = compile_replay(kernel, device.bind(**sample), tmp_path_factory.mktemp('target'))
        _check(device.run(**sample, kernel=kernel, launch=lambda *args: initial), numpy_ref.run(**sample))

    def compare(data):
        expected = numpy_ref.run(**data)
        with _testing.simulator_only() if request.param == 'nki' else nullcontext():
            actual = device.run(**data, kernel=kernel, launch=launch)
        _check(actual, expected)
        return actual

    return compare


def _advance(data, result):
    for name in ('history', 'body_island', 'asleep', 'quiet_time'):
        data[name] = getattr(result, name)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_three_frames(execute, nenv):
    data = _scene(nenv)
    lanes = np.arange(nenv)[:, None]
    for step in range(3):
        order = (np.arange(3) + lanes + 1) % 3
        current = numpy_ref.ConstraintTargets(*(field[lanes, order] for field in data['current']))
        data['current'] = current
        if step == 1:
            current.velocity[-1, 1] += 4
            current.position[::5, 0] -= 1
            data['valid'][::2, 3] = True
        result = execute(data)
        assert not result.removed.any()
        assert result.changed.any() == (step == 1)
        if step == 1:
            assert result.changed[-1, 1]
        _advance(data, result)


def test_disable_restore(execute):
    data = _scene()
    original = data['history']
    current = data['current']
    current.enabled[0, 1] = False
    current.body[0, 1] = [-9, 77]
    current.constraint_id[0, 1] = -1
    current.position[0, 1], current.velocity[0, 1] = np.nan, np.inf
    disabled = execute(data)
    np.testing.assert_array_equal(np.flatnonzero(disabled.source), [1, 3])
    _advance(data, disabled)
    assert not execute(data).wake.any()
    data['current'] = original
    restored = execute(data)
    assert restored.changed[0, 1] and not restored.removed.any()


@pytest.mark.parametrize('field', ['position', 'velocity'])
def test_adjacent_value(execute, field):
    data = _scene()
    values = getattr(data['current'], field)
    values[0, 1] = np.nextafter(values[0, 1], np.float32(0))
    data['current'].velocity[0, 0] = -0.
    np.testing.assert_array_equal(execute(data).changed, [[False, True, False]])


def test_adjacent_to_zero(execute):
    data = _scene()
    data['current'].velocity[0, 0] = np.nextafter(np.float32(0), np.float32(1))
    assert execute(data).changed[0, 0]


def test_fixed_ends(execute):
    data = _scene()
    data['current'].body[0, 0] = -1
    data['history'].enabled[0, 0] = False
    result = execute(data)
    assert result.changed[0, 0] and not result.source.any() and not result.wake.any()


def test_stale_unselected(execute):
    data = _scene(7)
    data['selected'][::2] = False
    data['history'].position[::2] = np.nan
    data['current'].constraint_id[::2] = -1
    data['valid'][::2] = True
    data['asleep'][::2, 0] = False
    result = execute(data)
    assert not result.wake.any() and np.isnan(result.history.position[::2]).all()


def test_remove_all_after_split(execute):
    data = _scene()
    data['current'].enabled[:] = False
    data['current'].body[:] = -1
    data['valid'][:] = False
    result = execute(data)
    assert result.removed.all() and not result.changed.any()
    np.testing.assert_array_equal(np.flatnonzero(result.wake), [0, 1, 3, 5])


def test_random_graph_replay(execute):
    rng = np.random.default_rng(144)
    data = _scene(129)
    for _ in range(3):
        current = data['current']
        current.enabled[:] = rng.random(current.enabled.shape) < .7
        current.body[:] = rng.integers(-1, 6, current.body.shape)
        current.constraint_id[:, 2] = rng.integers(0, 10, 129)
        data['edges'][:] = rng.integers(0, 6, data['edges'].shape)
        data['valid'][:] = rng.random(data['valid'].shape) < .6
        data['selected'][:] = rng.random(129) < .8
        data['asleep'][:] = rng.random(data['asleep'].shape) < .7
        _advance(data, execute(data))


def test_rebind_both_pairs(execute):
    data = _scene(7)
    data['current'].body[::2, 1] = [0, 5]
    data['current'].body[1::2, 1] = [3, 1]
    data['valid'][:] = False
    result = execute(data)
    np.testing.assert_array_equal(np.flatnonzero(result.source[0]), [0, 1, 3, 5])
    np.testing.assert_array_equal(np.flatnonzero(result.source[1]), [1, 3])
    assert not result.removed.any()


def test_replace_identity(execute):
    data = _scene(7)
    data['current'].constraint_id[::2, 0] += 2**32 * 2
    data['current'].constraint_id[1::2, 0] += 3
    result = execute(data)
    assert result.removed[:, 0].all() and result.changed[:, 0].all()
    np.testing.assert_array_equal(np.flatnonzero(result.wake[0]), [0, 2, 4])


def test_mixed_merge_and_split(execute):
    data = _scene()
    data['asleep'][0, 5] = False
    data['edges'][0, 4] = [5, 1]
    data['valid'][:] = True
    merged = execute(data)
    assert merged.wake.all() and not merged.source.any() and merged.resumed.sum() == 5
    _advance(data, merged)
    data['valid'][0, [0, 3]] = False
    split = execute(data)
    np.testing.assert_array_equal(split.body_island, [[0, 1, 2, 1, 2, 1]])
    assert not split.wake.any()


def test_dynamic_selection_and_tail(execute):
    data = _scene(129)
    data['history'].enabled[:] = False
    data['selected'][::2] = False
    data['quiet_time'][:, 4] += np.arange(129)
    data['current'].position[:, 1] += np.arange(129)
    data['current'].body[-1, 1] = [-1, 4]
    before = execute(data)
    assert not before.wake[-1].any() and before.quiet_time[-1, 4] == 133
    _advance(data, before)
    data['selected'][:] = True
    after = execute(data)
    assert after.changed[-1].all() and not after.changed[1].any()


@pytest.mark.simulator
def test_wrong_history_detected(execute):
    from neuron_sim.solver.sleep.sleep_constraint_target import kernel as device

    data = _scene()
    data['current'].position[0, 2] = 11
    result = execute(data)
    with pytest.raises(AssertionError, match='position'):
        _check(result._replace(history=data['history']), numpy_ref.run(**data))
    _advance(data, result)
    assert not execute(data).changed.any()
    data['history'].constraint_id[0, 1] = data['history'].constraint_id[0, 0]
    for runner in (device.run, numpy_ref.run):
        with pytest.raises(ValueError, match='unique'):
            runner(**data)


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def records(dtype, rows):
    return ConstraintTargets(np.array([[row[0] for row in rows]], np.int64),
                             np.array([[row[1:3] for row in rows]], np.int32).reshape(1, len(rows), 2),
                             np.array([[row[3] for row in rows]], dtype),
                             np.array([[row[4] for row in rows]], dtype),
                             np.array([[row[5] for row in rows]], bool))


def sleeping(dtype):
    edges = np.array([[[1, 2], [4, 5], [0, 1], [3, 4], [2, 3], [99, -2]]])
    return (np.full((1, 7), 9, np.int32), np.arange(1, 8, dtype=dtype)[None], np.ones((1, 7), bool),
            edges, np.array([[True, True, True, True, False, False]]))


@pytest.mark.parametrize('event', ['create', 'disable', 'position', 'velocity', 'replace', 'steady'])
def test_event_and_commit(dtype, event):
    history = records(dtype, [(17, 2, 5, 1, -1, event != 'create')])
    current = records(dtype, [(18 if event == 'replace' else 17, 2, 5, 1, -1, event != 'disable')])
    if event in ('position', 'velocity'):
        field = getattr(current, event)
        field[:] = np.nextafter(field, dtype(0))
    result = run(current, history, *sleeping(dtype))
    assert result.changed.item() == (event not in ('steady', 'disable'))
    assert result.removed.item() == (event in ('disable', 'replace'))
    pulse = event != 'steady'
    np.testing.assert_array_equal(result.source, [[False, False, pulse, False, False, pulse, False]])
    np.testing.assert_array_equal(result.wake, [[pulse] * 6 + [False]])
    np.testing.assert_array_equal(result.quiet_time, [[0] * 6 + [7]] if pulse else [list(range(1, 8))])
    for actual, expected in zip(result.history, current, strict=True):
        np.testing.assert_array_equal(actual, expected, strict=True)
        assert not np.shares_memory(actual, expected)
    repeat = run(current, result.history, *sleeping(dtype))
    assert not (repeat.changed.any() or repeat.removed.any() or repeat.wake.any())
    if event == 'disable':
        restored = run(history, repeat.history, *sleeping(dtype))
        np.testing.assert_array_equal(restored.wake, result.wake)


def test_identity_not_slot_or_pair(dtype):
    rows = [(5, 0, -1, 3, 4, True), (2**54 + 1, 0, -1, 8, 2, True), (2**54, 6, 6, 8, 2, True)]
    history = records(dtype, rows)
    current = records(dtype, rows[::-1])
    shuffled = run(current, history, *sleeping(dtype))
    assert not (shuffled.changed.any() or shuffled.removed.any() or shuffled.wake.any())
    current.position[0, 1:] = [3, 8]
    result = run(current, shuffled.history, *sleeping(dtype))
    np.testing.assert_array_equal(result.changed, [[False, True, True]])
    np.testing.assert_array_equal(result.wake, [[True] * 3 + [False] * 4])


def test_removed_after_split_uses_old_pair(dtype):
    history = records(dtype, [(31, 0, 6, 4, 5, True)])
    current = records(dtype, [(-1, 3, 4, np.nan, np.inf, False)])
    result = run(current, history, *sleeping(dtype))
    assert result.removed.item() and not result.changed.item()
    np.testing.assert_array_equal(np.flatnonzero(result.source), [0, 6])
    np.testing.assert_array_equal(np.flatnonzero(result.wake), [0, 1, 2, 6])
    np.testing.assert_array_equal(result.quiet_time, [[0, 0, 0, 4, 5, 6, 0]])
    assert not run(current, result.history, *sleeping(dtype)).wake.any()


def test_rebind_and_inactive_garbage(dtype):
    disabled = (7, -5, 100, np.nan, np.inf, False)
    history = records(dtype, [(7, -1, 6, 0, 0, True), disabled])
    current = records(dtype, [disabled, (7, 4, -1, 0, 0, True)])
    result = run(current, history, *sleeping(dtype))
    np.testing.assert_array_equal(result.changed, [[False, True]])
    assert not result.removed.any()
    np.testing.assert_array_equal(np.flatnonzero(result.source), [4, 6])
    np.testing.assert_array_equal(np.flatnonzero(result.wake), [3, 4, 5, 6])


def test_empty_and_mixed_merge(dtype):
    empty = records(dtype, [])
    state = sleeping(dtype)
    state[2][0, 1] = False
    result = run(empty, empty, *state)
    assert not result.source.any()
    np.testing.assert_array_equal(np.flatnonzero(result.wake), [0, 1, 2])
    np.testing.assert_array_equal(np.flatnonzero(result.resumed), [0, 2])


@pytest.mark.parametrize('bad', ['duplicate', 'negative', 'endpoint', 'nan'])
def test_reject_only_selected_live_errors(dtype, bad):
    clean = records(dtype, [(9, 2, 1, 0, 0, True), (4, 6, 0, 1, 1, True)])
    invalid = ConstraintTargets(*(field.copy() for field in clean))
    if bad == 'endpoint':
        invalid.body[0, 1, 0] = 7
    elif bad == 'nan':
        invalid.velocity[0, 1] = np.nan
    else:
        invalid.constraint_id[0, 1] = 9 if bad == 'duplicate' else -1
    for current, history in ((invalid, clean), (clean, invalid)):
        with pytest.raises(ValueError):
            run(current, history, *sleeping(dtype))
        state = sleeping(dtype)
        state[-1][:] = True
        result = run(current, history, *state, selected=False)
        for actual, expected in zip(result.history, history, strict=True):
            np.testing.assert_array_equal(actual, expected, strict=True)
        np.testing.assert_array_equal(result.body_island, state[0])
        assert not (result.wake.any() or result.changed.any() or result.removed.any())


def identity_map(batch, env):
    return {batch.constraint_id[env, slot]: (slot, tuple(batch.body[env, slot]),
                                            batch.position[env, slot], batch.velocity[env, slot])
            for slot, live in enumerate(batch.enabled[env]) if live}


def reference(current, history, labels, timers, asleep, edges, valid, selected):
    committed = ConstraintTargets(*(field.copy() for field in history))
    changed = np.zeros_like(current.enabled)
    removed = np.zeros_like(changed)
    source = np.zeros_like(asleep)
    wake = np.zeros_like(asleep)
    labels = labels.copy()
    for env in np.flatnonzero(selected):
        old, new = identity_map(history, env), identity_map(current, env)
        for key in old.keys() | new.keys():
            if key in old and key in new and old[key][1:] == new[key][1:]:
                continue
            if key in new:
                changed[env, new[key][0]] = True
            else:
                removed[env, old[key][0]] = True
            for mapping in (old, new):
                if key in mapping:
                    for body in mapping[key][1]:
                        if body != -1:
                            source[env, body] = True
        for dest, field in zip(committed, current, strict=True):
            dest[env] = field[env]

        neighbors = [set() for _ in asleep[env]]
        for left, right in edges[env, valid[env]]:
            neighbors[left].add(right)
            neighbors[right].add(left)
        unseen = set(range(len(neighbors)))
        number = 0
        while unseen:
            stack = [min(unseen)]
            component = []
            while stack:
                body = stack.pop()
                if body in unseen:
                    unseen.remove(body)
                    component.append(body)
                    stack.extend(neighbors[body])
            labels[env, component] = number
            number += 1
            if source[env, component].any() or len(set(asleep[env, component])) > 1:
                wake[env, component] = True
    return (committed, changed, removed, source, wake, asleep & wake, labels,
            np.where(wake, 0, timers), asleep & ~wake)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_multiframe_identity_and_graph(dtype, nenv):
    rng = np.random.default_rng(4400 + nenv)
    shape = (nenv, 6)
    bodies = (nenv, 13)
    ids = np.broadcast_to(np.arange(6) * 13 + 100, shape)
    pairs = rng.integers(-1, 13, (*shape, 2))
    position, velocity = rng.normal(size=(2, *shape)).astype(dtype)
    enabled = np.zeros(shape, bool)
    history = ConstraintTargets(ids, pairs, position.copy(), velocity.copy(), enabled.copy())
    labels = rng.integers(-1, 50, bodies, dtype=np.int32)
    timers = rng.random(bodies).astype(dtype)
    asleep = rng.random(bodies) < .85
    for frame in range(12):
        enabled ^= rng.random(shape) < .18
        position[rng.random(shape) < .08] += 1
        velocity[rng.random(shape) < .09] -= 2
        order = rng.random(shape).argsort(axis=1)
        current = ConstraintTargets(*(field[np.arange(nenv)[:, None], order]
                                      for field in (ids, pairs, position, velocity, enabled)))
        edges = rng.integers(0, 13, (nenv, 10, 2))
        valid = rng.random((nenv, 10)) < .7
        selected = (np.arange(nenv) + frame) % 4 != 2
        args = current, history, labels, timers, asleep, edges, valid
        expected = reference(*args, selected)
        for field in (*current, *history, *args[2:], selected):
            field.flags.writeable = False
        result = run(*args, selected=selected)
        for actual, wanted in zip((*result.history, *result[1:]), (*expected[0], *expected[1:]), strict=True):
            np.testing.assert_array_equal(actual, wanted, strict=True)
        history, labels, timers, asleep = result.history, result.body_island, result.quiet_time, result.asleep
