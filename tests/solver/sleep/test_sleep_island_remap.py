"""Check current-frame connectivity against DFS and a body-keyed history.

Then cross-frame checks on NKI and on lowered trn2 programs.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.solver.sleep.sleep_island_remap.reference import run
from neuron_sim.solver.sleep.sleep_island_remap.reference import run as reference
from tests.support import compiled


def _reference(history, sleeping, edges, valid, wake):
    neighbors = [set() for _ in history]
    for left, right in edges[valid]:
        neighbors[left].add(right)
        neighbors[right].add(left)
    labels = np.full(len(history), -1, np.int32)
    members = np.zeros((len(history), len(history)), bool)
    timers = np.zeros_like(history)
    island_time = np.zeros_like(timers)
    asleep = np.zeros(len(history), bool)
    propagated = np.zeros_like(asleep)
    count = 0
    for start in range(len(history)):
        if labels[start] >= 0:
            continue
        stack = [start]
        group = []
        while stack:
            body = stack.pop()
            if labels[body] >= 0:
                continue
            labels[body] = count
            group.append(body)
            stack.extend(neighbors[body])
        states = {sleeping[body] for body in group}
        reset = len(states) > 1 or any(wake[body] for body in group)
        for body in group:
            members[count, body] = True
            propagated[body] = reset
            if not reset:
                timers[body] = history[body]
                asleep[body] = sleeping[body]
        island_time[count] = min(timers[body] for body in group)
        count += 1
    return np.int32(count), labels, members, timers, island_time, asleep, propagated


def _reference_check(previous, edges, valid, wake):
    _, timers, asleep = previous
    inputs = (*previous, edges, valid, wake)
    for field in inputs:
        field.flags.writeable = False
    result = run(*inputs)
    expected = [_reference(*frame) for frame in zip(timers, asleep, edges, valid, wake, strict=True)]
    fields = tuple(np.stack(column) for column in zip(*expected, strict=True))
    for name, actual, target in zip(result._fields, result, fields, strict=True):
        np.testing.assert_array_equal(actual, target, strict=True, err_msg=name)
    return result.body_island, result.quiet_time, result.asleep


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('pairs', [
    pytest.param([], id='isolates'),
    pytest.param([(3, 3)], id='self'),
    pytest.param([(4, 1), (1, 4), (4, 1)], id='duplicates'),
    pytest.param([(0, 3), (3, 5), (5, 0), (2, 4)], id='cycle'),
    pytest.param([(5, 4), (4, 3), (3, 2), (2, 1), (1, 0)], id='chain'),
    pytest.param([(2, 0), (2, 4), (5, 1), (3, 1)], id='interleaved'),
])
@pytest.mark.parametrize('state', ['sleeping', 'awake', 'mixed', 'source'])
def test_graph(dtype, pairs, state):
    labels = np.array([[81, 81, -1, 9, 9, -1]], np.int32)
    timers = np.array([[.37, .02, 0, .91, .13, .52]], dtype)
    asleep = np.full(labels.shape, state != 'awake')
    asleep[0, 5] = state not in ('mixed', 'awake')
    wake = np.zeros_like(asleep)
    wake[0, 4] = state == 'source'
    edges = np.array(pairs, np.int32).reshape(1, -1, 2)
    _reference_check((labels, timers, asleep), edges, np.ones(edges.shape[:2], bool), wake)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_bridge_removal_and_reconnect(dtype):
    edges = np.array([[[0, 2], [2, 3], [3, 1], [4, 5], [-1, 999]]], np.int32)
    initial = (np.array([[2, 0, 2, 0, 1, 1]]), np.array([[.8, .3, .7, .6, .5, .4]], dtype),
               np.ones((1, 6), bool))
    previous = initial
    for bridge, source in [(True, False), (False, True), (True, False), (False, False)]:
        valid = np.array([[True, bridge, True, True, False]])
        wake = np.array([[source, False, False, False, False, False]])
        previous = _reference_check(previous, edges, valid, wake)
        np.testing.assert_array_equal(previous[1][:, 4:], initial[1][:, 4:])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_batch_and_relabel(dtype, nenv):
    rng = np.random.default_rng(14)
    shape = (nenv, 17)
    labels = rng.integers(0, 5, shape, dtype=np.int32)
    timers = rng.random(shape, dtype=dtype)
    asleep = rng.random(shape) < .7
    edges = rng.integers(0, shape[1], (nenv, 24, 2))
    valid = rng.random(edges.shape[:2]) < .45
    wake = rng.random(shape) < .08
    _reference_check((labels, timers, asleep), edges, valid, wake)
    _reference_check((100 - labels, timers, asleep), edges[:, ::-1, ::-1], valid[:, ::-1], wake)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_empty(dtype):
    empty = np.empty((1, 0), bool)
    _reference_check((empty.astype(np.int32), empty.astype(dtype), empty), np.empty((1, 0, 2), int), empty, empty)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('endpoint', [-1, 2])
def test_invalid_enabled_endpoint(dtype, endpoint):
    mask = np.zeros((1, 2), bool)
    with pytest.raises(ValueError, match='endpoint'):
        run(mask.astype(int), mask.astype(dtype), mask, np.array([[[0, endpoint]]]), np.array([[True]]), mask)


def _compiled(inputs, group, folder):
    from neuron_sim.solver.sleep.sleep_island_remap import kernel

    data = kernel.bind(*inputs)
    nenv, nbody = inputs[0].shape
    program = kernel.build(G=group, nbody=nbody, nedge=inputs[4].shape[1])
    compile_trn2 = compiled.namespace()['compile_trn2']
    chunks = []
    for index, args in enumerate(program.batches(data)):
        path = folder / str(index)
        path.mkdir(parents=True)
        neff, raw = compile_trn2(program.function, *args, artifacts_dir=str(path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert (path / 'sg00/instruction_stats.txt').stat().st_size > 0
        fields = []
        for name, values in zip(program.writes, raw, strict=True):
            tail = () if name == 'nisland' else (nbody, nbody) if name == 'members' else (nbody,)
            assert values.shape[:2] == (128, group)
            assert values.dtype == (np.float32 if name in ('quiet_time', 'island_time') else np.int32)
            if name in ('members', 'asleep', 'wake'):
                assert ((values == 0) | (values == 1)).all()
                values = values.astype(bool)
            fields.append(values.reshape(128 * group, *tail))
        chunks.append(fields)
    return kernel.SleepRemap(*(np.concatenate(parts)[:nenv] for parts in zip(*chunks, strict=True)))


def _check(level, folder, inputs, group=1):
    from neuron_sim.solver.sleep.sleep_island_remap import kernel
    from tests.support.kernel_contract_checks import simulator_only

    for field in inputs:
        field.flags.writeable = False
    expected = reference(*inputs)
    if level == 'level1':
        with simulator_only():
            actual = kernel.run(*inputs, G=group)
    else:
        actual = _compiled(inputs, group, folder)
    for name, result, target in zip(expected._fields, actual, expected, strict=True):
        if target.dtype != np.float32:
            np.testing.assert_array_equal(result, target, strict=True, err_msg=name)
            continue
        assert result.shape == target.shape and result.dtype == target.dtype
        finite = np.isfinite(target)
        np.testing.assert_array_equal(result[~finite], target[~finite], strict=True, err_msg=name)
        ratio = np.zeros(target.shape, np.float64)
        wanted = target[finite].astype(np.float64)
        ratio[finite] = np.abs(result[finite] - wanted) / (np.abs(wanted) + 1)
        env, body = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[env, body] <= 16 * np.finfo(np.float32).eps, name
    return actual.body_island, actual.quiet_time, actual.asleep


@pytest.mark.parametrize('level', [pytest.param('level1', marks=pytest.mark.simulator),
                                   pytest.param('level2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('pairs,state', [
    pytest.param([], 'mixed', id='zero-slots'),
    pytest.param([(4, 4)], 'source', id='self-wake'),
    pytest.param([(1, 4), (4, 1), (1, 4)], 'sleep', id='duplicates'),
    pytest.param([(0, 3), (3, 5), (5, 0), (2, 4)], 'mixed', id='cycle'),
    pytest.param([(5, 4), (4, 3), (3, 2), (2, 1), (1, 0)], 'source', id='reverse-chain'),
    pytest.param([(0, 2), (1, 3), (4, 2), (5, 1)], 'awake', id='interleaved'),
    pytest.param([(0, 5), (1, 4), (3, 2), (4, 2), (5, 3)], 'sleep', id='merge-subtrees'),
    pytest.param([(2, 4), (0, 3), (5, 1)], 'disabled', id='masked-garbage'),
    pytest.param([(0, 2), (2, 3), (1, 4)], 'nonfinite', id='inherited-nan-inf'),
    pytest.param([(0, 2), (2, 3), (1, 4)], 'reset', id='reset-nan-inf'),
])
def test_components(level, tmp_path, pairs, state):
    labels = np.array([[2**40, -1, 3, -1, 3, 3]], np.int64)
    timers = np.array([[.8, .25, .57, .42, .03, 0]], np.float32)
    sleeping = np.full(labels.shape, state != 'awake')
    if state == 'mixed':
        sleeping[0, [4, 5]] = False
    wake = np.zeros_like(sleeping)
    if state == 'source':
        wake[0, 4] = True
    if state in ('nonfinite', 'reset'):
        timers[0, [0, 1, 4, 5]] = [np.nan, np.inf, np.inf, -np.inf]
        wake[0, [1, 3, 5]] = state == 'reset'
    edges = np.array(pairs, np.int64).reshape(1, -1, 2)
    valid = np.full(edges.shape[:2], state != 'disabled')
    edges[~valid] = [-100, 2**40]
    if state == 'disabled':
        edges[0, 1] = [0, 3]
    _check(level, tmp_path, (labels, timers, sleeping, edges, valid, wake))


@pytest.mark.parametrize('level', [pytest.param('level1', marks=pytest.mark.simulator),
                                   pytest.param('level2', marks=pytest.mark.compiled)])
def test_single_body(level, tmp_path):
    labels = np.full((7, 1), -1, np.int32)
    timers = np.arange(7, dtype=np.float32)[:, None] / 8
    sleeping = np.ones_like(labels, bool)
    edges = np.zeros((7, 1, 2), np.int32)
    _check(level, tmp_path, (labels, timers, sleeping, edges, sleeping, timers > .5))


@pytest.mark.parametrize('level', [pytest.param('level1', marks=pytest.mark.simulator),
                                   pytest.param('level2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('nenv,group', [(1, 1), (7, 1), (129, 1), (257, 2)])
def test_dynamic_graph(level, tmp_path, nenv, group):
    rng = np.random.default_rng(114 + nenv)
    shape = (nenv, 17)
    labels = rng.integers(-1, 6, shape, dtype=np.int32)
    timers = rng.random(shape, dtype=np.float32)
    asleep = rng.random(shape) < .8
    edges = rng.integers(0, shape[1], (nenv, 24, 2), dtype=np.int32)
    valid = rng.random(edges.shape[:2]) < .55
    edges[~valid] = [-1, 9999]
    wake = rng.random(shape) < .07
    if nenv > 1:
        timers[-1, :3] = [np.nan, np.inf, -np.inf]
        valid[-1] = False
        edges[-1] = [0, 1]
        wake[-1, :3] = False
    _check(level, tmp_path, (labels, timers, asleep, edges, valid, wake), group)


@pytest.mark.parametrize('level', [pytest.param('level1', marks=pytest.mark.simulator),
                                   pytest.param('level2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_split_merge_sequence(level, tmp_path, nenv):
    rng = np.random.default_rng(14)
    shape = (nenv, 6)
    history = (rng.integers(-5, 12, shape), rng.random(shape, dtype=np.float32), np.ones(shape, bool))
    permutations = np.stack([rng.permutation(6) for _ in range(nenv)])
    env = np.arange(nenv)
    for frame, slots in enumerate(([0, 1, 2, 3], [0, 2, 3], [3, 2, 0], [1, 0, 3, 2], [], [3, 1, 0, 2])):
        pairs = np.array([[0, 2], [2, 3], [3, 1], [4, 5]])[slots]
        edges = permutations[:, pairs]
        valid = np.ones(edges.shape[:2], bool)
        if slots:
            valid[1::3, slots.index(3)] = False
            edges[~valid] = [-1, 999]
        wake = np.zeros(shape, bool)
        if frame == 1:
            wake[env, permutations[:, 0]] = True
        if frame == 2:
            history = (100 - history[0], *history[1:])
            edges = edges[:, :, ::-1]
        history = _check(level, tmp_path / str(frame), (*history, edges, valid, wake))
