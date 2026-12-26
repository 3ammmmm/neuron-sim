"""Two-level checks of the physical reset ports, including feedback across launches.

Then independent graph traversal and per-island reset transitions.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.solver.sleep.sleep_commit import reference as sleep_commit
from neuron_sim.solver.sleep.sleep_commit.reference import SleepState
from neuron_sim.solver.sleep.sleep_reset_history.reference import ResetHistory, run
from tests.support import compiled
from tests.support.chip_probe import resources


def _compiled(kernel, args, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    compile_trn2 = compiled.namespace()['compile_trn2']
    folder.mkdir(parents=True)
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
        neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    report = resources(folder)
    assert 0 < report['sbuf_bytes_per_partition'] <= kernel.sbuf_peak <= _conv.CAPACITY
    assert report['instructions']['DMA'] <= kernel.instructions['DMA']
    return outputs


def _launch(kernel, level, folder, previous, target, edges, valid, env_reset, body_reset, frozen):
    from tests.support import kernel_contract_checks as _testing

    count, bodies = body_reset.shape
    state = previous.state
    record = np.concatenate((*state[:4], previous.quiet_time[..., None]), axis=2)
    slots = np.concatenate((edges, valid[..., None]), axis=2)
    if not slots.shape[1]:
        slots = np.zeros((count, 1, 3), np.int32)
    fields = (record, np.concatenate(target[:3], axis=2), previous.body_island, state.sleeping, previous.wake,
              slots, env_reset, body_reset, frozen)
    chunks = []
    batch = 128 * kernel.G
    for start in range(0, count, batch):
        rows = np.arange(start, start + batch)
        rows[rows >= count] = 0
        args = tuple(np.ascontiguousarray(field[rows], dtype=dtype).reshape(shape)
                     for field, dtype, shape in zip(fields, kernel.dtypes, kernel.shapes, strict=True))
        if level == 'nki':
            with _testing.simulator_only():
                outputs = kernel.simulate_batch(*args)
        else:
            outputs = _compiled(kernel, args, folder / str(start))
        chunks.append(outputs)
    labels, affected, wake, packed, sleeping = (
        np.concatenate(parts).reshape(-1, bodies, parts[0].shape[-1])[:count]
        for parts in zip(*chunks, strict=True))
    assert labels.dtype == affected.dtype == wake.dtype == sleeping.dtype == np.int32
    assert packed.dtype == np.float32
    result = SleepState(packed[..., :3], packed[..., 3:7], packed[..., 7:13], packed[..., 13:19], sleeping[..., 0])
    return ResetHistory(labels[..., 0], affected[..., 0], packed[..., 19], wake[..., 0], result)


def _kernel_check(actual, expected):
    worst = 0.0
    names = (*expected._fields[:-1], *expected.state._fields)
    for name, got, ref in zip(names, (*actual[:-1], *actual.state), (*expected[:-1], *expected.state), strict=True):
        if ref.dtype == np.float32:
            bound = 16 * np.finfo(np.float32).eps * (np.abs(ref.astype(np.float64)) + 1)
            worst = max(worst, np.max(np.abs(got.astype(np.float64) - ref) / bound))
            np.testing.assert_array_equal(got.view(np.uint32), ref.view(np.uint32), err_msg=name, strict=True)
        else:
            np.testing.assert_array_equal(got, ref.astype(np.int32), err_msg=name, strict=True)
    assert worst <= 1


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('mode,count,bodies,slots,steps,group', [
    ('split', 1, 8, 0, 1, 1),
    ('chain', 7, 8, 5, 1, 1),
    ('mixed', 7, 8, 5, 1, 1),
    ('full', 7, 8, 7, 1, 1),
    ('repeat', 1, 8, 5, 3, 1),
    ('random', 129, 11, 13, 1, 2),
    ('tail', 129, 8, 5, 3, 1),
    ('singleton', 7, 1, 1, 1, 1),
])
def test_reset(level, mode, count, bodies, slots, steps, group, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.sleep.sleep_reset_history import kernel as sleep_reset_history

    kernel = sleep_reset_history.build(bodies, slots, G=group)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    rng = np.random.default_rng(131 + count)
    shape = (count, bodies)

    def snapshot():
        return SleepState(*(rng.standard_normal((*shape, width), dtype=np.float32) for width in (3, 4, 6, 6)),
                          np.ones(shape, bool))

    state = snapshot()
    old = rng.integers(-2, 7, shape, dtype=np.int32)
    wake = np.ones(shape, bool)
    if bodies == 8:
        old[:] = [2**28, 2**28, 10, 10, 17, 17, 2**28 + 1, -1]
        state.sleeping[:, 3] = False
        state.qvel[:, 6, 0] = -0.0
    else:
        state.sleeping[:] = rng.random(shape) < .5
        wake[:] = rng.random(shape) < .5
    actual = expected = ResetHistory(old, np.zeros(shape, bool), rng.random(shape, dtype=np.float32) + 1, wake, state)
    for step in range(steps):
        target = snapshot()
        edges = np.full((count, slots, 2), 999, np.int32)
        valid = np.zeros((count, slots), bool)
        env_reset = np.zeros(count, bool)
        body_reset = np.zeros(shape, bool)
        frozen = np.zeros(count, bool)
        if mode in ('chain', 'repeat', 'tail'):
            links = ([(2, 1), (3, 4)], [(5, 6), (2, 3), (1, 2)], [(6, 5), (3, 1)])[step]
            edges[:, :len(links)] = links
            valid[:, :len(links)] = True
            body_reset[-1, 0 if step != 1 else 2] = True
            if mode == 'chain':
                body_reset[0, 0] = True
                frozen[1:3] = True
                env_reset[2:4] = True
            elif mode == 'repeat':
                body_reset[0, 0] = True
            elif mode == 'tail':
                frozen[::3] = True
                body_reset[127, 6] = step == 2
        elif mode == 'split':
            body_reset[:, 0] = True
            old[:, 4:] = -1
            body_reset[:, 4] = True
        elif mode == 'mixed':
            edges[:, :4] = [(1, 3), (4, 1), (1, 4), (7, 7)]
            valid[:, :4] = True
            edges[:, 4] = [0, 7]
            frozen[1] = True
        elif mode == 'full':
            edges[:] = [(6, 7), (5, 6), (4, 5), (3, 4), (2, 3), (1, 2), (0, 1)]
            valid[:] = True
            env_reset[::2] = True
            frozen[::3] = True
            body_reset[1, 7] = True
        else:
            edges[:] = rng.integers(0, bodies, edges.shape)
            valid[:] = rng.random(valid.shape) < .65
            env_reset[:] = rng.random(count) < .1
            body_reset[:] = rng.random(shape) < .13
            frozen[:] = rng.random(count) < .2
        masks = dict(env_reset=env_reset, body_reset=body_reset, frozen=frozen)
        expected = run(expected.state, target, expected.body_island, expected.quiet_time, expected.wake,
                       edges, valid, **masks)
        actual = _launch(kernel, level, tmp_path / str(step), actual, target, edges, valid, **masks)
        _kernel_check(actual, expected)
        if step == 0 and mode in ('chain', 'tail'):
            np.testing.assert_array_equal(actual.affected[-1], [1, 1, 1, 1, 1, 1, 0, 0])
            np.testing.assert_array_equal(actual.body_island[-1], [0, 1, 1, 2, 2, 3, 4, 5])


def _case(dtype, nenv=1, nbody=8, nedge=4):
    shape = (nenv, nbody)
    index = np.arange(nenv * nbody, dtype=dtype).reshape(shape)

    def snapshot(offset):
        values = index[..., None] + offset + np.arange(6, dtype=dtype) / 8
        quat = np.zeros((*shape, 4), dtype)
        quat[..., int(offset < 0)] = 1
        return SleepState(values[..., :3].copy(), quat, values.copy(), values + 10, np.ones(shape, bool))

    return dict(state=snapshot(1), target=snapshot(-20), body_island=index.astype(np.int32) // 2,
                quiet_time=index / 16 + 1, wake=np.ones(shape, bool),
                edges=np.full((nenv, nedge, 2), -1, np.int32), valid=np.zeros((nenv, nedge), bool),
                env_reset=np.zeros(nenv, bool), body_reset=np.zeros(shape, bool), frozen=np.zeros(nenv, bool))


def _groups(graph):
    visited = set()
    for start in range(len(graph)):
        if start in visited:
            continue
        group = {start}
        stack = [start]
        while stack:
            for neighbor in graph[stack.pop()]:
                if neighbor not in group:
                    group.add(neighbor)
                    stack.append(neighbor)
        visited.update(group)
        yield group


def _reference(state, target, body_island, quiet_time, wake, edges, valid, env_reset, body_reset, frozen):
    labels = body_island.astype(np.int64)
    affected = np.zeros_like(body_reset)
    timers, history = quiet_time.copy(), wake.copy()
    result = SleepState(*(field.copy() for field in state))
    for env, old in enumerate(body_island):
        if frozen[env]:
            continue
        graph = [set() for _ in old]
        for left, right in edges[env, valid[env]]:
            graph[left].add(right)
            graph[right].add(left)
        islands = list(_groups(graph))
        first = {}
        for body, label in enumerate(old):
            if label >= 0:
                peer = first.setdefault(label, body)
                graph[body].add(peer)
                graph[peer].add(body)
        chosen = set(range(len(old))) if env_reset[env] else set(np.flatnonzero(body_reset[env]))
        for group in _groups(graph):
            if chosen & group:
                affected[env, list(group)] = True
        for number, island in enumerate(islands):
            mixed = len({state.sleeping[env, body] for body in island}) > 1
            for body in island:
                key = env, body
                labels[key] = number
                if not (mixed or affected[key]):
                    continue
                timers[key] = 0
                history[key] = result.sleeping[key] = False
                result.qacc_warmstart[key] = 0
                if body in chosen:
                    result.xpos[key] = target.xpos[key]
                    result.xquat[key] = target.xquat[key]
                    result.qvel[key] = target.qvel[key]
                elif state.sleeping[key]:
                    result.qvel[key] = 0
    return labels, affected, timers, history, *result


def _check(case):
    expected = _reference(**case)
    inputs = [field for value in case.values() for field in (value if isinstance(value, tuple) else (value,))]
    for field in inputs:
        field.flags.writeable = False
    actual = run(**case)
    for got, want in zip((*actual[:-1], *actual.state), expected, strict=True):
        np.testing.assert_array_equal(got, want)
        if want.dtype.kind == 'f':
            assert got.dtype == want.dtype
            np.testing.assert_array_equal(got.view(f'u{got.itemsize}'), want.view(f'u{want.itemsize}'))
        else:
            assert got.dtype.kind == want.dtype.kind
        assert not any(np.shares_memory(got, field) for field in inputs)
    return actual


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_cut_and_alternating_links(dtype):
    case = _case(dtype)
    case['body_reset'][0, 0] = True
    case['edges'][0] = [(0, 1), (2, 1), (3, 4), (6, 7)]
    case['valid'][0] = [False, True, True, True]
    case['state'].sleeping[0, 4:6] = False
    result = _check(case)
    assert result.body_island.tolist() == [[0, 1, 1, 2, 2, 3, 4, 4]]
    assert result.affected.tolist() == [[True] * 6 + [False] * 2]


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('mode', ['none', 'whole', 'local', 'frozen', 'mixed'])
def test_boundary(dtype, mode):
    case = _case(dtype)
    case['body_island'][0] = [-1, -1, 90, 7, 90, 7, 8, 8]
    case['env_reset'][0] = mode in ('whole', 'frozen')
    case['frozen'][0] = mode == 'frozen'
    case['body_reset'][0, [0, 4]] = mode in ('local', 'frozen')
    if mode == 'mixed':
        case['state'].sleeping[0, 1] = False
        case['edges'][0, 0] = [0, 1]
        case['valid'][0, 0] = True
    _check(case)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_repeated_rounds(dtype, nenv):
    rng = np.random.default_rng(3107 + nenv)
    case = _case(dtype, nenv, 13, 11)
    shape = case['body_reset'].shape
    case['state'].sleeping[:] = rng.random(shape) < .6
    case['wake'][:] = rng.random(shape) < .4
    for frame in range(5):
        case['edges'] = rng.integers(0, shape[1], case['edges'].shape)
        case['valid'] = rng.random(case['valid'].shape) < .45
        case['edges'][~case['valid']] = -999
        case['env_reset'] = rng.random(nenv) < .08
        case['body_reset'] = rng.random(shape) < .06
        case['frozen'] = rng.random(nenv) < .2
        case['frozen'][-1] = False
        case['env_reset'][-1] = frame in (1, 2)
        case['target'] = case['target']._replace(xpos=case['target'].xpos + 1)
        result = _check(case)
        case.update(state=result.state, quiet_time=result.quiet_time, body_island=result.body_island, wake=result.wake)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_only_tail_resets(dtype):
    case = _case(dtype, 129)
    case['env_reset'][-1] = True
    case['quiet_time'][0, 0] = -0.0
    case['quiet_time'][-1] = np.nan
    case['state'].qacc_warmstart[-1] = np.inf
    result = _check(case)
    assert not result.affected[:-1].any()
    assert result.affected[-1].all()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_first_active_step(dtype):
    case = _case(dtype, nbody=3, nedge=0)
    case['body_reset'][0, 0] = True
    case['target'].qvel[:] = 0
    case['target'].qvel[0, 0, 0] = 3
    reset = _check(case)
    masks = dict(active=~reset.state.sleeping, wake=np.zeros_like(reset.wake),
                 fixed=np.zeros((1, 3), bool), flags=np.zeros(1, int))
    np.testing.assert_array_equal(sleep_commit.solver_seed(reset.state, **masks), 0)
    accel = np.zeros_like(reset.state.qvel)
    accel[..., 0] = 2
    moved = sleep_commit.run(reset.state, accel, np.zeros_like(accel), np.ones((1, 3), dtype),
                             np.zeros((1, 3, 3, 3), dtype), .5, **masks)
    np.testing.assert_array_equal(moved.qvel[0, :, 0], [4, 1, 0])
    np.testing.assert_array_equal(moved.xpos[0, :, 0], [-18, 2.5, 3])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nbody', [0, 1, 6])
def test_empty_or_full_graph(dtype, nbody):
    case = _case(dtype, nbody=nbody, nedge=nbody)
    for slot in range(nbody):
        case['edges'][0, slot] = [slot, (slot + 1) % nbody]
    case['valid'][:] = True
    case['body_reset'][:, -1:] = True
    _check(case)
