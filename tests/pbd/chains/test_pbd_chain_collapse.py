"""Independent particle ledgers and serial XPBD checks for open chains, then the same chain frames run through
NKI and trn2 compiler-side simulation.
"""

import math
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.pbd.chains.pbd_chain_collapse.reference import ChainState, pbd_chain_collapse
from neuron_sim.pbd.chains.pbd_chain_collapse.reference import pbd_chain_collapse as reference


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def chain(dtype, count=1, bent=False):
    def batch(values):
        return np.tile(np.array(values, dtype), (count, 1))

    ids = np.tile([71, 9, 56, 2, 87, 14, 30], (count, 1))
    position = np.zeros((count, 7, 3), dtype)
    position[..., 0] = np.arange(7) / 4
    if bent:
        position[..., 1] = [0, .25, .25, 0, -.25, -.25, 0]
        position[..., 2] = [0, 0, .125, .25, .125, 0, 0]
    velocity = np.arange(21, dtype=dtype).reshape(1, 7, 3) / 64 - .125
    velocity = np.tile(velocity, (count, 1, 1))
    return ChainState(ids, position, velocity, batch([2, 3, 1, 4, 2, 1, 3]),
                      batch([2, 3, 4, 5, 3, 2, 0]) / 16, batch([1, 2, 0, 1, 3, 4, 0]) / 32,
                      batch([1, -2, 3, -4, 5, -6, 0]) / 128)


def check(actual, expected, dtype):
    assert actual.dtype == dtype
    expected = np.asarray(expected, np.float64)
    assert actual.shape == expected.shape
    ratio = abs(actual.astype(np.float64) - expected) / (16 * np.finfo(dtype).eps * (abs(expected) + 1))
    assert ratio.max(initial=0) <= 1


def replay(state, acceleration, result, row, removed, rounds):
    ids, position, velocity, mass, rest, softness, history = [array[row] for array in state]
    dtype = mass.dtype
    live = list(np.flatnonzero(ids >= 0))
    kept = [slot for slot in live if slot not in removed]
    links = list(zip(kept[:-1], kept[1:], strict=True))
    size = len(ids)
    successor = np.full(size, -1)
    lengths, compliance, initial, ledger = np.zeros((4, size))
    momentum = np.zeros((size, 3))
    for slot in live:
        if not mass[slot]:
            continue
        targets = [slot]
        if slot in removed:
            targets = [max(node for node in kept if node < slot), min(node for node in kept if node > slot)]
            targets = [node for node in targets if mass[node]]
        for target in targets:
            portion = float(mass[slot]) / len(targets)
            ledger[target] += portion
            momentum[target] += portion * velocity[slot].astype(float)
    for start, end in links:
        successor[start] = end
        series = [slot for slot in live if start <= slot < end]
        lengths[start] = math.fsum(rest[series])
        compliance[start] = math.fsum(softness[series])
        if len(series) == 1 and (ledger[start] or ledger[end]):
            initial[start] = history[start]

    dt = .5
    transferred = np.zeros_like(momentum)
    predicted = np.zeros_like(momentum)
    weights = np.zeros(size)
    for node in kept:
        predicted[node] = position[node]
        if ledger[node]:
            weights[node] = 1 / ledger[node]
            transferred[node] = momentum[node] / ledger[node]
            predicted[node] += dt * (transferred[node] + dt * acceleration[row, node].astype(float))
    projected = predicted.copy()
    final = initial.copy()
    for _ in range(rounds):
        for start, end in links:
            distance = math.dist(projected[start], projected[end])
            total = weights[start] + weights[end]
            if not distance or not total:
                continue
            alpha = compliance[start] / dt**2
            step = (lengths[start] - distance - alpha * final[start]) / (total + alpha)
            final[start] += step
            for axis in range(3):
                offset = (projected[start, axis] - projected[end, axis]) * step / distance
                projected[start, axis] += weights[start] * offset
                projected[end, axis] -= weights[end] * offset
    recovered = np.zeros_like(momentum)
    mobile = ledger > 0
    recovered[mobile] = (projected[mobile] - position[mobile]) / dt
    output = result.state
    assert_array_equal(output.node_id[row], np.where(np.isin(np.arange(size), kept), ids, -1))
    assert_array_equal(result.successor[row], successor)
    assert_array_equal(result.initial_multiplier[row], initial)
    assert_array_equal(output.mass[row], ledger)
    assert_array_equal(output.rest_length[row], lengths)
    assert_array_equal(output.compliance[row], compliance)
    for actual, ref in ((result.transferred_velocity, transferred), (result.predicted_position, predicted),
                              (output.position, projected), (output.velocity, recovered), (output.multiplier, final)):
        check(actual[row], ref, dtype)
        inactive = successor < 0 if ref is final else ~mobile
        assert_array_equal(actual[row, inactive], ref[inactive])
    check(output.mass[row, :, None] * result.transferred_velocity[row], momentum, dtype)


@pytest.mark.parametrize(('requests', 'accepted', 'removed'), [
    ([9, 56, 2], [True, False, True], {1, 3}),
    ([56, 9, 2], [True, False, False], {2}),
    ([71, 30, 99, -1, 14, 14], [False] * 4 + [True, False], {5}),
    ([], [], set()),
])
@pytest.mark.parametrize('bent', [False, True])
def test_request_order(dtype, bent, requests, accepted, removed):
    state = chain(dtype, bent=bent)
    if not bent:
        state.velocity[..., 1:] = 0
    acceleration = np.zeros_like(state.position)
    result = pbd_chain_collapse(.5, state, acceleration, np.array([requests], int), 3)
    assert_array_equal(result.accepted, [accepted])
    replay(state, acceleration, result, 0, removed, 3)


def test_shared_receiver(dtype):
    state = chain(dtype, bent=True)
    result = pbd_chain_collapse(.5, state, np.zeros_like(state.position), np.array([[9, 2, 14]]), 0)
    assert_array_equal(result.state.mass, [[3.5, 0, 4.5, 0, 4.5, 0, 3.5]])
    assert_array_equal(result.successor, [[2, -1, 4, -1, 6, -1, -1]])
    assert_array_equal(result.state.rest_length * 16, [[5, 0, 9, 0, 5, 0, 0]])
    assert_array_equal(result.state.compliance * 32, [[3, 0, 1, 0, 7, 0, 0]])
    assert_array_equal(result.initial_multiplier, 0)
    assert_array_equal(result.state.multiplier, 0)
    replay(state, np.zeros_like(state.position), result, 0, {1, 3, 5}, 0)


@pytest.mark.parametrize('rounds', [0, 1, 4])
def test_mixed_batch(dtype, rounds):
    state = chain(dtype, 129, True)
    rng = np.random.default_rng(77)
    state.position[:] += rng.uniform(-.03, .03, state.position.shape).astype(dtype)
    acceleration = rng.uniform(-.2, .2, state.position.shape).astype(dtype)
    state.mass[1::5, 0] = 0
    state.mass[2::5, [0, 2]] = 0
    state.mass[3::5, [1, 2]] = 0
    state.mass[4::5, 6] = 0
    state.node_id[:] += 100 * np.arange(129)[:, None]
    requests = np.tile([9, 56, 14], (129, 1)) + 100 * np.arange(129)[:, None]
    requests[::5] = -1
    snapshot = ChainState(*(array.copy() for array in state))
    result = pbd_chain_collapse(.5, state, acceleration, requests, rounds)
    for actual, original in zip(state, snapshot, strict=True):
        assert_array_equal(actual, original)
    for row in range(129):
        removed = [set(), {1, 5}, {5}, {5}, {1, 5}][row % 5]
        assert_array_equal(result.accepted[row], [1 in removed, False, 5 in removed])
        replay(snapshot, acceleration, result, row, removed, rounds)


def test_consecutive_collapse(dtype):
    state = chain(dtype, bent=True)
    acceleration = np.full_like(state.position, .125)
    for request, removed in [([9, 2], {1, 3}), ([9, 56], {2}), ([87, 14], {4}), ([14], {5}), ([71], set())]:
        holes = state.node_id < 0
        for array in (*state[1:], acceleration):
            array[holes] = np.nan
        result = pbd_chain_collapse(.5, state, acceleration, np.array([request]), 2)
        replay(state, acceleration, result, 0, removed, 2)
        state = result.state
    assert_array_equal(state.rest_length * 16, [[19, 0, 0, 0, 0, 0, 0]])
    assert_array_equal(state.compliance * 32, [[11, 0, 0, 0, 0, 0, 0]])


@pytest.mark.parametrize('count', [0, 1, 2, 7])
def test_coincident_and_padding(dtype, count):
    state = chain(dtype)
    state.node_id[:, count:] = -1
    state.velocity.fill(0)
    state.position.fill(0)
    acceleration = np.zeros_like(state.position)
    result = pbd_chain_collapse(.5, state, acceleration, np.array([[9]]), 3)
    replay(state, acceleration, result, 0, {1} if count == 7 else set(), 3)
    assert_array_equal(result.state.velocity, 0)
    assert_array_equal(result.state.multiplier, result.initial_multiplier)


def test_invalid_binding(dtype):
    state = chain(dtype)
    state.node_id[0, 3] = 9
    with pytest.raises(ValueError, match='duplicate'):
        pbd_chain_collapse(.5, state, state.velocity, np.array([[9]]), 1)
    state.node_id[0, 3] = 2
    state.rest_length[0, 1] = -1
    with pytest.raises(ValueError, match='nonnegative'):
        pbd_chain_collapse(.5, state, state.velocity, np.array([[9]]), 1)


def _compare(actual, expected):
    from neuron_sim.pbd.chains.pbd_chain_collapse import kernel as collapse
    peak = 0.
    np.testing.assert_array_equal(actual.successor, expected.successor, err_msg='successor')
    fixed = expected.state.mass == 0
    for name, value, target in zip(collapse.BINDING.writes, (*actual.state, *actual[1:]),
                                   (*expected.state, *expected[1:]), strict=True):
        assert value.shape == target.shape
        if target.dtype.kind != 'f':
            np.testing.assert_array_equal(value, target, err_msg=name)
            continue
        assert value.dtype == target.dtype == np.float32
        assert np.isfinite(value).all()
        if value.ndim == 3:
            np.testing.assert_array_equal(value[fixed].view(np.uint32), target[fixed].view(np.uint32), err_msg=name)
        if name in ('new_mass', 'new_rest_length', 'new_compliance', 'initial_multiplier'):
            np.testing.assert_array_equal(value, target, err_msg=name)
        target64 = target.astype(np.float64)
        ratio = abs(value - target64) / (16 * np.finfo(np.float32).eps * (abs(target64) + 1))
        assert ratio.max(initial=0.) <= 1., (name, ratio.max())
        peak = max(peak, ratio.max(initial=0.))


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path, monkeypatch):
    from neuron_sim.pbd.chains.pbd_chain_collapse import kernel as collapse
    if request.param == 'trn2':
        from tests.support.compiled import compile_trn2

    kernels = {}

    def execute(state, requests, rounds=2, acceleration=None, dt=.5):
        if acceleration is None:
            acceleration = np.full_like(state.position, .0625)
        args = dt, state, acceleration, np.asarray(requests, np.int32), rounds
        expected = reference(*args)
        model, data = collapse.prepare(*args)
        if model not in kernels:
            kernels[model] = collapse.build(model)
        kernel = kernels[model]
        assert kernel.sbuf_peak <= 212984
        batches = []
        for inputs in kernel.batches(data):
            if request.param == 'nki':
                outputs = kernel.simulate_batch(*inputs)
            else:
                folder = tmp_path / str(len(list(tmp_path.iterdir())))
                folder.mkdir()
                neff, outputs = compile_trn2(kernel.function, *inputs, artifacts_dir=str(folder),
                                             simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
                counts = Counter()
                for line in (folder / 'sg00/instruction_stats.txt').read_text().splitlines():
                    cells = line.split('│')
                    if len(cells) > 2 and cells[2].strip().isdigit():
                        counts[cells[1].strip()] += int(cells[2])
            assert len(outputs) == 12
            assert np.isin(outputs[7], [0, 1]).all()
            batches.append(outputs)
        actual = collapse.unpack(model, data.nenv, batches)
        _compare(actual, expected)
        return actual

    return execute


def test_request_order_same_build(run):
    state = chain(np.float32, bent=True)
    first = run(state, [[9, 56, 9, 71, -1]])
    second = run(state, [[56, 9, 56, 30, 999]])
    np.testing.assert_array_equal(first.accepted, [[True, False, False, False, False]])
    assert first.successor[0, 0] == 2 and second.successor[0, 0] == 1


def test_anchors(run):
    state = chain(np.float32, 7, True)
    state.mass[0, 0] = 0
    state.mass[1, 2] = 0
    state.mass[2, [0, 2]] = 0
    state.mass[3, 1] = 0
    state.mass[4, :2] = 0
    state.mass[5] = 0
    result = run(state, [[9]] * 7)
    np.testing.assert_array_equal(result.accepted[:, 0], [1, 1, 0, 0, 0, 0, 1])
    np.testing.assert_array_equal(result.initial_multiplier[5], 0)


def test_shared_receiver_zero_rounds(run):
    result = run(chain(np.float32), [[9, 2, 14]], 0, dt=.3)
    np.testing.assert_array_equal(result.state.mass, [[3.5, 0, 4.5, 0, 4.5, 0, 3.5]])
    np.testing.assert_array_equal(result.state.position, result.predicted_position)


def test_holes_and_coincidence(run):
    state = chain(np.float32, 5)
    state.node_id[0] = -1
    state.node_id[1, 1:] = -1
    state.node_id[2, [0, 2, 3, 6]] = -1
    state.node_id[3, [2, 3]] = -1
    state.position[4] = 0
    state.velocity[4] = 0
    acceleration = np.zeros_like(state.velocity)
    for field in (*state[1:], acceleration):
        field[state.node_id == -1] = np.nan
    result = run(state, [[87, 9]] * 5, acceleration=acceleration)
    np.testing.assert_array_equal(result.state.multiplier[4], result.initial_multiplier[4])


def test_multi_frame_and_reuse(run):
    state = chain(np.float32, bent=True)
    first = run(state, [[9, 2]], 1)
    second = run(first.state, [[9, 56]], 1)
    assert second.successor[0, 0] == 4
    reused = second.state
    for array, original in zip(reused, state, strict=True):
        array[:, 2] = original[:, 2]
    reused.node_id[:, 2] = 811
    reused.multiplier[:, [0, 2]] = 0
    third = run(reused, [[56, 811]], 1)
    np.testing.assert_array_equal(third.accepted, [[False, True]])


def test_mixed_tail(run):
    rng = np.random.default_rng(177)
    state = chain(np.float32, 129, True)
    state.position[:] += rng.uniform(-.04, .04, state.position.shape).astype(np.float32)
    state.mass[::4, 0] = 0
    state.mass[1::4, [2, 4]] = 0
    state.node_id[2::4, 2] = -1
    state.node_id[:] += np.where(state.node_id >= 0, 100 * np.arange(129)[:, None], 0)
    requests = np.array([9, 56, 2, 14]) + 100 * np.arange(129)[:, None]
    requests[::3] = requests[::3, ::-1]
    acceleration = rng.uniform(-.2, .2, state.position.shape).astype(np.float32)
    run(state, requests, 3, acceleration)


def test_full_width_ids(run):
    state = chain(np.float32)
    state.node_id[0, :4] = [2147483647, 2147483646, 2147483645, 65534]
    result = run(state, [[-2, 2147483645, 2147483646, 65534]], 1)
    np.testing.assert_array_equal(result.accepted, [[False, True, False, False]])


def test_no_requests(run):
    state = chain(np.float32, 3, True)
    state.node_id[1, 1:5] = -1
    run(state, np.empty((3, 0), np.int32), 1)


@pytest.mark.parametrize('nodes', [0, 5])
def test_short_chain(run, nodes):
    state = chain(np.float32, 3, True)
    state = state._make(array[:, :nodes] for array in state)
    run(state, [[9, 2], [56, 9], [-1, 87]], 1)


@pytest.mark.simulator
def test_wrong_connection_detected(run, monkeypatch):
    from neuron_sim.pbd.chains.pbd_chain_collapse import kernel as collapse
    neighbor = collapse._neighbor

    def miswire(cx, live, values, right, default=0.):
        return neighbor(cx, live, values, False if default == -1. else right, default)

    monkeypatch.setattr(collapse, '_neighbor', miswire)
    with pytest.raises(AssertionError, match='successor'):
        run(chain(np.float32), [[9, 2]], 0)
