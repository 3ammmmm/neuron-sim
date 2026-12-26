"""Compare batch branching with independent, row-by-row deep copies, then byte-exact on NKI and trn2 compiler simulations."""

from copy import deepcopy
from itertools import count
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.io.state.state_branch.reference import state_branch as reference
from neuron_sim.io.state.state_branch.reference import state_branch
from neuron_sim.types import make_data_class

STATE = ('qpos', 'qvel', 'act', 'time', 'qacc_warmstart')
HISTORY = ('ring', 'cursor', 'length', 'valid')
ALL = STATE + HISTORY + ('ctrl',)
Batch = make_data_class(ALL)


def _kernel_batch(nenv):
    rng = np.random.default_rng(131)
    ids = np.arange(nenv, dtype=np.int32)
    ring = rng.normal(size=(nenv, 3, 2)).astype(np.float32)[:, ::-1]
    if nenv:
        ring[0, :2] = [[-0.0, np.nan], [np.inf, -np.inf]]
    return Batch(nenv, np.float32, qpos=rng.normal(size=(nenv, 5)).astype(np.float32),
                 qvel=rng.normal(size=(nenv, 4)).astype(np.float32),
                 act=rng.normal(size=(nenv, 2)).astype(np.float32), time=ids.astype(np.float32) / 8,
                 qacc_warmstart=rng.normal(size=(nenv, 4)).astype(np.float32), ring=ring,
                 cursor=ids + 2**26, length=ids % 4, valid=ids % 2 == 0,
                 ctrl=ids.astype(np.float32)[:, None])


@pytest.fixture(params=(pytest.param('level1', marks=pytest.mark.simulator),
                        pytest.param('level2', marks=pytest.mark.compiled)))
def launch(request, tmp_path):
    if request.param == 'level1':
        return None
    from tests.support.compiled import fresh

    compiler = fresh()
    launches = count()

    def compiled(kernel, *args):
        folder = tmp_path / str(next(launches))
        folder.mkdir()
        neff, output = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert neff and Path(neff).stat().st_size > 0
        return output

    return compiled


def _kernel_check(actual, expected):
    assert (actual.nenv, actual.dtype) == (expected.nenv, expected.dtype)
    for name in ALL:
        result, want = getattr(actual, name), getattr(expected, name)
        assert (result.shape, result.dtype) == (want.shape, want.dtype), name
        assert result.tobytes() == want.tobytes(), name


@pytest.mark.simulator
@pytest.mark.parametrize('nenv,src,dst,fields,mode', [
    pytest.param(7, [6, 0, 3], [0, 3, 6], STATE, 'copy', id='cycle'),
    pytest.param(7, [2, 2, 4, 2], [4, 1, 2, 0], STATE, 'copy', id='fanout'),
    pytest.param(7, [], [], STATE, 'copy', id='empty'),
    pytest.param(7, [0, 1], [1, 0], ('time', 'qpos'), 'preserve', id='preserve'),
    pytest.param(129, [128, 0, 127], [127, 128, 0], STATE, 'copy', id='cross_batch'),
    pytest.param(1, [0], [0], STATE, 'copy', id='self'),
    pytest.param(7, [1, 0], [0, 1], (), 'copy', id='history_only'),
    pytest.param(7, [6, 1], [1, 0], (), 'preserve', id='no_regular_fields'),
    pytest.param(129, np.roll(np.arange(129), 1), np.arange(129), STATE, 'copy', id='full_rotation'),
])
def test_branch(launch, nenv, src, dst, fields, mode):
    from neuron_sim.io.state.state_branch import kernel as state_branch

    data = _kernel_batch(nenv)
    if not fields and mode == 'preserve':
        data = data.replace(ring=np.broadcast_to(data.ring[:1], data.ring.shape))
    before = deepcopy(data)
    options = dict(history_fields=HISTORY, history=mode)
    expected = reference(before, src, dst, fields, **options)
    result = state_branch.state_branch(data, src, dst, fields, launch=launch, **options)
    _kernel_check(result, expected)
    for name in ALL:
        values = getattr(result, name)
        if name in fields + HISTORY:
            assert values.flags.writeable and not np.shares_memory(values, getattr(data, name))
        else:
            assert values is getattr(data, name)
    result.ring[0] = 42
    _kernel_check(data, before)


@pytest.mark.simulator
def test_consecutive_swaps(launch):
    from neuron_sim.io.state.state_branch import kernel as state_branch

    data = _kernel_batch(129)
    expected = deepcopy(data)
    for src, dst in [([127, 128], [128, 127]), ([128, 0], [0, 128])]:
        previous = data
        data = state_branch.state_branch(data, src, dst, STATE, history_fields=HISTORY, launch=launch)
        _kernel_check(previous, expected)
        expected = reference(expected, src, dst, STATE, history_fields=HISTORY)
        _kernel_check(data, expected)
    assert data.time[0] == 127 / 8


@pytest.mark.simulator
def test_level1_empty_layout():
    from neuron_sim.io.state.state_branch import kernel as state_branch

    for nenv in (0, 7):
        data = _kernel_batch(nenv).replace(act=np.empty((nenv, 0), np.float32))
        for names in ((), ('act',), STATE):
            result = state_branch.state_branch(data, [], [], names)
            _kernel_check(result, data)


@pytest.mark.simulator
@pytest.mark.parametrize('src,dst,fields,error', [
    ([0, 1], [2, 2], STATE, ValueError), ([0], [], STATE, ValueError), ([True], [0], STATE, ValueError),
    ([7], [0], STATE, IndexError), ([0], [-1], STATE, IndexError), ([0], [1], ('ring',), ValueError),
    ([0], [1], ('unknown',), ValueError),
])
def test_level1_invalid_request(src, dst, fields, error):
    from neuron_sim.io.state.state_branch import kernel as state_branch

    data = _kernel_batch(7)
    before = deepcopy(data)
    with pytest.raises(error):
        state_branch.state_branch(data, src, dst, fields, history_fields=HISTORY)
    _kernel_check(data, before)


def _reference_batch(nenv=7, dtype=np.float32):
    rng = np.random.default_rng(31)
    ids = np.arange(nenv, dtype=np.int32)
    return Batch(
        nenv, dtype,
        qpos=rng.normal(size=(nenv, 5)).astype(dtype),
        qvel=rng.normal(size=(nenv, 4)).astype(dtype),
        act=rng.normal(size=(nenv, 2)).astype(dtype),
        time=ids.astype(dtype) / 8,
        qacc_warmstart=rng.normal(size=(nenv, 4)).astype(dtype),
        ring=rng.normal(size=(nenv, 3, 2)).astype(dtype),
        cursor=ids % 3, length=ids % 4, valid=ids % 2 == 0,
        ctrl=rng.normal(size=(nenv, 1)).astype(dtype),
    )


def _reference(before, src, dst, names):
    after = deepcopy(before)
    for source, target in zip(src, dst, strict=True):
        for name in names:
            getattr(after, name)[target] = deepcopy(getattr(before, name)[source])
    return after


def _reference_check(actual, expected):
    assert (actual.nenv, actual.dtype) == (expected.nenv, expected.dtype)
    for name in ALL:
        values = getattr(actual, name)
        reference = getattr(expected, name)
        assert values.shape == reference.shape and values.dtype == reference.dtype, name
        assert values.tobytes() == reference.tobytes(), name


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nenv,src,dst", [
    pytest.param(7, [1, 5], [5, 1], id="swap"),
    pytest.param(7, [6, 0, 3], [0, 3, 6], id="cycle"),
    pytest.param(7, [2, 2, 4, 2], [4, 1, 2, 0], id="fanout"),
    pytest.param(129, [128, 0, 127, 128], [0, 127, 128, 64], id="cross_batch"),
    pytest.param(1, [0], [0], id="self"),
    pytest.param(0, [], [], id="empty"),
])
def test_snapshot(dtype, nenv, src, dst):
    data = _reference_batch(nenv, dtype)
    before = deepcopy(data)
    result = state_branch(data, src, dst, STATE, history_fields=HISTORY)
    _reference_check(result, _reference(before, src, dst, STATE + HISTORY))
    _reference_check(data, before)


def test_consecutive_branches_and_independent_edits():
    data = _reference_batch(129)
    expected = deepcopy(data)
    for mode, src, dst in [
        ("copy", [128, 128], [1, 2]),
        ("preserve", [1, 2, 3], [3, 1, 2]),
        ("copy", [3, 1], [128, 3]),
    ]:
        previous = data
        fields = ("qpos", "time")
        data = state_branch(previous, src, dst, fields, history_fields=HISTORY, history=mode)
        _reference_check(previous, expected)
        expected = _reference(expected, src, dst, fields + (HISTORY if mode == "copy" else ()))
        _reference_check(data, expected)
        for name in fields + HISTORY:
            assert not np.shares_memory(getattr(previous, name), getattr(data, name))
        data.ring[dst[0], 0] += 10
        data.qpos[dst[0]] *= -1
        expected.ring[dst[0], 0] += 10
        expected.qpos[dst[0]] *= -1
        _reference_check(data, expected)


def test_readonly_broadcast_materialized_only_when_named():
    data = _reference_batch()
    data = data.replace(ring=np.broadcast_to(data.ring[:1], data.ring.shape),
                        ctrl=np.broadcast_to(data.ctrl[:1], data.ctrl.shape), act=data.act[:, :0])
    before = deepcopy(data)
    result = state_branch(data, [0, 0], [2, 3], STATE, history_fields=HISTORY)
    expected = _reference(before, [0, 0], [2, 3], STATE + HISTORY)
    assert result.ctrl is data.ctrl and not data.ctrl.flags.writeable
    assert not data.ring.flags.writeable
    result.ring[2] = 42
    expected.ring[2] = 42
    _reference_check(result, expected)
    _reference_check(data, before)


def test_history_only_with_strided_input_and_bit_patterns():
    data = _reference_batch()
    data = data.replace(ring=data.ring[:, ::-1])
    data.ring[0, 0] = [-0.0, np.nan]
    data.ring[1, 1] = [np.inf, -np.inf]
    result = state_branch(data, np.array([0, 1], np.uint64), [1, 0], (), history_fields=HISTORY)
    _reference_check(result, _reference(data, [0, 1], [1, 0], HISTORY))


@pytest.mark.parametrize("src,dst,error", [
    ([0, 1], [2, 2], ValueError),
    ([0, 1], [2], ValueError),
    ([0, -1], [2, 3], IndexError),
    ([0, 7], [2, 3], IndexError),
    ([0, 1], [2, -1], IndexError),
    ([0, 1], [2, 7], IndexError),
    ([0], np.array([2**64 - 1], np.uint64), IndexError),
    ([0, True], [2, 3], ValueError),
    ([0], [1.0], ValueError),
    ([[0]], [1], ValueError),
])
def test_invalid_mapping_is_atomic(src, dst, error):
    data = _reference_batch()
    before = deepcopy(data)
    with pytest.raises(error):
        state_branch(data, src, dst, STATE, history_fields=HISTORY)
    _reference_check(data, before)


@pytest.mark.parametrize("options", [
    {"fields": ("qpos", "missing")},
    {"fields": ("qpos", "nenv")},
    {"fields": ("time", "time")},
    {"fields": STATE, "history_fields": ("act",)},
    {"fields": STATE, "history_fields": ("bad",), "history": "preserve"},
    {"fields": STATE, "history": "reset"},
])
def test_invalid_selection_is_atomic(options):
    data = _reference_batch()
    before = deepcopy(data)
    with pytest.raises(ValueError):
        state_branch(data, [0], [1], **options)
    _reference_check(data, before)
