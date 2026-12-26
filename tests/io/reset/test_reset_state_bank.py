"""Check weighted reset against a scalar scan and complete per-row records.

Conditional draws and bit-exact restoration from one complete record.
"""

from functools import cache
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.io.randomization.env_random_stream.reference import env_random_stream
from neuron_sim.io.reset.reset_state_bank.reference import reset_from_bank
from neuron_sim.io.reset.reset_state_bank.reference import reset_state_bank
from neuron_sim.io.reset.reset_state_bank.reference import reset_state_bank as reference
from tests.support import compiled

STATE = ("qpos", "qvel", "act")
HISTORY = ("ring", "cursor", "length", "episode_reward", "episode_length")
FIELDS = ("qpos", "qvel", "act", "valid")
BANK = tuple("bank_" + name for name in FIELDS) + ("record_ids", "weights", "bank_tags", "available")
IDS = (90, 20, 10, 40, 30, 60, 2**62 + 0x123456789ABC)
TAG = 2**54 + 3
CASES = [(1, 'single'), (7, 'boundary'), (129, 'random'), (129, 'partial'), (129, 'remap'),
         (7, 'zero'), (7, 'disabled'), (7, 'mismatch'), (7, 'empty'), (7, 'ignored'),
         (7, 'rounding'), (129, 'no_act'), (7, 'permuted'), (7, 'filtered'),
         (129, 'boundary'), (129, 'empty'), (129, 'rounding'), (129, 'permuted'), (7, 'remap'), (1, 'disabled')]


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_batch(dtype, nenv=7, width=6, nact=2):
    rng = np.random.default_rng(42)
    batch = dict(
        ring=rng.uniform(1, 2, (nenv, 4, 3)).astype(dtype),
        cursor=rng.integers(1, 4, nenv, dtype=np.int32),
        length=rng.integers(1, 5, nenv),
        episode_reward=rng.uniform(-8, -1, nenv).astype(dtype),
        episode_length=rng.integers(1, 100, nenv),
        candidates=rng.integers(0, 5, (nenv, width)),
        weights=rng.integers(0, 8, (nenv, width)).astype(dtype),
        unit=rng.random(nenv, dtype=dtype),
    )
    for offset, (name, count) in enumerate(zip(STATE, (7, 6, nact), strict=True), 1):
        batch[name] = rng.uniform(-2, -1, (nenv, count)).astype(dtype)
        batch["bank_" + name] = np.arange(5 * count, dtype=dtype).reshape(5, count) + offset * 100
    return batch


def _scan(weights, sample):
    target = float(sample) * sum(map(float, weights))
    prefix = 0.0
    last = -1
    for index, weight in enumerate(weights):
        if weight > 0:
            last = index
            prefix += float(weight)
            if prefix > target:
                break
    return last


def _reference_check(batch, env_ids=None):
    before = {name: value.copy() for name, value in batch.items()}
    nenv = len(batch["unit"])
    requested = range(nenv) if env_ids is None else set(env_ids)
    expected = {name: before[name].copy() for name in STATE + HISTORY}
    slot = np.full(nenv, -1, dtype=np.intp)
    source = slot.copy()
    for row in requested:
        slot[row] = _scan(before["weights"][row], before["unit"][row])
        if slot[row] == -1:
            continue
        source[row] = before["candidates"][row, slot[row]]
        for name in STATE:
            expected[name][row] = before["bank_" + name][source[row]]
        for name in HISTORY:
            expected[name][row] = 0
    expected.update(source=source, slot=slot, committed=source >= 0)
    result = reset_from_bank(**batch, env_ids=env_ids)
    for name, value in expected.items():
        actual = getattr(result, name)
        assert_array_equal(actual, value, strict=True, err_msg=name)
        assert actual.tobytes() == value.tobytes(), name
        if name in batch:
            assert not np.shares_memory(actual, batch[name])
    for name, value in before.items():
        assert batch[name].tobytes() == value.tobytes(), name
    return result


@pytest.mark.parametrize("nenv,width,nact", [(1, 1, 2), (7, 8, 0), (129, 13, 3)])
def test_scalar_scan(dtype, nenv, width, nact):
    batch = _reference_batch(dtype, nenv, width, nact)
    batch["weights"][-1, -1] = 1
    batch["unit"][-1] = 1
    _reference_check(batch)
    _reference_check(batch, list(reversed(range(0, nenv, 2))) + [0])


def test_boundaries_and_whole_records(dtype):
    batch = _reference_batch(dtype)
    batch["candidates"][:] = [-1, 4, 0, 2, 4, -1]
    batch["weights"][:] = [0, 1, 0, 2, 1, 0]
    batch["unit"][:] = [0, np.nextafter(dtype(.25), dtype(0)), .25, .5,
                        np.nextafter(dtype(.75), dtype(0)), .75, 1]
    result = _reference_check(batch)
    assert_array_equal(result.slot, [1, 1, 3, 3, 3, 4, 4])
    assert_array_equal(result.source, [4, 4, 2, 2, 2, 4, 4])


def test_input_precision_at_boundary(dtype):
    batch = _reference_batch(dtype, 1, 2)
    batch["candidates"][0] = [3, 1]
    batch["weights"][0] = [1, 1 - 2**-24]
    batch["unit"][0] = .5
    result = reset_from_bank(**batch)
    assert result.source[0] == (1 if dtype == np.float32 else 3)


def test_weight_sum_overflow(dtype):
    batch = _reference_batch(dtype, 1, 2)
    batch["weights"].fill(np.finfo(dtype).max)
    with pytest.raises(ValueError, match="overflow"):
        reset_from_bank(**batch)


def test_consecutive_partial_resets(dtype):
    batch = _reference_batch(dtype, 129)
    batch["weights"][:] = 1
    batch["candidates"][:, [0, -1]] = [3, 1]
    batch["weights"][7] = 0
    batch["candidates"][7] = -1
    for rows, sample in [([128, 7, 0, 128], 0), ([64, 128, 7], 1), ([], .5), ([0, 64], .3)]:
        batch["unit"].fill(sample)
        result = _reference_check(batch, rows)
        for name in STATE + HISTORY:
            batch[name] = getattr(result, name)
        for name in HISTORY:
            batch[name][128] = 2


@pytest.mark.parametrize("width,size", [(0, 5), (0, 0), (4, 0), (4, 5)])
def test_no_mass(dtype, width, size):
    batch = _reference_batch(dtype, width=width)
    for name in STATE:
        batch["bank_" + name] = batch["bank_" + name][:size]
    if not size:
        batch["candidates"].fill(-1)
    batch["weights"].fill(0)
    assert not _reference_check(batch).committed.any()


def test_unrequested_rows_are_inert(dtype):
    batch = _reference_batch(dtype)
    batch["candidates"][1:] = 99
    batch["weights"][1:] = np.inf
    batch["unit"][1:] = np.nan
    batch["qpos"][1:] = -0.0
    _reference_check(batch, [0])
    _reference_check(batch, [])


@pytest.mark.parametrize("field,value,error", [
    ("unit", -0.01, ValueError), ("unit", 1.01, ValueError), ("unit", np.nan, ValueError),
    ("weights", -1, ValueError), ("weights", np.nan, ValueError), ("weights", np.inf, ValueError),
    ("candidates", -1, ValueError), ("candidates", -2, IndexError), ("candidates", 5, IndexError),
    ("cursor", 4, ValueError), ("length", 5, ValueError), ("episode_length", -1, ValueError),
])
def test_invalid_selected_row(dtype, field, value, error):
    batch = _reference_batch(dtype)
    batch["weights"][-1] = 1
    batch[field][-1] = value
    before = {name: array.copy() for name, array in batch.items()}
    with pytest.raises(error):
        reset_from_bank(**batch, env_ids=[0, 6])
    for name, array in batch.items():
        assert_array_equal(array, before[name])


@pytest.mark.parametrize("ids,error", [([-1], IndexError), ([7], IndexError), ([1.5], TypeError), ([[0]], TypeError)])
def test_bad_env_ids(dtype, ids, error):
    with pytest.raises(error):
        reset_from_bank(**_reference_batch(dtype), env_ids=ids)


@pytest.mark.parametrize("field", ["bank_qvel", "bank_act", "unit", "weights", "ring", "episode_reward"])
def test_bad_layout(dtype, field):
    batch = _reference_batch(dtype)
    batch[field] = batch[field][:-1]
    with pytest.raises(ValueError):
        reset_from_bank(**batch)


def test_mixed_precision(dtype):
    batch = _reference_batch(dtype)
    batch["bank_qpos"] = batch["bank_qpos"].astype(np.float32 if dtype == np.float64 else np.float64)
    with pytest.raises(ValueError):
        reset_from_bank(**batch)


def _reference_conditional_batch(dtype, count=7, nact=2):
    rows = np.arange(count)
    _, samples, _ = env_random_stream(73, rows + 100, rows % 5, 3, rows * 2, dtype=dtype)
    batch = dict(
        record_ids=np.array([90, 20, 10, 40, 30, 60, 2**48 + 5]),
        weights=np.array([3, 100, 1, 0, 200, 4, 0], dtype=dtype),
        bank_tags=np.array([1, 2, 1, 1, 1, 2, 3]),
        env_tags=rows % 4 + 1,
        available=np.array([True, True, True, True, False, True, True]),
        valid=np.full((count, 3), True),
        bank_valid=(np.arange(7)[:, None] & (1 << np.arange(3))) != 0,
        unit=samples[:, 0],
    )
    rng = np.random.default_rng(435)
    for name, width in zip(FIELDS[:3], (7, 6, nact), strict=True):
        batch[name] = rng.uniform(-2, -1, (count, width)).astype(dtype)
        batch["bank_" + name] = rng.uniform(1, 2, (7, width)).astype(dtype)
    return batch


def _reference_conditional_check(batch, env_ids=None):
    before = {key: value.copy() for key, value in batch.items()}
    count = len(batch["unit"])
    expected = {name: batch[name].copy() for name in FIELDS}
    source = np.full(count, -1, dtype=np.intp)
    identity = np.full(count, -1, dtype=np.int64)
    for row in range(count) if env_ids is None else set(env_ids):
        intervals = []
        total = 0.0
        for index in sorted(range(len(batch["weights"])), key=batch["record_ids"].__getitem__):
            if batch["bank_tags"][index] != batch["env_tags"][row] or not batch["available"][index]:
                continue
            weight = float(batch["weights"][index])
            if weight > 0:
                total += weight
                intervals.append((total, index))
        if not intervals:
            continue
        target = float(batch["unit"][row]) * total
        chosen = next((index for upper, index in intervals if target < upper), intervals[-1][1])
        source[row] = chosen
        identity[row] = batch["record_ids"][chosen]
        for name in FIELDS:
            expected[name][row] = batch["bank_" + name][chosen]
    expected.update(source=source, record_id=identity, committed=source >= 0)
    result = reset_state_bank(**batch, env_ids=env_ids)
    for name, value in expected.items():
        actual = getattr(result, name)
        assert_array_equal(actual, value, strict=True, err_msg=name)
        assert actual.tobytes() == value.tobytes(), name
        assert not any(np.shares_memory(actual, original) for original in batch.values())
    for name, original in before.items():
        assert batch[name].tobytes() == original.tobytes(), name
    return result


@pytest.mark.parametrize("count,nact", [(1, 3), (7, 0), (129, 4)])
@pytest.mark.parametrize("request_kind", ["all", "partial", "empty"])
def test_stream_scalar_reference(dtype, count, nact, request_kind):
    batch = _reference_conditional_batch(dtype, count, nact)
    batch["weights"][-1] = 2
    ids = None
    if request_kind == "partial":
        ids = list(range(count - 1, -1, -3)) + [0, count - 1, 0]
    elif request_kind == "empty":
        ids = []
    _reference_conditional_check(batch, ids)


def test_conditional_boundaries_and_complete_records(dtype):
    batch = _reference_conditional_batch(dtype)
    batch["env_tags"][:] = 1
    batch["unit"][:] = [0, .125, np.nextafter(dtype(.25), dtype(0)), .25, .5, .875, 1]
    result = _reference_conditional_check(batch)
    assert_array_equal(result.record_id, [10, 10, 10, 90, 90, 90, 90])
    assert_array_equal(result.source, [2, 2, 2, 0, 0, 0, 0])


def test_prefix_rounding_and_last_positive(dtype):
    batch = _reference_conditional_batch(dtype, 2)
    batch["env_tags"][:] = 1
    batch["weights"][:] = [1, 0, 2**24, 1, 0, 0, 0]
    batch["unit"][:] = [1 - 2**-24, 1]
    result = reset_state_bank(**batch)
    assert_array_equal(result.record_id, [10 if dtype == np.float32 else 40, 90])


def test_conditional_overflow(dtype):
    batch = _reference_conditional_batch(dtype)
    batch["weights"][[0, 2]] = np.finfo(dtype).max
    with pytest.raises(ValueError, match="overflow"):
        reset_state_bank(**batch)


def test_stable_under_bank_permutation(dtype):
    batch = _reference_conditional_batch(dtype, 129)
    batch["weights"][:] = [1, 2, 3, 4, 5, 6, 7]
    original = _reference_conditional_check(batch)
    permutation = np.array([6, 4, 1, 3, 5, 0, 2])
    for name in BANK:
        batch[name] = batch[name][permutation]
    reordered = _reference_conditional_check(batch)
    for name in (*FIELDS, "committed", "record_id"):
        assert_array_equal(getattr(reordered, name), getattr(original, name))


@pytest.mark.parametrize("mode", ["empty", "zero", "disabled", "mismatch", "unrequested"])
def test_preserve_original(dtype, mode):
    batch = _reference_conditional_batch(dtype)
    batch["qpos"][:, :3] = [-0.0, np.nan, np.inf]
    ids = None
    if mode == "empty":
        for name in BANK:
            batch[name] = batch[name][:0]
    elif mode == "zero":
        batch["weights"][:] = 0
    elif mode == "disabled":
        batch["available"][:] = False
    elif mode == "mismatch":
        batch["env_tags"][:] = 9
    else:
        batch["unit"][:] = np.nan
        ids = []
    assert not _reference_conditional_check(batch, ids).committed.any()


def test_filter_before_sum_and_ignore_frozen_samples(dtype):
    batch = _reference_conditional_batch(dtype)
    batch["weights"][[1, 4, 5]] = np.finfo(dtype).max
    batch["unit"][[1, 2, 3, 5, 6]] = np.nan
    batch["valid"] = batch["valid"][:, 0]
    batch["bank_valid"] = batch["bank_valid"][:, 1]
    assert _reference_conditional_check(batch, [4, 0, 4]).committed.sum() == 2


def test_default_availability(dtype):
    batch = _reference_conditional_batch(dtype)
    batch["available"][:] = True
    expected = _reference_conditional_check(batch)
    del batch["available"]
    for actual, wanted in zip(reset_state_bank(**batch), expected, strict=True):
        assert_array_equal(actual, wanted, strict=True)


@pytest.mark.parametrize("field,value", [
    ("record_ids", np.zeros(7, dtype=int)), ("record_ids", np.arange(7) - 1),
    ("bank_valid", np.ones((7, 2), bool)), ("valid", np.ones((7, 3), int)),
    ("available", np.ones(7, int)), ("env_tags", np.zeros(6, int)),
    ("bank_tags", np.ones(7, float)), ("bank_qvel", np.zeros((7, 7))),
    ("bank_act", np.ones((7, 2), int)), ("unit", np.zeros((7, 1))),
])
def test_invalid_layout(field, value):
    batch = _reference_conditional_batch(np.float64)
    batch[field] = value
    with pytest.raises(ValueError):
        reset_state_bank(**batch)


@pytest.mark.parametrize("field,value", [
    ("weights", -1), ("weights", np.inf), ("weights", np.nan),
    ("unit", np.nan), ("unit", -.01), ("unit", 1.01),
])
def test_invalid_draw(dtype, field, value):
    batch = _reference_conditional_batch(dtype)
    batch[field][0] = value
    with pytest.raises(ValueError):
        reset_state_bank(**batch)


@pytest.mark.parametrize("ids,error", [([-1], IndexError), ([1, 7], IndexError), ([True], TypeError),
                                       ([1.5], TypeError), ([[1]], TypeError)])
def test_invalid_request(ids, error):
    with pytest.raises(error):
        reset_state_bank(**_reference_conditional_batch(np.float32), env_ids=ids)


@cache
def _kernel_build(width, size, slots, group):
    from neuron_sim.io.reset.reset_state_bank import kernel as reset_state_bank

    return reset_state_bank.build(width, 13, size, slots, G=group)


def _kernel_case(count, mode):
    rng = np.random.default_rng(142 + count)
    rows = np.arange(count, dtype=np.int32)
    size = 0 if mode == 'empty_bank' else 5
    width = 7 if mode == 'no_act' else 9
    state = rng.normal(size=(count, width)).astype(np.float32)
    bank = rng.normal(size=(size, width)).astype(np.float32)
    ring = rng.normal(size=(count, 3, 4)).astype(np.float32)
    reward = rng.normal(size=count).astype(np.float32)
    counters = np.stack((rows % 3, 3 - rows % 3, 2**25 + 1 + rows), axis=1)
    candidates = (rows[:, None] + np.array([4, 2, 1, 4, 0, 3], np.int32)) % 5
    weights = np.tile(np.array([1, 0, 2, 1, 4, 0], np.float32), (count, 1))
    unit = rng.random(count, dtype=np.float32)
    valid = np.ones_like(candidates)
    requested = np.ones(count, np.int32)
    if mode == 'endpoints':
        unit[:] = np.resize(np.array([1, 0, .125, .375, .5], np.float32), count)
    elif mode == 'masked':
        requested[::3] = 0
        valid[::2, 4] = 0
        valid[1::4, :3] = 0
        weights[2::5] = 0
    elif mode == 'padding':
        valid[:, [0, 4]] = 0
        valid[1::3] = 0
        unit[:] = 1
    elif mode == 'remapped':
        candidates = rng.integers(0, size, candidates.shape, dtype=np.int32)
        weights[:] = rng.uniform(0, 5, weights.shape)
        bank += 10
    elif mode == 'empty_bank':
        valid[:] = 0
    elif mode == 'empty_slots':
        candidates, weights, valid = (array[:, :0] for array in (candidates, weights, valid))
    elif mode == 'no_act':
        weights[:] = rng.uniform(0, 5, weights.shape)
        requested[1::2] = 0
    elif mode == 'rounding':
        weights[:] = [2**24, 1, 1, 1, 1, 0]
        unit[::2] = 1
        unit[1::2] = np.nextafter(np.float32(1), np.float32(0))
    elif mode == 'ignored':
        requested[:] = 0
        weights[:] = np.nan
        unit[:] = np.nan
        candidates[:] = 999
    expected = reset_from_bank(
        state[:, :4], state[:, 4:7], state[:, 7:], bank_qpos=bank[:, :4], bank_qvel=bank[:, 4:7],
        bank_act=bank[:, 7:], candidates=np.where(valid, candidates, -1), weights=np.where(valid, weights, 0),
        unit=unit, ring=ring, cursor=counters[:, 0], length=counters[:, 1], episode_reward=reward,
        episode_length=counters[:, 2], env_ids=rows[requested != 0],
    )
    slots = candidates.shape[1]
    if not slots:
        candidates = np.full((count, 1), -1, np.int32)
        weights = np.zeros((count, 1), np.float32)
        valid = np.zeros((count, 1), np.int32)
    if not size:
        bank = np.zeros((1, width), np.float32)
    group = (count + 127) // 128
    indices = np.pad(rows, (0, 128 * group - count))
    history = np.column_stack((ring.reshape(count, -1), reward))
    fields = (state, history, counters, candidates, weights, valid, unit, requested)
    packed = [field[indices].reshape(128, group, 1, -1) for field in fields]
    packed.insert(1, np.broadcast_to(bank, (128, group, *bank.shape)).copy())
    args = tuple(np.ascontiguousarray(field) for field in packed)
    return (width, size, slots, group), args, expected


def _compiled(kernel, args, folder):
    compiler = compiled.fresh()
    neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    return outputs


def _kernel_check(outputs, expected):
    count = len(expected.source)
    state, history, counters, selection = (array.reshape(-1, array.shape[-1])[:count] for array in outputs)
    assert counters.dtype == selection.dtype == np.int32
    actual = (state[:, :4], state[:, 4:7], state[:, 7:], history[:, :-1].reshape(count, 3, 4),
              counters[:, 0], counters[:, 1], history[:, -1], counters[:, 2], *selection.T)
    worst = 0.0
    for name, result, ref in zip(expected._fields, actual, expected, strict=True):
        if ref.dtype == np.float32:
            diff = np.abs(result.astype(np.float64) - ref)
            bound = 16 * np.finfo(np.float32).eps * (np.abs(ref.astype(np.float64)) + 1)
            worst = max(worst, np.max(diff / bound, initial=0))
            np.testing.assert_array_equal(result.view(np.uint32), ref.view(np.uint32), err_msg=name, strict=True)
        else:
            np.testing.assert_array_equal(result, ref, err_msg=name)
    assert worst <= 1


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('level', ['level1', 'level2'])
@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('mode', ['random', 'endpoints', 'masked', 'padding', 'remapped', 'rounding', 'ignored',
                                  'empty_slots', 'empty_bank', 'no_act'])
def test_reset(level, count, mode, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    dimensions, args, expected = _kernel_case(count, mode)
    if level == 'level1':
        with _testing.simulator_only():
            kernel = _kernel_build(*dimensions)
            outputs = kernel.simulate_batch(*args)
    else:
        kernel = _kernel_build(*dimensions)
        outputs = _compiled(kernel, args, tmp_path)
    assert kernel.shapes == tuple(arg.shape for arg in args)
    assert kernel.dtypes == tuple(arg.dtype for arg in args)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    _kernel_check(outputs, expected)


@cache
def _kernel_conditional_build(width, bits, ids, group):
    from neuron_sim.io.reset.reset_state_bank import kernel as reset_state_bank

    return reset_state_bank.build_conditional(width, bits, ids, G=group)


def _limbs(values):
    return ((values.astype(np.uint64)[:, None] >> np.arange(0, 64, 16, dtype=np.uint64)) & 65535).astype(np.int32)


def _kernel_conditional_case(count, mode):
    rng = np.random.default_rng(632 + count)
    rows = np.arange(count)
    ids = IDS[::-1] if mode == 'permuted' else IDS
    if mode == 'empty':
        ids = ()
    size = len(ids)
    width = 13 if mode == 'no_act' else 16
    state = rng.uniform(-2, -1, (count, width)).astype(np.float32)
    bank = rng.uniform(1, 2, (size, width)).astype(np.float32)
    valid = rng.integers(2, size=(count, 4), dtype=np.int32)
    bank_valid = ((np.arange(size)[:, None] >> np.arange(4)) & 1).astype(np.int32)
    tags = np.array([TAG, -2, TAG, TAG, TAG, -2, TAG + 1])[:size]
    env_tags = np.resize([TAG, -2, TAG + 1, 3], count)
    weights = np.array([3, 2, 1, 0, 100, 4, 5], np.float32)[:size]
    available = np.array([1, 1, 1, 1, 0, 1, 1], np.int32)[:size]
    requested = np.ones(count, np.int32)
    unit = rng.random(count, dtype=np.float32)
    if mode == 'single':
        env_tags[:] = TAG + 1
    elif mode == 'boundary':
        env_tags[:] = TAG
        unit[:] = np.resize([0, .125, np.nextafter(np.float32(.25), np.float32(0)), .25, .5, .875, 1], count)
    elif mode == 'partial':
        requested[1::3] = 0
        unit[requested == 0] = np.nan
        state[1, :3] = [-0., np.inf, np.nan]
    elif mode == 'remap':
        tags[:] = [-7, -7, 2, 2, -7, 99, 2]
        env_tags[:] = np.resize([2, -7, 99], count)
        available[:] = [0, 1, 1, 0, 1, 1, 1]
        weights[:] = rng.uniform(1, 8, size)
        unit[:] = 1 - unit
        bank += 10
        bank_valid ^= 1
    elif mode == 'zero':
        weights[:] = 0
    elif mode == 'disabled':
        available[:] = 0
    elif mode == 'mismatch':
        env_tags[:] = TAG + 2**32
    elif mode == 'ignored':
        requested[:] = 0
        unit[:] = np.nan
    elif mode == 'rounding':
        env_tags[:] = TAG
        weights[:] = [1, 0, 2**24, 1, 0, 0, 0]
        unit[:] = np.resize([1 - 2**-24, 1], count)
    elif mode == 'filtered':
        env_tags[:] = TAG
        weights[[1, 4, 5]] = np.finfo(np.float32).max
        bank[4] = np.nan

    expected = reference(state[:, :7], state[:, 7:13], state[:, 13:], valid.astype(bool),
                         bank_qpos=bank[:, :7], bank_qvel=bank[:, 7:13], bank_act=bank[:, 13:],
                         bank_valid=bank_valid.astype(bool), record_ids=np.array(ids, np.int64), weights=weights,
                         env_tags=env_tags, bank_tags=tags, available=available.astype(bool), unit=unit,
                         env_ids=rows[requested != 0])
    group = (count + 127) // 128
    indices = np.pad(rows, (0, 128 * group - count))

    def lanes(data):
        return data[indices].reshape(128, group, 1, -1)

    def shared(data):
        if not size:
            data = np.ones((1, *data.shape[1:]), data.dtype)
        return np.broadcast_to(data.reshape(len(data), -1), (128, group, len(data), data.size // len(data))).copy()

    mask = lanes(requested)
    mask.reshape(-1)[count:] = 0
    args = (lanes(state), shared(bank), lanes(valid), shared(bank_valid), lanes(_limbs(env_tags)),
            shared(_limbs(tags)), shared(weights), shared(available), lanes(unit), mask)
    return (width, valid.shape[1], ids, group), args, expected


def _kernel_conditional_check(outputs, args, expected, ids):
    state, valid, identity, selection = (data.reshape(-1, data.shape[-1]) for data in outputs)
    count = len(expected.source)
    assert valid.dtype == identity.dtype == selection.dtype == np.int32
    assert state.dtype == np.float32
    for name, field in [('qpos', state[:, :7]), ('qvel', state[:, 7:13]), ('act', state[:, 13:])]:
        ref = getattr(expected, name)
        assert_array_equal(field[:count].view(np.uint32), ref.view(np.uint32), strict=True, err_msg=name)
    assert_array_equal(valid[:count], expected.valid)
    assert_array_equal(selection[:count, 0], expected.source)
    assert_array_equal(selection[:count, 2], expected.committed)
    slots = [sorted(ids).index(value) if value >= 0 else -1 for value in expected.record_id]
    assert_array_equal(selection[:count, 1], slots)
    digits = _limbs(expected.record_id)
    digits[~expected.committed] = -1
    assert_array_equal(identity[:count], digits)
    original = args[0].reshape(state.shape)
    assert_array_equal(state[count:].view(np.uint32), original[count:].view(np.uint32))
    assert_array_equal(valid[count:], args[2].reshape(valid.shape)[count:])
    assert_array_equal(identity[count:], -1)
    assert_array_equal(selection[count:, :2], -1)
    assert_array_equal(selection[count:, 2], 0)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('level', ['nki', 'trn2'])
@pytest.mark.parametrize('count,mode', CASES)
def test_conditional(level, count, mode, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    dimensions, args, expected = _kernel_conditional_case(count, mode)
    kernel = _kernel_conditional_build(*dimensions)
    assert kernel.shapes == tuple(data.shape for data in args)
    assert kernel.dtypes == tuple(data.dtype for data in args)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    if level == 'nki':
        with _testing.simulator_only():
            outputs = kernel.simulate_batch(*args)
    else:
        compiler = compiled.fresh()
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(tmp_path),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    _kernel_conditional_check(outputs, args, expected, dimensions[2])
