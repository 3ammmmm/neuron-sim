"""Independent integer reference and replay checks for environment streams, then both simulators against that
reference, including actual count feedback.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.io.randomization.env_random_stream.reference import env_random_stream
from neuron_sim.io.randomization.env_random_stream.reference import env_random_stream as reference
from tests.support import compiled

BASE = 2**32
PERIOD = 2**64


def _scalar(seed, identity, episode, channel, count):
    high, low = divmod(count % PERIOD, BASE)
    state = (low, high, identity, episode)
    for step in range(10):
        upper, lower = divmod(0xD2511F53 * state[0], BASE)
        top, bottom = divmod(0xCD9E8D57 * state[2], BASE)
        key0 = (seed + step * 0x9E3779B9) % BASE
        key1 = (channel + step * 0xBB67AE85) % BASE
        state = (top ^ state[1] ^ key0, bottom, upper ^ state[3] ^ key1, lower)
    return state[0]


@pytest.mark.parametrize('seed,identity,episode,channel,count,word', [
    (0, 0, 0, 0, 0, 0x6627E8D5),
    (0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFFFFFFFFFF, 0x408F276D),
    (0xA4093822, 0x13198A2E, 0x03707344, 0x299F31D0, 0x85A308D3243F6A88, 0xD16CFE09),
    (0, 0xD942A9DA, 0xD9F19CE4, 0, 0x58DD724A86D9CCCE, 0),
    (0, 0x084DCD99, 0x44E9FD2C, 0, 0xBDB89FEC736C0D8A, 0xFFFFFFFF),
])
def test_fixed_vectors(seed, identity, episode, channel, count, word):
    """Random123 tests/kat_vectors Philox4x32-10 first words, then two inverse-derived endpoints."""
    assert _scalar(seed, identity, episode, channel, count) == word
    for dtype in (np.float32, np.float64):
        words, unit, advanced = env_random_stream(seed, [identity], [episode], channel, [count], dtype=dtype)
        np.testing.assert_array_equal(words, np.array([[word]], np.uint32), strict=True)
        expected = (word // 256) / 2**24 if dtype == np.float32 else word / BASE
        np.testing.assert_array_equal(unit, np.array([[expected]], dtype), strict=True)
        assert 0 <= unit.item() < 1
        assert advanced.item() == (count + 1) % PERIOD


def _reference_batch(nenv):
    rows = np.arange(nenv, dtype=np.uint32)
    counts = np.resize(np.array([0, BASE - 2, BASE, PERIOD - 1, 2**63 - 1], np.uint64), nenv)
    return 17 + rows * 4099, rows % 11, counts, rows % 3 != 1


def _draw(ids, episodes, counts, mask, *, channel=31, size=5, dtype=np.float64):
    return env_random_stream(781, ids, episodes, channel, counts, size=size, selected=mask, dtype=dtype)


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('size', [0, 7])
def test_scalar_and_carries(nenv, dtype, size):
    inputs = _reference_batch(nenv)
    for array in inputs:
        array.flags.writeable = False
    words, unit, advanced = _draw(*inputs, size=size, dtype=dtype)
    reference = []
    next_counts = []
    for identity, episode, count, commit in zip(*inputs, strict=True):
        reference.append([_scalar(781, int(identity), int(episode), 31, int(count) + col) for col in range(size)])
        next_counts.append((int(count) + (size if commit else 0)) % PERIOD)
    expected = np.array(reference, dtype=np.uint32)
    np.testing.assert_array_equal(words, expected, strict=True)
    scale = 256 if dtype == np.float32 else 1
    expected_unit = (expected // scale).astype(np.float64) / (BASE // scale)
    np.testing.assert_array_equal(unit, expected_unit.astype(dtype), strict=True)
    np.testing.assert_array_equal(advanced, np.array(next_counts, np.uint64), strict=True)


def test_reorder_and_split_batch():
    inputs = _reference_batch(129)
    order = np.arange(129) * 67 % 129
    whole = _draw(*inputs)
    parts = [_draw(*(array[rows] for array in inputs)) for rows in np.split(order, [1, 8, 128])]
    for field, expected in enumerate(whole):
        np.testing.assert_array_equal(np.concatenate([part[field] for part in parts]), expected[order], strict=True)


@pytest.mark.parametrize('commit', [True, False])
def test_mask_controls_only_progress(commit):
    ids, episodes, counts, mask = _reference_batch(129)
    mask.fill(commit)
    first = _draw(ids, episodes, counts, mask, size=3)
    second = _draw(ids, episodes, first[2], mask, size=4)
    whole = env_random_stream(781, ids, episodes, 31, counts, size=7)
    start = 3 if commit else 0
    for field in (0, 1):
        np.testing.assert_array_equal(first[field], whole[field][:, :3])
        np.testing.assert_array_equal(second[field], whole[field][:, start:start + 4])
    np.testing.assert_array_equal(second[2], whole[2] if commit else counts)


@pytest.mark.parametrize('row', [0, 64, 128])
def test_single_counter_isolation(row):
    inputs = _reference_batch(129)
    before = _draw(*inputs)
    inputs[2][row] ^= np.uint64(2**48)
    after = _draw(*inputs)
    others = np.arange(129) != row
    for old, new in zip(before, after, strict=True):
        np.testing.assert_array_equal(old[others], new[others])
        assert not np.array_equal(old[row], new[row])


def test_local_episode_reset():
    ids, episodes, counts, mask = _reference_batch(129)
    prior = _draw(ids, episodes, counts, mask)
    episodes[mask] += 1
    counts[mask] = 0
    reset = _draw(ids, episodes, counts, mask)
    for old, new in zip(prior, reset, strict=True):
        np.testing.assert_array_equal(old[~mask], new[~mask])
    for row in np.flatnonzero(mask):
        expected = [_scalar(781, int(ids[row]), int(episodes[row]), 31, col) for col in range(5)]
        np.testing.assert_array_equal(reset[0][row], expected)
        assert reset[2][row] == 5
    assert not np.array_equal(prior[0][0], reset[0][0])


def test_channel_isolation():
    ids, episodes, counts, mask = _reference_batch(7)
    first = _draw(ids, episodes, counts, mask)
    other = _draw(ids, episodes, counts, mask, channel=32)
    assert np.all(np.any(other[0] != first[0], axis=1))
    _draw(ids, episodes, other[2], mask, channel=32, size=13)
    resumed = _draw(ids, episodes, first[2], mask)
    for row in range(7):
        start = int(counts[row]) + (5 if mask[row] else 0)
        expected = [_scalar(781, int(ids[row]), int(episodes[row]), 31, start + col) for col in range(5)]
        np.testing.assert_array_equal(resumed[0][row], expected)


@pytest.mark.parametrize('name,value', [
    ('seed', -1), ('channel', BASE), ('env_ids', [BASE]), ('episodes', [1.0]),
    ('counts', [-1]), ('counts', [PERIOD]), ('counts', [[1]]), ('episodes', [1, 2]),
    ('selected', [1]), ('selected', True), ('size', -1), ('size', True),
])
def test_invalid_input(name, value):
    args = dict(seed=1, env_ids=[0], episodes=[0], channel=2, counts=[0])
    args[name] = value
    with pytest.raises(ValueError):
        env_random_stream(**args)


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def draw(request, tmp_path_factory):
    from neuron_sim.io.randomization.env_random_stream import kernel as stream
    from tests.support import kernel_contract_checks as _testing

    if request.param == 'trn2':
        compiler = compiled.fresh()

    def checked(ids, episodes, counts, selected=None, *, seed=781, channel=31, size=3):
        args = seed, ids, episodes, channel, counts
        expected = reference(*args, size=size, selected=selected, dtype=np.float32)
        if request.param == 'nki':
            with _testing.simulator_only():
                actual = stream.env_random_stream(*args, size=size, selected=selected)
        else:
            data = stream.bind(*args, size=size, selected=selected)
            kernel = stream.build(size=size)
            batches = []
            for inputs in kernel.batches(data):
                folder = tmp_path_factory.mktemp('stream')
                neff, outputs = compiler.compile_trn2(kernel.function, *inputs, artifacts_dir=str(folder),
                                                      simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
                batches.append(outputs)
            assert len(batches) == (len(ids) + 127) // 128
            words, unit, pairs = (np.concatenate(parts)[:len(ids), 0] for parts in zip(*batches, strict=True))
            actual = words.view(np.uint32), unit, pairs.view(np.uint64).reshape(-1)
        for result, target in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(result, target, strict=True)
        return actual

    return checked


def _kernel_batch(nenv):
    rng = np.random.default_rng(121)
    ids, episodes = rng.integers(2**32, size=(2, nenv), dtype=np.uint32)
    counts = rng.integers(2**64, size=nenv, dtype=np.uint64)
    counts[:7] = [0, 65535, 2**32 - 2, 2**32 - 1, 2**63 - 1, 2**64 - 2, 2**64 - 1]
    return ids, episodes, counts, np.arange(nenv) % 3 != 1


@pytest.mark.simulator
@pytest.mark.parametrize('value,word', [(0, 0x6627E8D5), (2**32 - 1, 0x408F276D)])
def test_known_answers(draw, value, word):
    words, _, _ = draw([value], [value], [value * (2**32 + 1)], seed=value, channel=value, size=1)
    assert words.item() == word


@pytest.mark.simulator
def test_unit_endpoints(draw):
    words, unit, _ = draw([0xD942A9DA, 0x084DCD99], [0xD9F19CE4, 0x44E9FD2C],
                          np.array([0x58DD724A86D9CCCE, 0xBDB89FEC736C0D8A], np.uint64), seed=0, channel=0)
    np.testing.assert_array_equal(words[:, 0], [0, 2**32 - 1])
    np.testing.assert_array_equal(unit[:, 0], [0, 1 - 2**-24])


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [7, 129])
def test_carries_and_mask(draw, nenv):
    inputs = _kernel_batch(nenv)
    for array in inputs:
        array.flags.writeable = False
    draw(*inputs, size=7, seed=0x81234567, channel=0xFEEDABCD)


@pytest.mark.simulator
def test_reorder_split(draw):
    inputs = _kernel_batch(129)
    whole = draw(*inputs)
    order = np.arange(129) * 67 % 129
    parts = [draw(*(array[rows] for array in inputs)) for rows in np.split(order, [7])]
    for expected, pieces in zip(whole, zip(*parts, strict=True), strict=True):
        np.testing.assert_array_equal(np.concatenate(pieces), expected[order], strict=True)


@pytest.mark.simulator
def test_continuation(draw):
    ids, episodes, counts, mask = _kernel_batch(7)
    first = draw(ids, episodes, counts, mask)
    second = draw(ids, episodes, first[2], ~mask)
    for index in (0, 1):
        np.testing.assert_array_equal(second[index][~mask], first[index][~mask])
    np.testing.assert_array_equal(second[2], counts + np.uint64(3))


@pytest.mark.simulator
def test_local_reset(draw):
    ids, episodes, counts, mask = _kernel_batch(129)
    before = draw(ids, episodes, counts, mask)
    reset = np.arange(129) % 64 == 0
    episodes[reset] += 1
    counts[reset] = 0
    after = draw(ids, episodes, counts, mask)
    for old, new in zip(before, after, strict=True):
        np.testing.assert_array_equal(old[~reset], new[~reset])


@pytest.mark.simulator
def test_runtime_keys(draw):
    inputs = _kernel_batch(7)
    original = draw(*inputs)
    for changed in (draw(*inputs, seed=782), draw(*inputs, channel=32)):
        assert np.any(original[0] != changed[0])
        np.testing.assert_array_equal(original[2], changed[2])
