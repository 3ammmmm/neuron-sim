"""Philox4x32-10 uniforms of the path tracer: published known answers, an independent integer model, the properties
of the per-ray streams, input checks, and the kernel against the reference bit for bit in the NKI simulator.
"""

import numpy as np
import pytest

from neuron_sim.render.pathtrace.pathtrace_random import reference
from neuron_sim.render.pathtrace.pathtrace_random.static import BLOCK_BSDF, BLOCK_CAMERA, BLOCK_LIGHT

BASE = 2**32
ONES = BASE - 1

# Philox4x32-10 known answers from the Random123 kat_vectors file (the "philox4x32 10" lines):
# (key0, key1), (c0, c1, c2, c3) -> four output words.
KNOWN_ANSWERS = [
    ((0, 0), (0, 0, 0, 0), (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)),
    ((ONES, ONES), (ONES, ONES, ONES, ONES), (0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD)),
    ((0xA4093822, 0x299F31D0), (0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344),
     (0xD16CFE09, 0x94FDCCEB, 0x5001E420, 0x24126EA1)),
]


def _scalar_philox(key0, key1, c0, c1, c2, c3):
    """Philox4x32-10 on Python integers, written independently of the unit."""
    state = (c0, c1, c2, c3)
    for step in range(10):
        upper, lower = divmod(0xD2511F53 * state[0], BASE)
        top, bottom = divmod(0xCD9E8D57 * state[2], BASE)
        k0 = (key0 + step * 0x9E3779B9) % BASE
        k1 = (key1 + step * 0xBB67AE85) % BASE
        state = (top ^ state[1] ^ k0, bottom, upper ^ state[3] ^ k1, lower)
    return state


def _batch(nenv, nray, seed=5):
    """Environment ids, pixels and a mask with some invalid lanes, covering words with the top bit set."""
    rng = np.random.default_rng(seed)
    env = rng.integers(0, BASE, nenv, dtype=np.uint64).astype(np.uint32)
    env[0] = ONES
    pixel = rng.integers(0, BASE, (nenv, nray), dtype=np.uint64)
    pixel[:, 0] = 0
    if nray > 1:
        pixel[:, 1] = ONES
    valid = rng.random((nenv, nray)) < 0.8
    valid[:, :2] = True
    return env, pixel, valid


def _expected(seed, env, pixel, sample, bounce, block, valid):
    """The documented mapping, computed with the integer model."""
    nenv, nray = valid.shape
    unit = np.zeros((nenv, nray, 4), np.float32)
    for e in range(nenv):
        for r in range(nray):
            if valid[e, r]:
                words = _scalar_philox(seed, int(env[e]), int(pixel[e, r]), sample, bounce, block)
                unit[e, r] = [np.float32(word >> 8) * np.float32(2.0**-24) for word in words]
    return unit


@pytest.mark.parametrize('key,counter,words', KNOWN_ANSWERS)
def test_known_answers(key, counter, words):
    assert _scalar_philox(*key, *counter) == words
    actual = reference.philox(*key, *counter)
    assert len(actual) == 4
    for word, value in zip(actual, words, strict=True):
        assert np.asarray(word).dtype == np.uint32
        assert int(word) == value
    unit = reference.random_uniforms(key[0], [key[1]], [[counter[0]]], *counter[1:], np.ones((1, 1), bool))
    expected = np.array([np.float32(word >> 8) * np.float32(2.0**-24) for word in words], np.float32)
    np.testing.assert_array_equal(unit[0, 0], expected, strict=True)


def test_known_answers_as_arrays():
    """The same answers in one broadcast call, with the key given as scalars."""
    counters = np.array([counter for key, counter, words in KNOWN_ANSWERS[:2]], np.uint32)
    keys = np.array([key for key, counter, words in KNOWN_ANSWERS[:2]], np.uint32)
    actual = reference.philox(keys[:, 0], keys[:, 1], *counters.T)
    expected = np.array([words for key, counter, words in KNOWN_ANSWERS[:2]], np.uint32)
    np.testing.assert_array_equal(np.stack(actual, axis=-1), expected, strict=True)


def test_philox_matches_integer_model():
    rng = np.random.default_rng(11)
    inputs = rng.integers(0, BASE, (6, 64), dtype=np.uint64)
    actual = np.stack(reference.philox(*inputs), axis=-1)
    expected = np.array([_scalar_philox(*map(int, column)) for column in inputs.T], np.uint32)
    np.testing.assert_array_equal(actual, expected, strict=True)


def test_philox_broadcasts():
    pixels = np.arange(12, dtype=np.uint32).reshape(3, 4)
    actual = reference.philox(7, np.array([[1], [2], [3]]), pixels, 0, 4, BLOCK_BSDF)
    for word in actual:
        assert word.shape == (3, 4) and word.dtype == np.uint32
    for row in range(3):
        for col in range(4):
            expected = _scalar_philox(7, row + 1, int(pixels[row, col]), 0, 4, BLOCK_BSDF)
            assert tuple(int(word[row, col]) for word in actual) == expected


@pytest.mark.parametrize('arguments,error', [
    ((-1, 0, 0, 0, 0, 0), ValueError),
    ((0, BASE, 0, 0, 0, 0), ValueError),
    ((0, 0, np.array([0, -3]), 0, 0, 0), ValueError),
    ((0, 0, 0.5, 0, 0, 0), TypeError),
    ((0, 0, 0, True, 0, 0), TypeError),
    ((0, 0, 0, 0, np.zeros(2, np.float32), 0), TypeError),
    ((0, 0, np.zeros(2, np.uint32), np.zeros(3, np.uint32), 0, 0), ValueError),
])
def test_philox_rejects(arguments, error):
    with pytest.raises(error):
        reference.philox(*arguments)


def test_draw_blocks():
    assert (BLOCK_CAMERA, BLOCK_LIGHT, BLOCK_BSDF) == (0, 1, 2)


@pytest.mark.parametrize('nenv,nray', [(1, 1), (2, 37), (3, 130)])
def test_uniforms_follow_the_mapping(nenv, nray):
    env, pixel, valid = _batch(nenv, nray)
    unit = reference.random_uniforms(ONES, env, pixel, 3, 2, BLOCK_LIGHT, valid)
    assert unit.shape == (nenv, nray, 4) and unit.dtype == np.float32
    np.testing.assert_array_equal(unit, _expected(ONES, env, pixel, 3, 2, BLOCK_LIGHT, valid), strict=True)


def test_uniforms_range_and_exact_grid():
    env, pixel, valid = _batch(4, 500)
    unit = reference.random_uniforms(123, env, pixel, 0, 0, BLOCK_CAMERA, valid)
    assert (unit >= 0).all() and (unit < 1).all()
    scaled = unit.astype(np.float64) * 2**24
    np.testing.assert_array_equal(scaled, np.floor(scaled))


def test_uniforms_are_deterministic():
    env, pixel, valid = _batch(3, 257)
    arguments = (99, env, pixel, 5, 1, BLOCK_BSDF, valid)
    snapshots = [array.copy() for array in (env, pixel, valid)]
    first = reference.random_uniforms(*arguments)
    second = reference.random_uniforms(*arguments)
    assert np.array_equal(first, second)
    for array, before in zip((env, pixel, valid), snapshots, strict=True):
        np.testing.assert_array_equal(array, before, strict=True)


def test_uniforms_do_not_depend_on_lane_order():
    env, pixel, valid = _batch(3, 64)
    unit = reference.random_uniforms(8, env, pixel, 2, 3, BLOCK_LIGHT, valid)
    rng = np.random.default_rng(2)
    rays = rng.permutation(64)
    envs = np.array([2, 0, 1])
    moved = reference.random_uniforms(8, env[envs], pixel[envs][:, rays], 2, 3, BLOCK_LIGHT, valid[envs][:, rays])
    np.testing.assert_array_equal(moved, unit[envs][:, rays], strict=True)


def test_uniforms_do_not_depend_on_other_lanes():
    env, pixel, valid = _batch(2, 40)
    unit = reference.random_uniforms(8, env, pixel, 0, 1, BLOCK_BSDF, valid)
    other = pixel.copy()
    other[:, 1:] = (other[:, 1:] + 12345) % BASE
    changed = reference.random_uniforms(8, env, other, 0, 1, BLOCK_BSDF, valid)
    np.testing.assert_array_equal(changed[:, 0], unit[:, 0], strict=True)
    for e in range(2):
        for r in np.flatnonzero(valid[e]):
            alone = reference.random_uniforms(8, env[e:e + 1], pixel[e:e + 1, r:r + 1], 0, 1, BLOCK_BSDF,
                                              np.ones((1, 1), bool))
            np.testing.assert_array_equal(alone[0, 0], unit[e, r], strict=True)


@pytest.mark.parametrize('change', ['block', 'bounce', 'sample', 'env', 'seed', 'pixel'])
def test_distinct_addresses_give_distinct_streams(change):
    nray = 512
    env = np.array([4], np.uint32)
    pixel = np.arange(nray)[None]
    valid = np.ones((1, nray), bool)
    base = dict(seed=17, env=env, pixel=pixel, sample=0, bounce=0, block=BLOCK_CAMERA, valid=valid)
    other = dict(base, **{'block': {'block': BLOCK_LIGHT}, 'bounce': {'bounce': 1}, 'sample': {'sample': 1},
                          'env': {'env': env + 1}, 'seed': {'seed': 18}, 'pixel': {'pixel': pixel + nray}}[change])
    first = reference.random_uniforms(**base)
    second = reference.random_uniforms(**other)
    assert np.mean(first == second) < 0.01


def test_blocks_bounces_and_samples_are_pairwise_distinct():
    pixel = np.arange(256)[None]
    valid = np.ones((1, 256), bool)
    streams = [reference.random_uniforms(1, [0], pixel, sample, bounce, block, valid)
               for sample in range(3) for bounce in range(3) for block in (BLOCK_CAMERA, BLOCK_LIGHT, BLOCK_BSDF)]
    for i, first in enumerate(streams):
        for second in streams[i + 1:]:
            assert np.mean(first == second) < 0.01


def test_invalid_lanes_are_zero_and_ignore_their_pixels():
    env, pixel, valid = _batch(2, 50)
    valid[1, 7] = False
    unit = reference.random_uniforms(3, env, pixel, 1, 0, BLOCK_LIGHT, valid)
    np.testing.assert_array_equal(unit[~valid], 0)
    garbage = pixel.astype(np.int64)
    garbage[~valid] = -1
    np.testing.assert_array_equal(reference.random_uniforms(3, env, garbage, 1, 0, BLOCK_LIGHT, valid), unit,
                                  strict=True)
    none = reference.random_uniforms(3, env, pixel, 1, 0, BLOCK_LIGHT, np.zeros_like(valid))
    np.testing.assert_array_equal(none, np.zeros((2, 50, 4), np.float32), strict=True)


def test_uniformity():
    """Mean, variance and a ten-bin histogram of 1e5 draws, with bounds of about five standard deviations."""
    nray = 25_000
    unit = reference.random_uniforms(2024, [9], np.arange(nray)[None], 0, 0, BLOCK_BSDF, np.ones((1, nray), bool))
    values = unit.astype(np.float64).reshape(-1)
    assert values.size == 100_000
    assert abs(values.mean() - 0.5) < 0.005
    assert abs(values.var() - 1 / 12) < 0.0015
    for column in range(4):
        assert abs(unit[..., column].mean() - 0.5) < 0.01
    counts = np.histogram(values, bins=10, range=(0, 1))[0] / values.size
    np.testing.assert_allclose(counts, 0.1, atol=0.005)
    pairs = np.corrcoef(unit.reshape(-1, 4).T)
    np.testing.assert_allclose(pairs, np.eye(4), atol=0.04)


def test_empty_batches():
    for nenv, nray in ((0, 5), (2, 0)):
        unit = reference.random_uniforms(0, np.zeros(nenv, np.uint32), np.zeros((nenv, nray), np.int64), 0, 0,
                                         BLOCK_CAMERA, np.ones((nenv, nray), bool))
        assert unit.shape == (nenv, nray, 4) and unit.dtype == np.float32


def _good():
    return dict(seed=1, env=np.zeros(2, np.uint32), pixel=np.zeros((2, 3), np.int64), sample=0, bounce=0,
                block=BLOCK_CAMERA, valid=np.ones((2, 3), bool))


@pytest.mark.parametrize('change,error', [
    ({'seed': True}, TypeError),
    ({'seed': 1.0}, TypeError),
    ({'seed': -1}, ValueError),
    ({'seed': BASE}, ValueError),
    ({'sample': -1}, ValueError),
    ({'bounce': 2.0}, TypeError),
    ({'block': BASE}, ValueError),
    ({'env': np.zeros(3, np.uint32)}, ValueError),
    ({'env': np.zeros(2, np.float32)}, TypeError),
    ({'env': np.array([0, -1])}, ValueError),
    ({'pixel': np.zeros((2, 4), np.int64)}, ValueError),
    ({'pixel': np.zeros((2, 3), np.float64)}, TypeError),
    ({'pixel': np.full((2, 3), BASE, np.int64)}, ValueError),
    ({'pixel': np.full((2, 3), -1, np.int64)}, ValueError),
    ({'valid': np.ones((2, 3), np.int32)}, TypeError),
    ({'valid': np.ones(2, bool)}, ValueError),
])
def test_uniforms_reject(change, error):
    with pytest.raises(error):
        reference.random_uniforms(**dict(_good(), **change))


@pytest.mark.simulator
@pytest.mark.parametrize('nenv,nray', [(1, 200), (3, 77)])
def test_kernel_equals_reference(nenv, nray):
    from neuron_sim.render.pathtrace.pathtrace_random import kernel

    env, pixel, valid = _batch(nenv, nray, seed=nenv)
    for seed, sample, bounce, block in ((0, 0, 0, BLOCK_CAMERA), (ONES, 7, 3, BLOCK_LIGHT),
                                        (0x80000000, ONES, 1, BLOCK_BSDF)):
        arguments = (seed, env, pixel, sample, bounce, block, valid)
        expected = reference.random_uniforms(*arguments)
        actual = kernel.random_uniforms(*arguments)
        assert actual.shape == (nenv, nray, 4) and actual.dtype == np.float32
        assert np.array_equal(actual, expected)


@pytest.mark.simulator
def test_kernel_known_answers():
    """The first two known answers through the kernel: the uniforms of the published words."""
    from neuron_sim.render.pathtrace.pathtrace_random import kernel

    for (key0, key1), (c0, c1, c2, c3), words in KNOWN_ANSWERS:
        actual = kernel.random_uniforms(key0, [key1], [[c0]], c1, c2, c3, np.ones((1, 1), bool))
        expected = np.array([np.float32(word >> 8) * np.float32(2.0**-24) for word in words], np.float32)
        assert np.array_equal(actual[0, 0], expected)


@pytest.mark.simulator
def test_kernel_several_launches_and_empty():
    """More rays than one launch holds, so the batches and their padding are exercised; then empty batches."""
    from neuron_sim.render.pathtrace.pathtrace_random import kernel

    nray = 128 * kernel._LARGEST_G + 129
    env, pixel, valid = _batch(1, nray, seed=21)
    arguments = (5, env, pixel, 2, 1, BLOCK_BSDF, valid)
    assert np.array_equal(kernel.random_uniforms(*arguments), reference.random_uniforms(*arguments))
    empty = kernel.random_uniforms(5, np.zeros(2, np.uint32), np.zeros((2, 0), np.int64), 0, 0, BLOCK_CAMERA,
                                   np.ones((2, 0), bool))
    assert empty.shape == (2, 0, 4) and empty.dtype == np.float32


@pytest.mark.simulator
def test_kernel_build_is_cached_and_checked():
    from neuron_sim.render.pathtrace.pathtrace_random import kernel

    leaf = kernel.build()
    assert kernel.build(1) is leaf
    assert kernel.build(2) is not leaf and kernel.build(2).G == 2
    assert leaf.reads == ('key0', 'key1', 'c0', 'c1', 'c2', 'c3') and leaf.writes == ('unit',)
    for G in (0, -1, 1.0, True):
        with pytest.raises(ValueError):
            kernel.build(G)
    with pytest.raises(TypeError):
        kernel.random_uniforms(0.5, [0], [[0]], 0, 0, BLOCK_CAMERA, np.ones((1, 1), bool))
