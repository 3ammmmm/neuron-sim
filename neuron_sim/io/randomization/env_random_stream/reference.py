"""Counter-based environment samples using Philox4x32-10, output word zero.

The uint32 key is (seed, channel); the four uint32 counter words are
(sample low, sample high, stable environment ID, episode). Key additions
wrap at 32 bits; round products are split into exact high and low halves.
Different addresses use distinct generator inputs, not necessarily distinct
output words. Identical addresses replay regardless of row order or mask.
"""

import numpy as np


def _unsigned(value, shape, dtype, name):
    array = np.asarray(value)
    if array.shape != shape or array.dtype.kind not in 'iu':
        raise ValueError(f'{name} must contain integers of shape {shape}')
    if np.any(array < 0) or np.any(array > np.iinfo(dtype).max):
        raise ValueError(f'{name} outside {np.dtype(dtype)} range')
    return array.astype(dtype, copy=False)


def _philox(seed, channel, env_ids, episodes, positions):
    low = positions.astype(np.uint32)
    high = (positions >> 32).astype(np.uint32)
    identity, episode = env_ids[:, None], episodes[:, None]
    for _ in range(10):
        first = low.astype(np.uint64) * 0xD2511F53
        second = identity.astype(np.uint64) * 0xCD9E8D57
        low = (second >> 32).astype(np.uint32) ^ high ^ np.uint32(seed)
        high = second.astype(np.uint32)
        identity = (first >> 32).astype(np.uint32) ^ episode ^ np.uint32(channel)
        episode = first.astype(np.uint32)
        seed = (seed + 0x9E3779B9) & 0xFFFFFFFF
        channel = (channel + 0xBB67AE85) & 0xFFFFFFFF
    return low


def env_random_stream(seed, env_ids, episodes, channel, counts, *, size=1, selected=None, dtype=np.float64):
    """Return (words[E,size], unit[E,size], next_counts[E]) without mutation.

    Seed and channel are uint32 scalars. Pass aligned uint32 ID and episode
    vectors and a uint64 sample count per row. Keep counts per channel; to
    restart a row, change its episode and set its count to zero. Column j
    uses count+j modulo 2**64. All rows get samples, but only rows selected
    by the boolean mask (default all) advance by size modulo 2**64.

    Words cover [0, 2**32). Unit samples use their upper 24 bits (float32)
    or all 32 bits (float64) scaled by 2**-24 or 2**-32 respectively, so
    both return [0, 1) and consume the same addresses as the integer output.
    """
    seed = int(_unsigned(seed, (), np.uint32, 'seed'))
    channel = int(_unsigned(channel, (), np.uint32, 'channel'))
    shape = np.shape(env_ids)
    if len(shape) != 1:
        raise ValueError('expected a vector of stable environment IDs')
    env_ids = _unsigned(env_ids, shape, np.uint32, 'env_ids')
    episodes = _unsigned(episodes, shape, np.uint32, 'episodes')
    counts = _unsigned(counts, shape, np.uint64, 'counts')
    mask = np.ones(shape, dtype=bool) if selected is None else np.asarray(selected)
    if mask.shape != shape or mask.dtype != np.bool_:
        raise ValueError('selected must be a boolean environment vector')
    if isinstance(size, bool) or not isinstance(size, (int, np.integer)) or size < 0:
        raise ValueError('size must be a nonnegative integer')
    if dtype not in (np.float32, np.float64):
        raise TypeError('expected float32 or float64')

    positions = counts[:, None] + np.arange(int(size), dtype=np.uint64)
    words = _philox(seed, channel, env_ids, episodes, positions)
    bits = 24 if dtype == np.float32 else 32
    unit = (words >> (32 - bits)).astype(dtype) * np.dtype(dtype).type(2**-bits)
    return words, unit, np.where(mask, counts + np.uint64(size), counts)
