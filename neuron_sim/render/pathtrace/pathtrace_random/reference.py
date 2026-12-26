"""Philox4x32-10 uniforms per ray, on the host in NumPy (device "reference").

The generator is counter-based: a draw depends only on its address, never on other rays, on the order of the
lanes or on earlier draws. Key ``(seed, environment id)``, counter ``(pixel, sample, bounce, block)``; see
``static.py`` for the mapping and the draw table. Products are formed exactly in 64-bit integers and key additions
wrap at 32 bits, so the words equal the published Philox4x32-10 outputs. The kernel of this unit reproduces the
same float32 uniforms bit for bit.
"""

import numpy as np

from neuron_sim.render.pathtrace.pathtrace_random.static import M0, M1, W0, W1

_ROUNDS = 10
_MASK = 0xFFFFFFFF
_SHIFT = np.uint64(32)
_LOW = np.uint64(_MASK)
_UNIT = np.float32(2.0**-24)


def _words(value, name):
    """An integer array checked to lie in the uint32 range, as uint32."""
    array = np.asarray(value)
    if array.dtype == np.bool_ or array.dtype.kind not in 'iu':
        raise TypeError(f'{name} must hold integers, got {array.dtype}')
    if array.size and (array.min() < 0 or array.max() > _MASK):
        raise ValueError(f'{name} outside the uint32 range [0, 2**32)')
    return array.astype(np.uint32)


def _scalar(value, name):
    """A plain integer in the uint32 range."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f'{name} must be an integer, got {type(value).__name__}')
    if not 0 <= int(value) <= _MASK:
        raise ValueError(f'{name} outside the uint32 range [0, 2**32)')
    return int(value)


def _lanes(seed, env, pixel, sample, bounce, block, valid):
    """Check the arguments of ``random_uniforms`` and return the per-lane key and counter words.

    Returns ``(key0, key1, c0, c1, c2, c3, valid)``: six contiguous uint32 arrays of shape ``(nenv, nray)`` and the
    boolean mask. Pixels of invalid lanes are not checked and are replaced by 0.
    """
    seed, sample, bounce, block = (_scalar(value, name) for value, name in
                                   ((seed, 'seed'), (sample, 'sample'), (bounce, 'bounce'), (block, 'block')))
    valid = np.asarray(valid)
    if valid.dtype != np.bool_:
        raise TypeError(f'valid must be boolean, got {valid.dtype}')
    if valid.ndim != 2:
        raise ValueError(f'valid must have shape (nenv, nray), got {valid.shape}')
    env = np.asarray(env)
    if env.shape != valid.shape[:1]:
        raise ValueError(f'env must have shape ({valid.shape[0]},), got {env.shape}')
    env = _words(env, 'env')
    pixel = np.asarray(pixel)
    if pixel.shape != valid.shape:
        raise ValueError(f'pixel must have shape {valid.shape}, got {pixel.shape}')
    if pixel.dtype == np.bool_ or pixel.dtype.kind not in 'iu':
        raise TypeError(f'pixel must hold integers, got {pixel.dtype}')
    pixel = _words(np.where(valid, pixel, 0), 'pixel')
    shape = valid.shape
    words = (np.full(shape, seed, np.uint32), np.ascontiguousarray(np.broadcast_to(env[:, None], shape)),
             np.ascontiguousarray(pixel), np.full(shape, sample, np.uint32), np.full(shape, bounce, np.uint32),
             np.full(shape, block, np.uint32))
    return (*words, valid)


def _unit(word):
    """The upper 24 bits of a uint32 word as an exact float32 in [0, 1)."""
    return (word >> np.uint32(8)).astype(np.float32) * _UNIT


def philox(key0, key1, c0, c1, c2, c3):
    """Return the four uint32 output words of Philox4x32-10 for key ``(key0, key1)`` and counter ``(c0 .. c3)``.

    Arguments are integers or integer arrays in [0, 2**32) that broadcast together; the words have the
    broadcast shape. One round is ``hi0, lo0 = M0 * c0``; ``hi1, lo1 = M1 * c2``;
    ``(c0, c1, c2, c3) = (hi1 ^ c1 ^ key0, lo1, hi0 ^ c3 ^ key1, lo0)``; the key then advances by ``(W0, W1)``
    modulo 2**32. Raises TypeError for non-integer input and ValueError for values outside the uint32 range or
    shapes that do not broadcast.
    """
    names = ('key0', 'key1', 'c0', 'c1', 'c2', 'c3')
    words = [_words(value, name) for value, name in zip((key0, key1, c0, c1, c2, c3), names, strict=True)]
    try:
        words = np.broadcast_arrays(*words)
    except ValueError:
        raise ValueError('philox arguments do not broadcast together: '
                         + ', '.join(f'{name} {word.shape}' for name, word in zip(names, words, strict=True))) from None
    k0, k1, x0, x1, x2, x3 = (word.astype(np.uint64) for word in words)
    for index in range(_ROUNDS):
        if index:
            k0 = (k0 + np.uint64(W0)) & _LOW
            k1 = (k1 + np.uint64(W1)) & _LOW
        first = x0 * np.uint64(M0)
        second = x2 * np.uint64(M1)
        x0, x1, x2, x3 = (second >> _SHIFT) ^ x1 ^ k0, second & _LOW, (first >> _SHIFT) ^ x3 ^ k1, first & _LOW
    return tuple(word.astype(np.uint32) for word in (x0, x1, x2, x3))


def random_uniforms(seed, env, pixel, sample, bounce, block, valid):
    """Return four float32 uniforms in [0, 1) per ray, shape ``(nenv, nray, 4)``; zero on invalid lanes.

    ``seed`` is an integer, ``env`` ``(nenv,)`` the stable environment ids, ``pixel`` ``(nenv, nray)`` the pixel
    index inside each environment (``cam * H * W + row * W + column``), ``sample``, ``bounce`` and ``block`` integers
    (``block`` one of the ``BLOCK_*`` constants of ``static.py``), ``valid`` ``(nenv, nray)`` booleans. Every value is
    in [0, 2**32); pixels of invalid lanes are ignored. The result is always float32 and identical on every device.
    Raises TypeError for non-integer values or a non-boolean mask and ValueError for wrong shapes or out-of-range
    values.
    """
    *words, valid = _lanes(seed, env, pixel, sample, bounce, block, valid)
    unit = np.stack([_unit(word) for word in philox(*words)], axis=-1)
    unit[~valid] = 0
    return unit
