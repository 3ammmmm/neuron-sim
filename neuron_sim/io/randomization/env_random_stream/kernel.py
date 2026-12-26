"""Philox4x32-10 on trn2, with runtime keys and per-row commit."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('env_random_stream', ('seed', 'env_ids', 'episodes', 'channel', 'counts', 'selected'),
                  ('words', 'unit', 'next_counts'))
_Data = make_data_class(BINDING.reads + BINDING.writes)


def _unsigned(value, shape, dtype, name):
    array = np.asarray(value)
    if array.shape != shape or array.dtype.kind not in 'iu':
        raise ValueError(f'{name} must contain integers of shape {shape}')
    if (array < 0).any() or (array > np.iinfo(dtype).max).any():
        raise ValueError(f'{name} outside {np.dtype(dtype)} range')
    return array.astype(dtype, copy=False)


def bind(seed, env_ids, episodes, channel, counts, *, size=1, selected=None):
    """Pack unsigned inputs as int32 bit patterns; counts are little-endian word pairs."""
    shape = np.shape(env_ids)
    if len(shape) != 1:
        raise ValueError('expected a vector of stable environment IDs')
    if isinstance(size, bool) or not isinstance(size, (int, np.integer)) or size < 0:
        raise ValueError('size must be a nonnegative integer')
    mask = np.ones(shape, bool) if selected is None else np.asarray(selected)
    if mask.shape != shape or mask.dtype != np.bool_:
        raise ValueError('selected must be a boolean environment vector')
    keys = [np.broadcast_to(_unsigned(value, (), np.uint32, name).view(np.int32), shape)
            for value, name in ((seed, 'seed'), (channel, 'channel'))]
    ids = _unsigned(env_ids, shape, np.uint32, 'env_ids').view(np.int32)
    rounds = _unsigned(episodes, shape, np.uint32, 'episodes').view(np.int32)
    pairs = np.ascontiguousarray(_unsigned(counts, shape, np.uint64, 'counts')).view(np.int32).reshape(-1, 2)
    return _Data(shape[0], np.float32, keys[0], ids, rounds, keys[1], pairs, mask,
                 np.empty((*shape, size), np.int32), np.empty((*shape, size), np.float32), pairs.copy())


def unpack(data):
    return data.words.view(np.uint32), data.unit, data.next_counts.view(np.uint64).reshape(-1)


def emit(cx, size):
    """Emit one vector of consecutive addresses per lane; only the count update is masked."""
    fields = cx.fields
    temps = []

    def temp(width):
        tile = cx.temp(width, 1, nl.int32)
        temps.append(tile)
        return tile

    def release_except(*keep):
        for tile in temps:
            if tile not in keep:
                cx.release(tile)
        temps[:] = [tile for tile in temps if tile in keep]

    def op(name, left, right, dst=None):
        if dst is None:
            dst = temp(left.shape[0])
        rhs = right.ref() if isinstance(right, _conv.Tile) else right
        cx.ops.append((name, dst.ref(), left.ref(), rhs))
        cx.instructions['GpSimd' if name in ('mul', 'add') else 'Vector'] += 1
        return dst

    def expand(tile):
        return op('repeat', tile, size, temp(size))

    def advance(low, high, delta):
        carry16 = op('shr', op('add', op('and', low, 65535), delta), 16)
        carry32 = op('shr', op('add', op('shr', low, 16), carry16), 16)
        return op('add', low, delta), op('add', high, carry32)

    def product(word, multiplier):
        """Split a 32x32 product via two bounded cross sums, each below 2**32."""
        lower, upper = op('and', word, 65535), op('shr', word, 16)
        minor, major = multiplier & 65535, multiplier >> 16
        cross = op('add', op('mul', upper, minor), op('shr', op('mul', lower, minor), 16))
        other = op('add', op('mul', lower, major), op('and', cross, 65535))
        high = op('add', op('add', op('mul', upper, major), op('shr', cross, 16)), op('shr', other, 16))
        return high, op('mul', word, multiplier - 2**32)

    low, high = (fields['counts'].rows(index, 1) for index in range(2))
    delta = op('mul', fields['selected'], size)
    for index, part in enumerate(advance(low, high, delta)):
        op('or', part, 0, fields['next_counts'].rows(index, 1))
    release_except()
    offsets = temp(size)
    for index in range(size):
        op('fill', offsets, index, offsets.rows(index, 1))
    low, high = advance(expand(low), expand(high), offsets)
    identity, episode, seed, channel = (expand(fields[name]) for name in ('env_ids', 'episodes', 'seed', 'channel'))
    release_except(low, high, identity, episode, seed, channel)
    for _ in range(9):
        first_hi, first_lo = product(low, 0xD2511F53)
        second_hi, second_lo = product(identity, 0xCD9E8D57)
        low, high = op('xor', op('xor', second_hi, high), seed), second_lo
        identity, episode = op('xor', op('xor', first_hi, episode), channel), first_lo
        seed = op('add', seed, 0x9E3779B9 - 2**32)
        channel = op('add', channel, 0xBB67AE85 - 2**32)
        release_except(low, high, identity, episode, seed, channel)
    last_hi, _ = product(identity, 0xCD9E8D57)
    words = op('xor', op('xor', last_hi, high), seed, fields['words'])
    op('scale', op('shr', words, 8), 2**-24, fields['unit'])
    release_except()


def execute_ops(slots, ops):
    for name, dest, source, right in ops:
        dst = slots[dest[0]][:, :, dest[1]:dest[2]]
        left = slots[source[0]][:, :, source[1]:source[2]]
        if name == 'fill':
            nisa.memset(dst=dst, value=right, engine=nisa.vector_engine)
        elif name == 'xor' or (name == 'add' and isinstance(right, tuple)):
            rhs = slots[right[0]][:, :, right[1]:right[2]]
            if name == 'xor':
                nisa.tensor_tensor(dst=dst, data1=left, data2=rhs, op=nl.bitwise_xor, engine=nisa.vector_engine)
            else:
                nisa.tensor_tensor(dst=dst, data1=left, data2=rhs, op=nl.add, engine=nisa.engine.gpsimd)
        elif name == 'mul' or name == 'add':
            func = nl.multiply if name == 'mul' else nl.add
            nisa.tensor_scalar(dst=dst, data=left, op0=func, operand0=right, engine=nisa.engine.gpsimd)
        elif name == 'shr':
            nisa.tensor_scalar(dst=dst.view(nl.uint32), data=left.view(nl.uint32), op0=nl.right_shift,
                               operand0=right, engine=nisa.vector_engine)
        elif name == 'repeat':
            nisa.tensor_scalar(dst=dst, data=left.broadcast(2, right), op0=nl.bitwise_or, operand0=0,
                               engine=nisa.vector_engine)
        else:
            func = {'scale': nl.multiply, 'and': nl.bitwise_and, 'or': nl.bitwise_or}[name]
            nisa.tensor_scalar(dst=dst, data=left, op0=func, operand0=right, engine=nisa.vector_engine)


def build(m=None, G=1, *, size=1):
    if m is not None:
        return m.cache((__name__, G, size), lambda: build(G=G, size=size))
    if type(size) is not int or size < 1:
        raise ValueError('a physical stream requires a positive size')
    cx = _conv.Context(G)
    for name, width in zip(BINDING.reads + BINDING.writes, (1, 1, 1, 1, 2, 1, size, size, 2), strict=True):
        cx.fields[name] = cx.temp(width, 1, nl.float32 if name == 'unit' else nl.int32)
    emit(cx, size)
    shapes = tuple(shape[:3] for shape in cx.shapes)
    dtypes, ops = tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = 9

    @nki.jit
    def kernel(seed, env_ids, episodes, channel, counts, selected):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (seed, env_ids, episodes, channel, counts, selected)
        for index in range(6):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        execute_ops(slots, ops)
        outputs = []
        for index in range(6, 9):
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            outputs.append(result)
        return tuple(outputs)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:6], (np.int32,) * 6)


def env_random_stream(seed, env_ids, episodes, channel, counts, *, size=1, selected=None, dtype=np.float32):
    """Simulate the environment stream in float32 without advancing unselected rows."""
    if dtype != np.float32:
        raise TypeError('kernel simulation requires float32')
    data = bind(seed, env_ids, episodes, channel, counts, size=size, selected=selected)
    if size and data.nenv:
        data = build(size=int(size)).simulate(data)
    return unpack(data)
