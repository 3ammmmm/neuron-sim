"""Philox4x32-10 uniforms per ray as an NKI kernel (devices "simulator" and "trainium").

One lane holds one ray. The six key and counter words arrive as int32 bit patterns of their uint32 values. The
32x32-bit round products are formed exactly from 16-bit halves with integer multiplies and adds on GpSimd, whose
partial sums all stay below 2**32; xor, logical shifts and masks run on Vector. All ten rounds produce the four
words, and each word becomes ``(word >> 8) * 2**-24``, so the float32 uniforms equal the reference bit for bit.
Rays of all environments are flattened into rows and packed 128 lanes by ``G`` per launch; every launch goes
through ``Kernel.simulate_batch``, the simulator or a standalone launch on a NeuronCore. The host only validates,
packs and zeroes invalid lanes.
"""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.render.pathtrace.pathtrace_random.reference import _lanes
from neuron_sim.render.pathtrace.pathtrace_random.static import BINDING, M0, M1, W0, W1
from neuron_sim.runtime import conv

_BUILT = {}
_ROUNDS = 10
_LARGEST_G = 256


def _signed(value):
    """The int32 with the bit pattern of a uint32 immediate."""
    return value - 2**32 if value >= 2**31 else value


def emit(cx):
    """Emit ten Philox rounds over the per-lane words in ``cx.fields`` and write the four uniforms to ``unit``.

    Expects int32 fields ``key0, key1, c0, c1, c2, c3`` of one column and a float32 field ``unit`` of four columns.
    Temporaries are released as soon as a round no longer needs them.
    """
    fields = cx.fields
    temps = []

    def temp():
        tile = cx.temp(1, 1, nl.int32)
        temps.append(tile)
        return tile

    def keep_only(*keep):
        for tile in temps:
            if tile not in keep:
                cx.release(tile)
        temps[:] = [tile for tile in temps if tile in keep]

    def op(name, left, right, dst=None):
        dst = temp() if dst is None else dst
        cx.ops.append((name, dst.ref(), left.ref(), right.ref() if isinstance(right, conv.Tile) else right))
        cx.instructions['GpSimd' if name in ('mul', 'add') else 'Vector'] += 1
        return dst

    def product(word, multiplier):
        """High and low words of ``word * multiplier``; every partial sum stays below 2**32."""
        lower, upper = op('and', word, 0xFFFF), op('shr', word, 16)
        minor, major = multiplier & 0xFFFF, multiplier >> 16
        cross = op('add', op('mul', upper, minor), op('shr', op('mul', lower, minor), 16))
        other = op('add', op('mul', lower, major), op('and', cross, 0xFFFF))
        high = op('add', op('add', op('mul', upper, major), op('shr', cross, 16)), op('shr', other, 16))
        return high, op('mul', word, _signed(multiplier))

    key = [fields['key0'], fields['key1']]
    state = [fields[name] for name in ('c0', 'c1', 'c2', 'c3')]
    for index in range(_ROUNDS):
        if index:
            key = [op('add', key[0], _signed(W0)), op('add', key[1], _signed(W1))]
        first_hi, first_lo = product(state[0], M0)
        second_hi, second_lo = product(state[2], M1)
        state = [op('xor', op('xor', second_hi, state[1]), key[0]), second_lo,
                 op('xor', op('xor', first_hi, state[3]), key[1]), first_lo]
        keep_only(*state, *key)
    for column, word in enumerate(state):
        op('scale', op('shr', word, 8), 2.0**-24, fields['unit'].cols(column))
    keep_only()


def _view(slots, ref):
    """The ``(128, G, cols)`` view of one row of a slot (every tile of this kernel has one row).

    Rank 3, not 4: the int32 multiply and add by an immediate on GpSimd lower to the exact address-arithmetic
    form, which takes at most two free dimensions.
    """
    index, first, end, col, stop = ref
    if end - first != 1:
        raise ValueError(f'pathtrace_random: tiles have one row, got rows {first}:{end}')
    return slots[index][:, :, first, col:stop]


def execute_ops(slots, ops):
    """Run the integer and scaling operations emitted by ``emit`` on SBUF slots."""
    for name, dest, source, right in ops:
        dst, left = _view(slots, dest), _view(slots, source)
        if name == 'xor':
            nisa.tensor_tensor(dst=dst, data1=left, data2=_view(slots, right), op=nl.bitwise_xor,
                               engine=nisa.vector_engine)
        elif name == 'add' and isinstance(right, tuple):
            nisa.tensor_tensor(dst=dst, data1=left, data2=_view(slots, right), op=nl.add, engine=nisa.engine.gpsimd)
        elif name in ('mul', 'add'):
            func = nl.multiply if name == 'mul' else nl.add
            nisa.tensor_scalar(dst=dst, data=left, op0=func, operand0=right, engine=nisa.engine.gpsimd)
        elif name == 'shr':
            nisa.tensor_scalar(dst=dst.view(nl.uint32), data=left.view(nl.uint32), op0=nl.right_shift,
                               operand0=right, engine=nisa.vector_engine)
        elif name in ('and', 'scale'):
            func = nl.bitwise_and if name == 'and' else nl.multiply
            nisa.tensor_scalar(dst=dst, data=left, op0=func, operand0=right, engine=nisa.vector_engine)
        else:
            raise ValueError(f'unknown operation: {name}')


def _build(G):
    cx = conv.Context(G)
    for name in BINDING.reads:
        cx.fields[name] = cx.temp(1, 1, nl.int32)
    cx.fields['unit'] = cx.temp(1, 4, nl.float32)
    emit(cx)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    inputs = len(BINDING.reads)
    output = cx.fields['unit'].slot
    cx.instructions['DMA'] += inputs + 1

    @nki.jit
    def random_kernel(key0, key1, c0, c1, c2, c3):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((key0, key1, c0, c1, c2, c3)):
            nisa.dma_copy(dst=slots[index], src=field)
        execute_ops(slots, ops)
        unit = nl.ndarray(shapes[output], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=unit, src=slots[output])
        return unit

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       random_kernel, shapes[:inputs], (np.int32,) * inputs)


def build(G=1):
    """Build the kernel for ``128 * G`` rays per launch; built once per ``G`` and kept for the process."""
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')
    if G not in _BUILT:
        _BUILT[G] = _build(G)
    return _BUILT[G]


def _group(rows):
    """The smallest power of two ``G`` with ``128 * G >= rows``, at most ``_LARGEST_G``."""
    G = 1
    while 128 * G < rows and G < _LARGEST_G:
        G *= 2
    return G


def random_uniforms(seed, env, pixel, sample, bounce, block, valid):
    """Return four float32 uniforms in [0, 1) per ray, shape ``(nenv, nray, 4)``; zero on invalid lanes.

    Same arguments, checks and result as the reference: ``seed`` an integer, ``env`` ``(nenv,)`` stable environment
    ids, ``pixel`` ``(nenv, nray)`` pixel indices, ``sample``, ``bounce``, ``block`` integers, ``valid``
    ``(nenv, nray)`` booleans, all values in [0, 2**32). Rows are the flattened ``(nenv, nray)`` lanes, launched in
    batches of ``128 * G``; the host zeroes invalid lanes afterwards.
    """
    *words, valid = _lanes(seed, env, pixel, sample, bounce, block, valid)
    nenv, nray = valid.shape
    rows = nenv * nray
    if not rows:
        return np.zeros((nenv, nray, 4), np.float32)
    kernel = build(_group(rows))
    data = SimpleNamespace(nenv=rows, **{name: word.reshape(rows).view(np.int32)
                                         for name, word in zip(BINDING.reads, words, strict=True)})
    batches = []
    for args in kernel.batches(data):
        outputs = kernel.simulate_batch(*args)
        unit = outputs[0] if isinstance(outputs, tuple) else outputs
        batches.append(np.asarray(unit, np.float32).reshape(-1, 4))
    unit = np.concatenate(batches)[:rows].reshape(nenv, nray, 4)
    return np.where(valid[..., None], unit, np.float32(0))
