"""Runtime thermal excursion tracking and current derating for drive arrays."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding

_HISTORY = ('initialized', 'temperature', 'trend', 'turning_point', 'reversals', 'damage')
_ROWS = ('selected', 'reset', 'preserve_history')
_INTEGER = (*_ROWS, 'enabled', 'initialized', 'trend', 'reversals', 'reversal')
BINDING = Binding('drive_thermal_cycles', ('sample', 'damage_curve', 'current_curve', *_HISTORY, 'enabled', *_ROWS),
                  ('reversal', 'temperature_range', 'increment', 'current_ratio', *_HISTORY))


def pack(temperature, damage_curve, current_curve, previous=None, *, selected=True, enabled=True,
         reset=False, preserve_history=True):
    """Broadcast valid reference inputs for Kernel.batches; split counts without float conversion."""
    sample = np.asarray(temperature)
    nenv, drives = sample.shape
    if sample.dtype != np.float32:
        raise TypeError('expected float32 temperature')
    fields = SimpleNamespace(nenv=nenv, sample=sample, enabled=np.broadcast_to(enabled, sample.shape))
    for name, mask in zip(_ROWS, (selected, reset, preserve_history), strict=True):
        setattr(fields, name, np.broadcast_to(mask, (nenv,)))
    for name, curve in [('damage_curve', damage_curve), ('current_curve', current_curve)]:
        setattr(fields, name, np.broadcast_to(curve, (nenv, len(curve), 2)))
    for name in _HISTORY:
        if previous is None:
            value = np.zeros(sample.shape, np.int64 if name == 'reversals' else np.float32)
        else:
            value = getattr(previous, name)
        if name == 'reversals':
            value = np.ascontiguousarray(value, '<i8').view('<u2').reshape(nenv, drives, 4)
        setattr(fields, name, value)
    return fields


def unpack(batches, nenv):
    """Restore the ten logical outputs, including the signed int64 count."""
    result = {}
    for name, parts in zip(BINDING.writes, zip(*batches, strict=True), strict=True):
        values = np.concatenate(parts).reshape(-1, *parts[0].shape[2:])[:nenv]
        if name == 'reversals':
            values = values.astype('<u2').view('<i8')
        dtype = {'trend': np.int8, 'initialized': bool, 'reversal': bool}.get(name, values.dtype)
        result[name] = values[..., 0].astype(dtype, copy=False)
    return result


def _lookup(cx, value, curve, ones):
    def knot(index):
        row = curve.rows(index, 1)
        return [cx.binary('mul_rows', ones, row.cols(column)) for column in range(2)]

    left, base = knot(0)
    right, limit = knot(1)
    for index in range(2, curve.shape[0]):
        below = cx.binary('greater', right, value)
        advance = cx.binary('lt', below, 1)
        cx.release(below)
        next_x, next_y = knot(index)
        for dst, src in ((left, right), (base, limit), (right, next_x), (limit, next_y)):
            cx.issue('copy_if', dst, src, advance)
        for tile in (advance, next_x, next_y):
            cx.release(tile)
    inside = cx.binary('greater', right, value)
    cx.issue('sub', right, right, left)
    inverse = emit_recip(cx, right)
    cx.release(right)
    cx.issue('sub', left, value, left)
    cx.issue('mul', left, left, inverse)
    cx.release(inverse)
    delta = cx.binary('sub', limit, base)
    cx.issue('mul', left, left, delta)
    cx.issue('add', left, left, base)
    cx.issue('copy_if', limit, left, inside)
    for tile in (inside, base, left, delta):
        cx.release(tile)
    return limit


def _count(cx, previous, reversal, clear, zero):
    count = cx.temp(*previous.shape, nl.int32)
    carry = reversal
    for column in range(4):
        digit = cx.binary('add', previous.cols(column), carry)
        if column:
            cx.release(carry)
        carry = cx.binary('ge', digit, 65536)
        wrap = cx.binary('scale', carry, 65536)
        cx.issue('sub', digit, digit, wrap)
        cx.release(wrap)
        cx.issue('copy_if', digit, zero, clear)
        cx.issue('copy', count.cols(column), digit)
        cx.release(digit)
    cx.release(carry)
    return count


def emit(cx, fields):
    last = fields['temperature']
    ones = cx.temp(*last.shape)
    cx.issue('fill', ones, ones, 1.)
    active = cx.binary('mul_rows', fields['enabled'], fields['selected'])
    restart = cx.binary('mul_rows', active, fields['reset'])
    kept = cx.binary('mul_rows', restart, fields['preserve_history'])
    clear = cx.binary('sub', restart, kept)
    cx.release(kept)
    continuing = cx.binary('sub', active, restart)
    cx.release(restart)
    cx.issue('mul', continuing, continuing, fields['initialized'])
    seed = cx.binary('sub', active, continuing)
    current = cx.select(active, fields['sample'], last)
    initialized = cx.select(active, ones, fields['initialized'])
    cx.release(active)
    rising = cx.binary('greater', current, last)
    falling = cx.binary('greater', last, current)
    direction = cx.binary('sub', rising, falling)
    moving = cx.binary('add', rising, falling)
    cx.release(rising)
    cx.release(falling)
    cx.issue('mul', direction, direction, continuing)
    cx.release(continuing)
    product = cx.binary('mul', direction, fields['trend'])
    reversal = cx.binary('lt', product, 0)
    cx.release(product)
    trend = cx.select(moving, direction, fields['trend'])
    cx.issue('copy_if', trend, direction, seed)
    cx.release(moving)
    cx.release(direction)
    point = cx.select(reversal, last, fields['turning_point'])
    cx.issue('copy_if', point, current, seed)
    cx.release(seed)
    distance = cx.binary('sub', last, fields['turning_point'])
    cx.issue('abs', distance, distance)
    span = cx.select(reversal, distance, 0.)
    cx.release(distance)
    increment = _lookup(cx, span, fields['damage_curve'], ones)
    damage = cx.binary('add', fields['damage'], increment)
    hold = cx.binary('lt', reversal, 1)
    cx.issue('copy_if', damage, fields['damage'], hold)
    cx.release(hold)
    zero = cx.temp(*last.shape)
    cx.issue('fill', zero, zero, 0.)
    cx.issue('copy_if', damage, zero, clear)
    count = _count(cx, fields['reversals'], reversal, clear, zero)
    cx.release(zero)
    cx.release(clear)
    ratio = _lookup(cx, damage, fields['current_curve'], ones)
    cx.release(ones)
    return reversal, span, increment, ratio, initialized, current, trend, point, count, damage


def build(m=None, G=1, *, nu=None, damage_knots=3, current_knots=3):
    if m is not None:
        drives = m.nu if nu is None else nu
        return m.cache((__name__, G, drives, damage_knots, current_knots),
                       lambda: build(G=G, nu=drives, damage_knots=damage_knots, current_knots=current_knots))
    if any(type(size) is not int or size < 1 for size in (nu, damage_knots, current_knots)) or min(
            damage_knots, current_knots) < 2:
        raise ValueError('expected positive nu and at least two knots per curve')
    cx = _conv.Context(G)
    sizes = {'damage_curve': (damage_knots, 2), 'current_curve': (current_knots, 2), 'reversals': (nu, 4)}
    for name in BINDING.reads:
        shape = sizes.get(name, (1 if name in _ROWS else nu, 1))
        cx.fields[name] = cx.temp(*shape, nl.int32 if name in _INTEGER else nl.float32)
    outputs = []
    for name, tile in zip(BINDING.writes, emit(cx, cx.fields), strict=True):
        if name in _INTEGER and name != 'reversals':
            integer = cx.temp(*tile.shape, nl.int32)
            cx.issue('copy', integer, tile)
            tile = integer
        outputs.append(tile.slot)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    count = len(BINDING.reads)
    cx.instructions['DMA'] += count + len(outputs)

    @nki.jit
    def kernel(sample, damage_curve, current_curve, initialized, temperature, trend, turning_point, reversals,
               damage, enabled, selected, reset, preserve_history):
        inputs = (sample, damage_curve, current_curve, initialized, temperature, trend, turning_point, reversals,
                  damage, enabled, selected, reset, preserve_history)
        slots = [nl.ndarray(shapes[index], dtype=types[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(count):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        _conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    dtypes = tuple(np.int32 if name in _INTEGER else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:count], dtypes)
