"""One six-axis IMU interval with externally supplied samples and history."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding, make_data_class

_MASKS = ('paused', 'valid', 'reset')
BINDING = Binding('imu_noise_process',
                  ('ideal', 'bias', 'white_sample', 'walk_sample', 'dt', 'density', 'walk_scale', 'mixing', *_MASKS),
                  ('reading', 'bias', 'white_consumed', 'walk_consumed'))
_Data = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))


def bind(ideal, bias, white_sample, walk_sample, dt, density, walk_scale, mixing, *, paused, valid, reset):
    """Validate float32 ports and expose shared calibration as batch views."""
    if ideal.ndim != 2 or ideal.shape[1] != 6:
        raise ValueError('expected ideal[E,6]')
    nenv = len(ideal)
    for mask in (paused, valid, reset):
        if mask.shape != (nenv,) or mask.dtype != bool:
            raise ValueError('expected boolean mask[E]')
    for value, shape, used in ((dt, (nenv,), ...), (mixing, (6, 6), ...), (density, (6,), ...),
                               (walk_scale, (6,), ...), (ideal, ideal.shape, ~paused & valid),
                               (white_sample, ideal.shape, ~paused & valid), (walk_sample, ideal.shape, ~paused),
                               (bias, ideal.shape, ~reset)):
        if value.dtype != np.float32 or value.shape != shape or not np.isfinite(value[used]).all():
            raise ValueError(f'expected float32 {shape}, finite on used rows')
    if (dt < 0).any() or (dt[~paused] == 0).any() or (density < 0).any() or (walk_scale < 0).any():
        raise ValueError('invalid interval or noise strength')
    shared = (np.broadcast_to(value, (nenv, *value.shape)) for value in (density, walk_scale, mixing))
    return _Data(nenv, np.float32, ideal, bias, white_sample, walk_sample, dt, *shared, paused, valid, reset,
                 np.empty_like(ideal), np.empty_like(valid), np.empty_like(valid))


def _noise(cx, sample, consumed, strength, factor):
    mask = cx.temp(1, 6)
    for axis in range(6):
        cx.issue('copy', mask.cols(axis), consumed)
    safe = cx.select(mask, sample, 0.)
    cx.release(mask)
    products = cx.binary('mul_rows', cx.fields['mixing'], safe)
    cx.release(safe)
    noise = cx.temp(6, 1)
    cx.issue('sum_cols', noise, products)
    cx.release(products)
    cx.issue('mul', noise, noise, strength)
    cx.issue('mul_rows', noise, noise, factor)
    return noise


def emit(cx):
    fields = cx.fields
    walk = fields['walk_consumed']
    white = fields['white_consumed']
    zero = cx.temp(1, 1, nl.int32)
    cx.issue('fill', zero, zero, 0)
    cx.issue('fill', walk, walk, 1)
    cx.issue('copy_if', walk, zero, fields['paused'])
    cx.issue('copy', white, fields['valid'])
    cx.issue('copy_if', white, zero, fields['paused'])
    cx.release(zero)

    interval = cx.select(walk, fields['dt'], 1.)
    inverse = emit_rsqrt(cx, interval)
    root = cx.binary('mul', interval, inverse)
    cx.release(interval)
    delta = _noise(cx, fields['walk_sample'], walk, fields['walk_scale'], root)
    cx.release(root)
    history = cx.binary('copy', fields['bias'])
    zeros = cx.binary('fill', history, 0.)
    reset = _conv.gather_static(cx, fields['reset'], (0,) * 6)
    cx.issue('copy_if', history, zeros, reset)
    cx.release(reset)
    cx.release(zeros)
    cx.issue('add', delta, history, delta)
    running = _conv.gather_static(cx, walk, (0,) * 6)
    cx.issue('copy_if', history, delta, running)
    cx.release(running)
    cx.release(delta)
    fields['bias'] = history

    noise = _noise(cx, fields['white_sample'], white, fields['density'], inverse)
    cx.release(inverse)
    visible = _conv.gather_static(cx, white, (0,) * 6)
    reading = cx.select(visible, fields['ideal'], 0.)
    cx.issue('add', reading, reading, history)
    cx.issue('add', reading, reading, noise)
    fields['reading'] = cx.select(visible, reading, 0.)
    for tile in (visible, reading, noise):
        cx.release(tile)


def build(m=None, G=1):
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G))
    cx = _conv.Context(G)
    for name in BINDING.reads:
        if name in _MASKS:
            tile = cx.temp(1, 1, nl.int32)
        elif name == 'mixing':
            tile = cx.temp(6, 6)
        elif name in ('white_sample', 'walk_sample'):
            tile = cx.temp(1, 6)
        else:
            tile = cx.temp(1 if name == 'dt' else 6, 1)
        cx.fields[name] = tile
    for name in ('white_consumed', 'walk_consumed'):
        cx.fields[name] = cx.temp(1, 1, nl.int32)
    emit(cx)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(ideal, bias, white_sample, walk_sample, dt, density, walk_scale, mixing, paused, valid, reset):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (ideal, bias, white_sample, walk_sample, dt, density, walk_scale, mixing, paused, valid, reset)
        for index in range(len(inputs)):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    types = tuple(np.int32 if name in _MASKS else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(types)], input_dtypes=types)
