"""One sensor availability frame. Supply random-stream words at the reset-adjusted stream address.

The static model has groups, priority, probability, bounds and recovery.
Physical words are little-endian bytes, counts four little-endian halfwords,
and frame lengths (low halfword, high quotient including bit 32). All limbs
are exactly representable in float32. The input source is the last committed
source, initially the primary. The output reading never overwrites raw data.
"""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('sensor_availability',
                  ('observation', 'words', 'reset', 'phase', 'remaining', 'counts', 'source'),
                  ('reading', 'source', 'valid', 'switched', 'duration', 'phase', 'remaining', 'counts'))
_Data = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))


def bind(model, observation, words, reset, state=None):
    """Pack random-stream uint32 words; pass the previous Kernel.simulate result as state."""
    nenv, channels = observation.shape
    size = len(model.probability)
    if observation.dtype != np.float32 or channels != len(model.groups):
        raise ValueError('expected one float32 observation per channel')
    if words.dtype != np.uint32 or words.shape != (nenv, 2 * size):
        raise ValueError('expected two uint32 stream words per group')
    if reset.dtype != np.bool_ or reset.shape != (nenv,):
        raise ValueError('expected one reset bit per environment')
    packed = np.ascontiguousarray(words, dtype='<u4').view('u1').reshape(nenv, 2 * size, 4)
    if state is not None:
        return state.replace(observation=observation, words=packed, reset=reset)
    shape = (nenv, len(model.priority))
    primary = np.broadcast_to(np.asarray(model.priority, dtype=np.int64)[:, 0], shape)
    return _Data(nenv, np.float32, observation, packed, reset, np.zeros((nenv, size), np.int8),
                 np.zeros((nenv, size, 2), np.int32), np.zeros((nenv, 4), np.uint16), primary,
                 np.empty(shape, np.float32), np.empty(shape, bool), np.empty(shape, bool),
                 np.empty((nenv, size, 2), np.int32))


class _Scratch:
    def __init__(self, cx):
        self.cx = cx
        self.tiles = []

    def op(self, name, left, right=None):
        tile = self.cx.binary(name, left, right)
        self.tiles.append(tile)
        return tile

    def constant(self, value):
        tile = self.cx.temp(1, 1)
        self.cx.issue('fill', tile, tile, float(value))
        self.tiles.append(tile)
        return tile

    def select(self, mask, yes, no):
        tile = self.cx.select(mask, yes, no)
        self.tiles.append(tile)
        return tile

    def release(self):
        for tile in self.tiles:
            self.cx.release(tile)
        self.tiles.clear()


def _div256(work, value):
    """Clear the low byte of an exact nonnegative integer in the mantissa."""
    biased = work.op('offset', value, 8388608.)
    multiple = work.op('mask_bits', biased, 0x7fffff00)
    return work.op('offset', work.op('scale', multiple, 1 / 256), -32768.)


def _length(work, word, low, high):
    """low + high32(word * span), carrying base-256 products before truncation."""
    span = high - low + 1
    if span == 1:
        return work.constant(low % 65536), work.constant(low // 65536)
    carry = work.constant(0)
    digits = []
    for place in range(8):
        total = carry
        for index in range(max(0, place - 4), min(4, place + 1)):
            factor = (span >> (8 * (place - index))) & 255
            if factor:
                total = work.op('add', total, work.op('scale', word.cols(index, 1), float(factor)))
        if place >= 4:
            total = work.op('offset', total, float((low >> (8 * (place - 4))) & 255))
        if place == 7:
            digits.append(total)
        else:
            carry = _div256(work, total)
            if place >= 4:
                digits.append(work.op('sub', total, work.op('scale', carry, 256.)))
    return tuple(work.op('add', digits[pos], work.op('scale', digits[pos + 1], 256.)) for pos in (0, 2))


def _advance(work, inputs, outputs, group, probability, bounds, recovery):
    op = work.op
    reset = inputs['reset']
    phase = work.select(reset, work.constant(0), inputs['phase'].rows(group, 1))
    available = op('lt', phase, 1.)
    trigger = inputs['words'].rows(2 * group, 1)
    bits = trigger.cols(3, 1)
    for index in (2, 1):
        bits = op('add', op('scale', bits, 256.), trigger.cols(index, 1))
    start = op('mul', available, op('lt', bits, float(probability) * 2**24))
    length = _length(work, inputs['words'].rows(2 * group + 1, 1), *map(int, bounds))
    previous = inputs['remaining'].rows(group, 1)
    low, high = previous.cols(0, 1), previous.cols(1, 1)
    borrow = op('lt', low, 1.)
    dec_low = op('add', op('offset', low, -1.), op('scale', borrow, 65536.))
    dec_high = op('sub', high, borrow)
    expired = op('lt', op('add', dec_low, dec_high), 1.)
    next_phase = work.select(expired, work.constant(0), phase)
    if recovery:
        wait = op('mul', expired, op('lt', phase, 2.))
        next_phase = work.select(wait, work.constant(2), next_phase)
        dec_low = work.select(wait, work.constant(recovery % 65536), dec_low)
        dec_high = work.select(wait, work.constant(recovery // 65536), dec_high)
    work.cx.issue('copy', outputs['phase'].rows(group, 1), work.select(available, start, next_phase))
    for index, decrement in enumerate((dec_low, dec_high)):
        duration = op('mul', length[index], start)
        work.cx.issue('copy', outputs['duration'].rows(group, 1).cols(index, 1), duration)
        work.cx.issue('copy', outputs['remaining'].rows(group, 1).cols(index, 1),
                      work.select(available, duration, decrement))


def emit(cx, model, inputs):
    """Read resident frame tiles and return fresh committed tiles."""
    size, width = len(model.probability), len(model.priority)
    outputs = {name: cx.temp(width, 1) for name in ('reading', 'source', 'valid', 'switched')}
    outputs.update(duration=cx.temp(size, 2), phase=cx.temp(size, 1), remaining=cx.temp(size, 2), counts=cx.temp(1, 4))
    work = _Scratch(cx)
    op = work.op
    carry = work.constant(2 * size)
    for index in range(4):
        before = work.select(inputs['reset'], work.constant(0), inputs['counts'].cols(index, 1))
        total = op('add', before, carry)
        carry = op('ge', total, 65536.)
        cx.issue('copy', outputs['counts'].cols(index, 1), op('sub', total, op('scale', carry, 65536.)))
    work.release()
    for group, probability in enumerate(model.probability):
        _advance(work, inputs, outputs, group, probability, model.bounds[group], int(model.recovery[group]))
        work.release()

    available = cx.binary('lt', outputs['phase'], 1.)
    exponent = cx.binary('mask_bits', inputs['observation'], 0x7f800000)
    finite = cx.binary('le', exponent, 2.**127)
    cx.release(exponent)
    for row, order in enumerate(model.priority):
        reading, source = outputs['reading'].rows(row, 1), outputs['source'].rows(row, 1)
        cx.issue('fill', reading, reading, 0.)
        cx.issue('fill', source, source, -1.)
        for channel in reversed(order):
            channel = int(channel)
            usable = op('mul', available.rows(int(model.groups[channel]), 1), finite.rows(channel, 1))
            cx.issue('copy_if', reading, inputs['observation'].rows(channel, 1), usable)
            cx.issue('copy_if', source, work.constant(channel), usable)
            work.release()
        previous = work.select(inputs['reset'], work.constant(order[0]), inputs['source'].rows(row, 1))
        changed = op('ge', op('abs', op('sub', source, previous)), 1.)
        cx.issue('copy', outputs['switched'].rows(row, 1), changed)
        cx.issue('ge', outputs['valid'].rows(row, 1), source, 0.)
        work.release()
    cx.release(available)
    cx.release(finite)
    return outputs


def build(m, G=1):
    size, width = len(m.probability), len(m.priority)
    cx = _conv.Context(G)
    inputs = dict(observation=cx.temp(len(m.groups), 1), words=cx.temp(2 * size, 4), reset=cx.temp(1, 1),
                  phase=cx.temp(size, 1), remaining=cx.temp(size, 2), counts=cx.temp(1, 4), source=cx.temp(width, 1))
    outputs = emit(cx, m, inputs)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    results = tuple(outputs[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(inputs) + len(results)

    @nki.jit
    def kernel(observation, words, reset, phase, remaining, counts, source):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, field in enumerate((observation, words, reset, phase, remaining, counts, source)):
            nisa.dma_copy(dst=slots[index], src=field)
        _conv.execute_ops(slots, ops)
        result = []
        for index in results:
            output = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            result.append(output)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)])
