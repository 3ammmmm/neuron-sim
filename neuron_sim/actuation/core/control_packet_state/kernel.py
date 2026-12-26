"""One packet per environment, with explicit history ports between launches."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    'control_packet_state',
    ('ctrl', 'seq', 'arrival', 'dropped', 'now', 'timeout', 'safe_ctrl', 'last_ctrl', 'last_seq', 'last_arrival',
     'reset'),
    ('ctrl', 'last_ctrl', 'last_seq', 'last_arrival', 'age', 'accepted', 'timed_out'),
)
_Data = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))
_INTEGER = {'seq', 'last_seq', 'dropped', 'reset', 'accepted', 'timed_out'}


class ControlPacketResult(NamedTuple):
    ctrl: np.ndarray
    last_ctrl: np.ndarray
    last_seq: np.ndarray
    last_arrival: np.ndarray
    age: np.ndarray
    accepted: np.ndarray
    timed_out: np.ndarray


def _words(sequence):
    """Little-endian base-65536 digits, each in its own int32 lane."""
    return np.ascontiguousarray(sequence, dtype='<i8').view('<u2').reshape(-1, 4).astype(np.int32)


def bind(ctrl, seq, arrival, dropped, now, timeout, safe_ctrl, last_ctrl, last_seq, last_arrival, *, reset_ids=()):
    if ctrl.ndim != 2 or ctrl.dtype != np.float32:
        raise ValueError('expected a float32 control frame')
    nenv, width = ctrl.shape
    frames = (ctrl, safe_ctrl, last_ctrl)
    if any(frame.shape != ctrl.shape or frame.dtype != ctrl.dtype for frame in frames):
        raise ValueError('control frames must match')
    for values, minimum in ((seq, 0), (last_seq, -1)):
        if values.shape != (nenv,) or values.dtype.kind != 'i' or (values < minimum).any():
            raise ValueError('invalid packet sequence')
    if dropped.shape != (nenv,) or dropped.dtype != np.bool_:
        raise ValueError('expected a boolean drop vector')
    timeout = np.asarray(timeout, np.float32)
    if timeout.ndim == 0 and np.isfinite(timeout) and timeout >= 0:
        timeout = np.broadcast_to(timeout, (nenv,))
    for times in (arrival, now, last_arrival, timeout):
        if times.shape != (nenv,) or times.dtype != ctrl.dtype or not np.isfinite(times).all() or (times < 0).any():
            raise ValueError('expected finite nonnegative float32 times')
    ids = np.asarray(reset_ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu'):
        raise ValueError('expected a vector of reset indices')
    if (ids < 0).any() or (ids >= nenv).any():
        raise IndexError('reset outside batch')
    reset = np.zeros(nenv, bool)
    reset[ids.astype(np.int64)] = True
    if ((now < last_arrival) & (last_seq != -1) & ~reset).any():
        raise ValueError('now precedes the last accepted arrival')
    if not width:
        ctrl, safe_ctrl, last_ctrl = (np.zeros((nenv, 1), np.float32) for _ in frames)
    return _Data(nenv, np.float32, ctrl, _words(seq), arrival, dropped, now, timeout, safe_ctrl, last_ctrl,
                 _words(last_seq), last_arrival, reset, np.empty_like(now), np.empty_like(reset), np.empty_like(reset))


def result(data, width, sequence_dtype):
    sequence = data.last_seq.astype('<u2').view('<i8').reshape(-1).astype(sequence_dtype, copy=False)
    return ControlPacketResult(data.ctrl[:, :width], data.last_ctrl[:, :width], sequence, data.last_arrival,
                               data.age, data.accepted, data.timed_out)


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, source, operand = instruction
        if kind == 'expand':
            dst = _conv._view(slots, dest)
            src = _conv._view(slots, source)
            nisa.tensor_copy(dst=dst, src=src.broadcast(3, operand), engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def emit(cx):
    """Read cx.fields and return the seven committed SBUF tiles in binding order."""
    fields = cx.fields

    def expand(mask, width):
        if width == 1:
            return mask
        expanded = cx.temp(1, width)
        cx.ops.append(('expand', expanded.ref(), mask.ref(), width))
        cx.instructions['Vector'] += 1
        return expanded

    previous = fields['last_seq']
    incoming = fields['seq']
    keep = cx.binary('lt', previous.cols(3), 32768)
    cx.issue('greater', keep, keep, fields['reset'])
    stamp = cx.select(keep, fields['last_arrival'], 0.)

    higher = cx.binary('greater', incoming, previous)
    different = cx.binary('greater', previous, incoming)
    cx.issue('add', different, different, higher)
    newer = cx.binary('copy', higher.cols(0))
    for digit in range(1, 4):
        cx.issue('copy_if', newer, higher.cols(digit), different.cols(digit))
    cx.release(higher)
    cx.release(different)
    eligible = cx.select(keep, newer, 1.)
    cx.release(newer)
    cx.issue('greater', eligible, eligible, fields['dropped'])
    invalid = cx.binary('greater', stamp, fields['arrival'])
    cx.issue('greater', eligible, eligible, invalid)
    cx.issue('greater', invalid, fields['arrival'], fields['now'])
    cx.issue('greater', eligible, eligible, invalid)
    cx.release(invalid)

    sequence = cx.temp(1, 4, nl.int32)
    cx.issue('fill', sequence, sequence, 65535.)
    for mask, source in ((keep, previous), (eligible, incoming)):
        predicate = expand(mask, 4)
        cx.issue('copy_if', sequence, source, predicate)
        cx.release(predicate)
    cx.issue('copy_if', stamp, fields['arrival'], eligible)
    present = cx.binary('lt', sequence.cols(3), 32768)
    age = cx.binary('sub', fields['now'], stamp)
    cx.issue('mul', age, age, present)
    fresh = cx.binary('greater', fields['timeout'], age)
    cx.issue('mul', fresh, fresh, present)
    cx.release(present)
    accepted = cx.temp(1, 1, nl.int32)
    timed_out = cx.temp(1, 1, nl.int32)
    cx.issue('copy', accepted, eligible)
    cx.issue('lt', timed_out, fresh, 1.)

    width = fields['ctrl'].shape[1]
    history = cx.temp(1, width)
    cx.issue('fill', history, history, 0.)
    effective = cx.binary('copy', fields['safe_ctrl'])
    for mask, source, dest in ((keep, fields['last_ctrl'], history), (eligible, fields['ctrl'], history),
                               (fresh, history, effective)):
        predicate = expand(mask, width)
        cx.issue('copy_if', dest, source, predicate)
        if predicate is not mask:
            cx.release(predicate)
        cx.release(mask)
    return effective, history, sequence, stamp, age, accepted, timed_out


def build(m, G=1):
    """Accept a Model or just its static control width for standalone frames."""
    if hasattr(m, 'cache'):
        return m.cache((__name__, G), lambda: build(m.nu, G))
    if m < 0:
        raise ValueError('negative control width')
    cx = _conv.Context(G)
    widths = {'ctrl': max(m, 1), 'last_ctrl': max(m, 1), 'safe_ctrl': max(m, 1), 'seq': 4, 'last_seq': 4}
    for name in BINDING.reads:
        cx.fields[name] = cx.temp(1, widths.get(name, 1), nl.int32 if name in _INTEGER else nl.float32)
    outputs = tuple(tile.slot for tile in emit(cx))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    count = len(BINDING.reads)
    cx.instructions['DMA'] = count + len(outputs)

    @nki.jit
    def packet(ctrl, seq, arrival, dropped, now, timeout, safe_ctrl, last_ctrl, last_seq, last_arrival, reset):
        inputs = (ctrl, seq, arrival, dropped, now, timeout, safe_ctrl, last_ctrl, last_seq, last_arrival, reset)
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(count):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        _execute(slots, ops)
        out = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm) for index in outputs]
        for index in range(len(outputs)):
            nisa.dma_copy(dst=out[index], src=slots[outputs[index]])
        return out[0], out[1], out[2], out[3], out[4], out[5], out[6]

    types = tuple(np.int32 if name in _INTEGER else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        packet, shapes[:count], types)


def control_packet_state(ctrl, seq, arrival, dropped, now, timeout, safe_ctrl, last_ctrl, last_seq, last_arrival,
                         *, reset_ids=()):
    data = bind(ctrl, seq, arrival, dropped, now, timeout, safe_ctrl, last_ctrl, last_seq, last_arrival,
                reset_ids=reset_ids)
    width = ctrl.shape[1]
    dtype = max(seq.dtype, last_seq.dtype, key=lambda item: item.itemsize)
    return result(build(width).simulate(data), width, dtype)
