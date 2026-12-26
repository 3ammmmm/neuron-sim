"""Runtime bidirectional load ratings and per-episode DOF and joint histories."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding, make_data_class

_METRICS = ('utilization', 'excess', 'duration', 'peak', 'peak_time')
_MASKS = ('valid', 'selected', 'reset')
_STATE = ('time',) + tuple(f'{level}_{metric}' for level in ('dof', 'joint') for metric in _METRICS)
BINDING = Binding('joint_load_envelope', ('load', 'positive', 'negative', 'valid', 'dt', 'selected', 'reset') + _STATE,
                  _STATE)
_Data = make_data_class(BINDING.reads)


def _starts(nv, jnt_dofadr):
    starts = np.asarray(jnt_dofadr)
    if starts.ndim != 1 or (starts.size and starts.dtype.kind not in 'iu'):
        raise ValueError('expected integer joint offsets')
    if bool(nv) != bool(starts.size) or (nv and (starts[0] != 0 or starts[-1] >= nv
                                               or (starts[1:] <= starts[:-1]).any())):
        raise ValueError('joint offsets must partition the load columns')
    return tuple(map(int, starts))


def bind(load, positive, negative, jnt_dofadr, dt, *, valid=True, selected=True, reset_ids=(), state=None):
    """Pack one sample. Pass the previous Data as state; unselected rows ignore even reset."""
    if load.ndim != 2 or load.dtype != np.float32:
        raise ValueError('expected float32 load matrix')
    nenv, nv = load.shape
    njnt = len(_starts(nv, jnt_dofadr))
    for rating in (positive, negative):
        if rating.shape != (nv,) or rating.dtype != np.float32 or not np.isfinite(rating).all() or (rating < 0).any():
            raise ValueError('expected finite nonnegative float32 ratings')
    selected = np.broadcast_to(selected, (nenv,))
    valid = np.broadcast_to(valid, load.shape)
    if selected.dtype != np.bool_ or valid.dtype != np.bool_ or not np.isfinite(load[valid]).all():
        raise ValueError('expected boolean masks and finite valid loads')
    dt = np.broadcast_to(np.asarray(dt, np.float32), (nenv,))
    if not np.isfinite(dt).all() or (dt <= 0).any():
        raise ValueError('expected positive finite dt')
    ids = np.asarray(reset_ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu'):
        raise ValueError('expected integer reset_ids')
    if (ids < 0).any() or (ids >= nenv).any():
        raise IndexError('reset_ids outside batch')
    reset = np.zeros(nenv, bool)
    if ids.size:
        reset[ids] = True
    history = {}
    for name in _STATE:
        shape = (nenv,) if name == 'time' else (nenv, nv if name.startswith('dof_') else njnt)
        value = np.zeros(shape, np.float32) if state is None else getattr(state, name)
        if value.shape != shape or value.dtype != np.float32:
            raise ValueError('incompatible load history')
        history[name] = value
    return _Data(nenv, np.float32, load, np.broadcast_to(positive, load.shape), np.broadcast_to(negative, load.shape),
                 valid, dt, selected, reset, **history)


def _expand(cx, column, width):
    result = cx.temp(1, width)
    cx.issue('copy', result.cols(0), column)
    filled = 1
    while filled < width:
        count = min(filled, width - filled)
        cx.issue('copy', result.cols(filled, count), result.cols(0, count))
        filled += count
    return result


def _advance(cx, level, utilization, excess):
    fields = cx.fields
    current, amount, duration, peak, stamp = (fields[f'{level}_{metric}'] for metric in _METRICS)
    width = utilization.shape[1]
    selected, reset, dt, time = (_expand(cx, fields[name], width) for name in ('selected', 'reset', 'dt', 'time'))
    cx.issue('mul', reset, reset, selected)
    zero = cx.binary('fill', peak, 0.)
    for history in (duration, peak, stamp):
        cx.issue('copy_if', history, zero, reset)
    cx.release(reset)
    cx.issue('copy_if', current, utilization, selected)
    cx.issue('copy_if', amount, excess, selected)
    higher = cx.binary('greater', utilization, peak)
    cx.issue('mul', higher, higher, selected)
    cx.issue('copy_if', peak, utilization, higher)
    cx.issue('copy_if', stamp, time, higher)
    cx.release(higher)
    cx.release(time)
    cx.issue('add', dt, dt, duration)
    idle = cx.binary('le', excess, 0.)
    cx.issue('copy_if', dt, zero, idle)
    cx.issue('copy_if', duration, dt, selected)
    for tile in (idle, zero, dt, selected):
        cx.release(tile)


def _maxima(cx, values, starts):
    negative = cx.binary('neg', values)
    result = cx.temp(1, len(starts))
    for index, (start, end) in enumerate(zip(starts, starts[1:] + (values.shape[1],), strict=True)):
        cx.issue('min_cols', result.cols(index), negative.cols(start, end - start))
    cx.release(negative)
    cx.issue('neg', result, result)
    return result


def emit(cx, starts):
    fields = cx.fields
    clock = fields['time']
    next_time = cx.binary('add', clock, fields['dt'])
    cx.issue('copy_if', next_time, fields['dt'], fields['reset'])
    cx.issue('copy_if', clock, next_time, fields['selected'])
    cx.release(next_time)
    if not starts:
        return
    load = cx.select(fields['valid'], fields['load'], 0.)
    reverse = cx.binary('lt', load, 0.)
    rating = cx.select(reverse, fields['negative'], fields['positive'])
    cx.release(reverse)
    magnitude = cx.binary('abs', load)
    cx.release(load)
    disabled = cx.binary('le', rating, 0.)
    zero = cx.binary('fill', rating, 0.)
    one = cx.binary('fill', rating, 1.)
    cx.issue('copy_if', magnitude, zero, disabled)
    cx.issue('copy_if', rating, one, disabled)
    cx.release(one)
    cx.release(disabled)
    utilization = emit_div(cx, magnitude, rating, seed=lambda ctx, tile: ctx.binary('recip_exact', tile), steps=0)
    excess = cx.binary('sub', magnitude, rating)
    cx.release(magnitude)
    cx.release(rating)
    below = cx.binary('le', excess, 0.)
    cx.issue('copy_if', excess, zero, below)
    cx.release(below)
    cx.release(zero)
    _advance(cx, 'dof', utilization, excess)
    joint_util = _maxima(cx, utilization, starts)
    joint_excess = _maxima(cx, excess, starts)
    cx.release(utilization)
    cx.release(excess)
    _advance(cx, 'joint', joint_util, joint_excess)
    cx.release(joint_util)
    cx.release(joint_excess)


def build(m, G=1) -> _conv.Kernel:
    """Specialize only the model's nv and jnt_dofadr, or a (nv, offsets) pair."""
    if not isinstance(m, tuple):
        return m.cache((__name__, G), lambda: build((m.nv, m.jnt_dofadr), G))
    nv, offsets = m
    starts = _starts(nv, offsets)
    cx = _conv.Context(G)
    reads = BINDING.reads if nv else ('dt', 'selected', 'reset', 'time')
    writes = _STATE if nv else ('time',)
    for name in reads:
        width = 1 if name in ('dt', 'selected', 'reset', 'time') else len(starts) if name.startswith('joint_') else nv
        cx.fields[name] = cx.temp(1, width, nl.int32 if name in _MASKS else nl.float32)
    emit(cx, starts)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in writes)
    cx.instructions['DMA'] = len(reads) + len(writes)

    def launch(inputs):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(len(inputs)):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        _conv.execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm) for index in outputs]
        for index in range(len(outputs)):
            nisa.dma_copy(dst=result[index], src=slots[outputs[index]])
        return tuple(result)

    @nki.jit
    def kernel(load, positive, negative, valid, dt, selected, reset, time, dof_util, dof_excess, dof_duration,
               dof_peak, dof_stamp, joint_util, joint_excess, joint_duration, joint_peak, joint_stamp):
        return launch((load, positive, negative, valid, dt, selected, reset, time, dof_util, dof_excess, dof_duration,
                       dof_peak, dof_stamp, joint_util, joint_excess, joint_duration, joint_peak, joint_stamp))

    @nki.jit
    def clock_only(dt, selected, reset, time):
        return launch((dt, selected, reset, time))

    types = tuple(np.int32 if name in _MASKS else np.float32 for name in reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel if nv else clock_only, shapes[:len(reads)], types, reads, writes)
