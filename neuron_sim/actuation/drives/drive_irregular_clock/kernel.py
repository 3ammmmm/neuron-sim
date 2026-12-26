"""Independent SBUF event queue and zero-order-hold activation integrator."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.primitives.prim_trig import emit_exp, emit_sincos
from neuron_sim.types import Binding

_STATE = ('time', 'ctrl', 'act', 'act_dot', 'event_time', 'event_ctrl', 'count')
BINDING = Binding('drive_irregular_clock', (*_STATE, 'timestep', 'reset', 'parameters'), _STATE)


def _issue(cx, name, dst, src, other=None):
    cx.ops.append((name, dst.ref(), src.ref(), other.ref() if other else None))
    cx.instructions['Scalar' if name == 'finite' else 'Vector'] += 1


def _expand(src, dst):
    if src.shape[2] != dst.shape[2]:
        src = src.broadcast(2, dst.shape[2])
    if src.shape[3] != dst.shape[3]:
        src = src.broadcast(3, dst.shape[3])
    return src


def execute_ops(tiles, ops):
    for instruction in ops:
        name, dest, left, right = instruction
        if name in ('expand', 'put', 'match', 'later'):
            dst = _conv._view(tiles, dest)
            src = _expand(_conv._view(tiles, left), dst)
            if name == 'expand':
                nisa.tensor_copy(dst=dst, src=src, engine=nisa.vector_engine)
            elif name == 'put':
                mask = _conv._view(tiles, right).view(nl.uint32)
                nisa.tensor_copy_predicated(dst=dst, src=src, predicate=_expand(mask, dst))
            else:
                index = _expand(_conv._view(tiles, right), dst)
                compare = nl.equal if name == 'match' else nl.greater
                nisa.tensor_tensor(dst=dst, data1=src, data2=index, op=compare, engine=nisa.vector_engine)
        elif name == 'finite':
            nisa.activation(dst=_conv._view(tiles, dest), data=_conv._view(tiles, left), op=nl.is_finite)
        elif name == 'sum_rows':
            src = _conv._view(tiles, left).permute((0, 1, 3, 2))
            nisa.tensor_reduce(dst=_conv._view(tiles, dest), data=src, axis=(3,), op=nl.add, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(tiles, (instruction,))


def _resident(cx):
    return set(range(len(cx.shapes))) - cx.free


def _release(cx, borrowed, *exports):
    for slot in _resident(cx) - borrowed - {tile.slot for tile in exports}:
        rows, width = cx.shapes[slot][2:]
        cx.release(_conv.Tile(slot, 0, rows, 0, width))


def _timeline(cx, time, end, command, times, commands, count):
    """Stable rank minus consumed count addresses [-capacity, capacity)."""
    capacity, width = commands.shape
    indices = cx.temp(2 * capacity, 1, nl.int32)
    boundaries = cx.temp(2 * capacity, 1)
    targets = cx.temp(2 * capacity, width)
    for index in range(2 * capacity):
        slot = indices.rows(index, 1)
        cx.issue('fill', slot, slot, index - capacity)
    for tile, initial in ((boundaries, time), (targets, command)):
        cx.issue('fill', tile, tile, 0.)
        _issue(cx, 'expand', tile.rows(0, capacity), initial)

    ranks = cx.temp(capacity, 1, nl.int32)
    cx.issue('copy', ranks, indices.rows(capacity, capacity))
    remaining = cx.temp(1, 1, nl.int32)
    cx.issue('fill', remaining, remaining, 0)
    eligible = cx.temp(capacity, 1, nl.int32)
    flag = cx.temp(1, 1, nl.int32)
    inversions = cx.temp(capacity, 1, nl.int32)
    key = cx.temp(1, 1)
    finite = cx.temp(capacity, 1)
    _issue(cx, 'finite', finite, times)
    bad = cx.temp(1, 1, nl.int32)
    cx.issue('fill', bad, bad, 0)
    for index in range(capacity):
        stamp = times.rows(index, 1)
        valid = eligible.rows(index, 1)
        cx.issue('ge', valid, count, index + 1)
        cx.issue('lt', flag, finite.rows(index, 1), 1.)
        cx.issue('mul', flag, flag, valid)
        cx.issue('add', bad, bad, flag)
        cx.issue('greater', flag, stamp, end)
        cx.issue('mul', flag, flag, valid)
        cx.issue('add', remaining, remaining, flag)
        if index:
            cx.issue('fill', key, key, float('inf'))
            cx.issue('copy_if', key, stamp, valid)
            swaps = inversions.rows(0, index)
            _issue(cx, 'later', swaps, times.rows(0, index), key)
            prior, current = ranks.rows(0, index), ranks.rows(index, 1)
            cx.issue('add', prior, prior, swaps)
            _issue(cx, 'sum_rows', flag, swaps)
            cx.issue('sub', current, current, flag)
        cx.issue('greater', flag, time, stamp)
        cx.issue('sub', valid, valid, flag)
        cx.issue('ge', valid, valid, 1)
    consumed = cx.temp(1, 1, nl.int32)
    cx.issue('sub', consumed, count, remaining)
    match = cx.temp(2 * capacity, 1, nl.int32)
    for index in range(capacity):
        rank = ranks.rows(index, 1)
        cx.issue('sub', rank, rank, consumed)
        cx.issue('fill', flag, flag, capacity)
        cx.issue('copy_if', flag, rank, eligible.rows(index, 1))
        _issue(cx, 'match', match, indices, flag)
        _issue(cx, 'put', boundaries, times.rows(index, 1), match)
        _issue(cx, 'put', targets, commands.rows(index, 1), match)
    cx.issue('fill', flag, flag, -1)
    cx.issue('copy_if', remaining, flag, bad)
    for tile in (indices, ranks, flag, consumed, eligible, match, inversions, key, finite, bad):
        cx.release(tile)
    duration = cx.temp(capacity + 1, width)
    cursor = time
    for index in range(capacity + 1):
        boundary = boundaries.rows(index, 1) if index < capacity else end
        delta = cx.binary('sub', boundary, cursor)
        _issue(cx, 'expand', duration.rows(index, 1), delta)
        cx.release(delta)
        cursor = boundary
    return duration, boundaries, targets, remaining


def _decay(cx, value, *, minus_one=False):
    """Use expm1(x/2) on [-2, 0] to avoid cancellation and repeated LUT error."""
    result = emit_exp(cx, value)
    small = cx.binary('ge', value, -2.)
    half = cx.select(small, value, 0.)
    cx.issue('scale', half, half, 0.5)
    series = cx.binary('fill', value, 1. / 39916800)
    for divisor in (3628800, 362880, 40320, 5040, 720, 120, 24, 6, 2, 1):
        cx.issue('mul', series, series, half)
        cx.issue('offset', series, series, 1. / divisor)
    cx.issue('mul', series, series, half)
    if minus_one:
        cx.issue('offset', result, result, -1.)
        cx.issue('offset', half, series, 2.)
        cx.issue('mul', series, series, half)
    else:
        cx.issue('offset', series, series, 1.)
        cx.issue('mul', series, series, series)
    cx.issue('copy_if', result, series, small)
    cx.release(half)
    cx.release(small)
    cx.release(series)
    return result


def _transition(cx, duration, params):
    """Compute all interval transition matrices together on the free axes."""
    borrowed = _resident(cx)
    op = cx.binary
    omega, damping = params.rows(0, 1), params.rows(1, 1)
    decay = op('mul', damping, omega)
    discriminant = op('mul', damping, damping)
    cx.issue('offset', discriminant, discriminant, -1.)
    magnitude = op('abs', discriminant)
    critical = op('le', magnitude, 0.)
    safe = cx.select(op('le', critical, 0.), magnitude, 1.)
    root = op('mul', safe, emit_rsqrt(cx, safe))
    freq = op('mul', omega, root)
    gap = op('scale', freq, 2.)
    angle = op('mul_rows', duration, freq)
    sine, cosine = emit_sincos(cx, angle)
    envelope = _decay(cx, op('mul_rows', duration, op('neg', decay)))
    cx.issue('mul', cosine, cosine, envelope)
    cx.issue('mul', sine, sine, envelope)
    cx.issue('mul_rows', sine, sine, emit_recip(cx, freq))
    _issue(cx, 'put', cosine, envelope, critical)
    _issue(cx, 'put', sine, op('mul', duration, envelope), critical)

    over = op('greater', damping, op('fill', damping, 1.))
    slow = op('mul_rows', duration, op('neg', omega))
    cx.issue('mul_rows', slow, slow, emit_recip(cx, op('add', damping, root)))
    slow = _decay(cx, slow)
    difference = _decay(cx, op('mul_rows', duration, op('neg', gap)), minus_one=True)
    cx.issue('mul', difference, difference, slow)
    _issue(cx, 'put', cosine, op('add', slow, op('scale', difference, 0.5)), over)
    _issue(cx, 'put', sine, op('mul_rows', difference, emit_recip(cx, op('neg', gap))), over)
    shift = op('mul_rows', sine, decay)
    matrix = (op('add', cosine, shift), sine, op('mul_rows', sine, op('neg', op('mul', omega, omega))),
              op('sub', cosine, shift))
    _release(cx, borrowed, *matrix)
    return matrix


def emit(cx, time, ctrl, act, act_dot, event_time, event_ctrl, count, timestep, reset, parameters):
    """Consume resident state, returning seven fresh output tiles."""
    borrowed = _resident(cx)
    op = cx.binary
    capacity, width = event_ctrl.shape
    first = parameters.shape[0] == 1
    end = op('add', time, timestep)
    keep = cx.temp(1, 1, nl.int32)
    cx.issue('lt', keep, reset, 1)
    valid = cx.temp(1, 1, nl.int32)
    cx.issue('mul', valid, count, keep)
    command, position, velocity = (op('fill', ctrl, 0.) for _ in range(3))
    _issue(cx, 'put', command, ctrl, keep)
    _issue(cx, 'put', position, act, keep)
    if not first:
        _issue(cx, 'put', velocity, act_dot, keep)
    stop = cx.select(keep, end, time)
    duration, times, targets, remaining = _timeline(cx, time, stop, command, event_time, event_ctrl, valid)
    if first:
        factor = _decay(cx, op('mul_rows', duration, op('neg', emit_recip(cx, parameters))), minus_one=True)
    else:
        matrix = _transition(cx, duration, parameters)
    zero = op('fill', ctrl, 0.)
    history = _resident(cx)
    for index in range(capacity + 1):
        active = op('greater', duration.rows(index, 1), zero)
        offset = op('sub', position, command)
        if first:
            updated = op('add', position, op('mul', offset, factor.rows(index, 1)))
        else:
            pp, pv, vp, vv = (tile.rows(index, 1) for tile in matrix)
            updated = op('add', op('add', command, op('mul', pp, offset)), op('mul', pv, velocity))
            speed = op('add', op('mul', vp, offset), op('mul', vv, velocity))
            cx.issue('copy_if', velocity, speed, active)
        cx.issue('copy_if', position, updated, active)
        if index < capacity:
            cx.issue('copy', command, targets.rows(index, 1))
        _release(cx, history)
    queued_time, queued_ctrl = cx.temp(capacity, 1), cx.temp(capacity, width)
    cx.issue('copy', queued_time, times.rows(capacity, capacity))
    cx.issue('copy', queued_ctrl, targets.rows(capacity, capacity))
    outputs = end, command, position, velocity, queued_time, queued_ctrl, remaining
    _release(cx, borrowed, *outputs)
    return outputs


def build(nu, capacity, *, order=1, G=1):
    """Build a standalone fixed-capacity clock; empty queues use one inactive slot."""
    if order not in (1, 2) or capacity < 0 or nu < 1:
        raise ValueError('invalid clock dimensions')
    capacity = max(1, capacity)
    cx = _conv.Context(G)
    sizes = ((1, 1), (1, nu), (1, nu), (1, nu), (capacity, 1), (capacity, nu), (1, 1), (1, 1), (1, 1), (order, nu))
    inputs = [cx.temp(*size, nl.int32 if name in ('count', 'reset') else nl.float32)
              for size, name in zip(sizes, BINDING.reads, strict=True)]
    targets = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(time, ctrl, act, act_dot, event_time, event_ctrl, count, timestep, reset, parameters):
        tiles = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        sources = (time, ctrl, act, act_dot, event_time, event_ctrl, count, timestep, reset, parameters)
        for index, source in enumerate(sources):
            nisa.dma_copy(dst=tiles[index], src=source)
        execute_ops(tiles, ops)
        outputs = []
        for target in targets:
            output = nl.ndarray(shapes[target], types[target], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=tiles[target])
            outputs.append(output)
        return tuple(outputs)

    cx.instructions['DMA'] = len(inputs) + len(targets)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], tuple(np.dtype(types[tile.slot]) for tile in inputs))


def run(state, timestep, *, tau=None, omega=None, damping=None, reset=False, G=1, launch=None):
    """Batch raw state ports without inspecting or partitioning the event timeline."""
    if state.act.ndim != 2 or state.event_time.ndim != 2:
        raise ValueError('expected batched activations and event times')
    nenv, nu = state.act.shape
    capacity = state.event_time.shape[1]
    if (state.time.shape != (nenv,) or state.count.shape != (nenv,) or state.event_time.shape[0] != nenv
            or state.ctrl.shape != state.act.shape or state.act_dot.shape != state.act.shape
            or state.event_ctrl.shape != (nenv, capacity, nu)):
        raise ValueError('invalid clock state shape')
    if tau is not None and (omega is not None or damping is not None):
        raise ValueError('choose only one activation model')
    params = (tau,) if tau is not None else (omega, damping)
    if any(param is None or param.shape != (nu,) or param.dtype != np.float32 or not np.isfinite(param).all()
           for param in params) or (params[0] <= 0).any() or (damping is not None and (damping < 0).any()):
        raise ValueError('invalid response parameters')
    if any(field.dtype != np.float32 for field in state[:-1]):
        raise ValueError('expected float32 state')
    if state.count.dtype.kind not in 'iu' or ((state.count < 0) | (state.count > capacity)).any():
        raise ValueError('invalid event count')
    dt = np.broadcast_to(np.asarray(timestep, np.float32), (nenv,))
    reset = np.broadcast_to(reset, (nenv,))
    if reset.dtype != np.bool_ or (dt < 0).any() or not np.isfinite(dt).all():
        raise ValueError('invalid timestep or reset')
    parameters = np.broadcast_to(np.stack(params), (nenv, len(params), nu))
    kernel = build(nu, capacity, order=len(params), G=G)
    result = type(state)(*(np.empty_like(field) for field in state))
    size = 128 * G
    for start in range(0, nenv, size):
        length = min(size, nenv - start)
        lanes = np.zeros(size, np.int64)
        lanes[:length] = np.arange(start, start + length)
        args = tuple(np.ascontiguousarray(field[lanes], dtype).reshape(shape) if field.size else np.zeros(shape, dtype)
                     for field, dtype, shape in zip((*state, dt, reset, parameters), kernel.dtypes, kernel.shapes,
                                                    strict=True))
        outputs = kernel.simulate_batch(*args) if launch is None else launch(kernel, *args)
        if not np.isfinite(outputs[0]).all():
            raise ValueError('invalid clock or timestep')
        if (outputs[-1] < 0).any():
            raise ValueError('nonfinite event time')
        for field, output in zip(result, outputs, strict=True):
            if field.size:
                field[start:start + length] = output.reshape(size, *field.shape[1:])[:length]
    return result
