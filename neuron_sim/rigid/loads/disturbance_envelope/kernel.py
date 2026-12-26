"""Online integration of caller-owned disturbance schedules on NKI."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding, make_data_class


class DisturbanceHistory(NamedTuple):
    user: np.ndarray
    disturbance: np.ndarray


BINDING = Binding('disturbance_envelope',
                  ('xfrc_applied', 'user', 'disturbance', 'reset', 'time', 'dt', 'start', 'stop', 'body_id',
                   'local_pos', 'local_end', 'force', 'torque', 'xpos', 'xquat', 'xipos', 'knots', 'values'),
                  ('xfrc_applied', 'user', 'disturbance', 'active', 'expired'))
Frame = make_data_class((*BINDING.reads, 'active', 'expired'))


def _clip(cx, value, upper):
    positive = cx.binary('ge', value, 0.)
    low = cx.select(positive, value, 0.)
    above = cx.binary('greater', low, upper)
    result = cx.select(above, upper, low)
    _math._release(cx, positive, low, above)
    return result


def _integrate(cx, begin, end, step, overlap, count):
    """Accumulate mean gain and its first phase moment across all slots in parallel."""
    op = cx.binary
    length = op('sub', end, begin)
    duration = cx.select(overlap, length, 1.)
    inverse = emit_recip(cx, duration)
    rate = emit_recip(cx, step)
    left = begin
    low = _clip(cx, left, step)
    gain = op('fill', begin, 0.)
    moment = op('fill', begin, 0.)
    if not count:
        high = _clip(cx, end, step)
        width = op('sub', high, low)
        cx.issue('mul', gain, width, rate)
        offset = op('sub', low, begin)
        cx.issue('scale', width, width, .5)
        cx.issue('add', offset, offset, width)
        cx.issue('mul', moment, gain, offset)
        cx.issue('mul', moment, moment, inverse)
        _math._release(cx, high, width, offset)
    for index in range(count - 1):
        knots, values = cx.fields['knots'], cx.fields['values']
        next_phase = knots.cols(index + 1)
        right = end
        if index + 2 < count:
            right = op('mul', duration, next_phase)
            cx.issue('add', right, begin, right)
        high = _clip(cx, right, step)
        width = op('sub', high, low)
        span = op('sub', next_phase, knots.cols(index))
        cx.issue('mul', span, duration, span)
        safe = cx.select(overlap, span, 1.)
        slope_scale = emit_recip(cx, safe)
        distance = op('sub', low, left)
        offset = _clip(cx, distance, safe)
        change = op('sub', values.cols(index + 1), values.cols(index))
        first = op('mul', offset, slope_scale)
        cx.issue('mul', first, change, first)
        cx.issue('add', first, values.cols(index), first)
        delta = op('mul', width, slope_scale)
        cx.issue('mul', delta, change, delta)
        weight = op('mul', width, rate)
        area = op('scale', delta, .5)
        cx.issue('add', area, first, area)
        cx.issue('mul', area, weight, area)
        cx.issue('add', gain, gain, area)
        phase = op('sub', low, begin)
        cx.issue('mul', phase, phase, inverse)
        cx.issue('mul', phase, phase, area)
        cx.issue('scale', first, first, .5)
        cx.issue('scale', delta, delta, 1. / 3.)
        cx.issue('add', first, first, delta)
        cx.issue('mul', width, width, inverse)
        cx.issue('mul', weight, weight, width)
        cx.issue('mul', weight, weight, first)
        cx.issue('add', phase, phase, weight)
        cx.issue('add', moment, moment, phase)
        _math._release(cx, low, width, span, safe, slope_scale, distance, offset, change, first,
                       delta, weight, area, phase)
        if index:
            cx.release(left)
        left, low = right, high
    _math._release(cx, low, length, duration, inverse, rate)
    return gain, moment


def _events(cx, bodies, slots, count, disturbance):
    fields = cx.fields
    op = cx.binary
    time = _conv.gather_static(cx, fields['time'], [0] * slots)
    step = _conv.gather_static(cx, fields['dt'], [0] * slots)
    begin = op('sub', fields['start'], time)
    end = op('sub', fields['stop'], time)
    negative = op('lt', begin, 0.)
    low = op('copy', begin)
    zero = op('fill', begin, 0.)
    cx.issue('copy_if', low, zero, negative)
    ongoing = op('greater', end, step)
    high = cx.select(ongoing, step, end)
    overlap = op('greater', high, low)
    remaining = op('sub', end, step)
    fields['expired'] = cx.temp(slots, 1, nl.int32)
    cx.issue('le', fields['expired'], remaining, 0.)
    _math._release(cx, low, high, negative, zero, ongoing, remaining, time)
    target = fields['body_id']
    valid = op('ge', target, 1)
    inside = op('lt', target, bodies)
    cx.issue('mul', overlap, overlap, valid)
    cx.issue('mul', overlap, overlap, inside)
    fields['active'] = cx.temp(slots, 1, nl.int32)
    cx.issue('copy', fields['active'], overlap)
    gain, moment = _integrate(cx, begin, end, step, overlap, count)
    _math._release(cx, begin, end, step, valid, inside)

    displacement = op('sub', fields['xpos'], fields['xipos'])
    origin, rotation = cx.temp(slots, 3), cx.temp(slots, 4)
    for tile in (origin, rotation):
        cx.issue('fill', tile, tile, 0.)
    masks = []
    for body in range(1, bodies):
        mask = op('ge', target, body)
        upper = op('le', target, body)
        cx.issue('mul', mask, mask, upper)
        cx.issue('mul', mask, mask, overlap)
        cx.release(upper)
        masks.append(mask)
        for dest, source in ((origin, displacement), (rotation, fields['xquat'])):
            rows = _conv.gather_static(cx, source, [body] * slots)
            for axis in range(dest.shape[1]):
                cx.issue('copy_if', dest.cols(axis), rows.cols(axis), mask)
            cx.release(rows)
    arm = _math.emit_rotate(cx, fields['local_pos'], rotation)
    cx.issue('add', arm, origin, arm)
    path = op('sub', fields['local_end'], fields['local_pos'])
    travel = _math.emit_rotate(cx, path, rotation)
    force = _math._scale(cx, gain, fields['force'])
    torque = _math._scale(cx, gain, fields['torque'])
    moving = _math.emit_cross(cx, travel, fields['force'])
    free = _math.emit_scale_add(cx, torque, moment, moving)
    lever = _math.emit_cross(cx, arm, force)
    cx.issue('add', free, free, lever)
    loads = _math._join(cx, force, free)
    _math._release(cx, displacement, origin, rotation, arm, path, travel, force, torque, moving, free, lever,
                   gain, moment, overlap)
    for body, mask in enumerate(masks, 1):
        selected = cx.temp(slots, 6)
        cx.issue('fill', selected, selected, 0.)
        for axis in range(6):
            cx.issue('copy_if', selected.cols(axis), loads.cols(axis), mask)
        _conv.scatter_add_static(cx, disturbance, [body] * slots, selected)
        _math._release(cx, selected, mask)
    cx.release(loads)


def emit(cx, bodies, slots, count):
    fields = cx.fields
    current, previous, old = (fields[name] for name in BINDING.reads[:3])
    total = cx.binary('add', previous, old)
    cx.issue('sub', total, current, total)
    cx.issue('add', total, previous, total)
    magnitude = cx.binary('abs', old)
    unchanged = cx.binary('le', magnitude, 0.)
    user = cx.select(unchanged, current, total)
    reset = _conv.gather_static(cx, fields['reset'], [0] * bodies)
    for axis in range(6):
        cx.issue('copy_if', user.cols(axis), current.cols(axis), reset)
    _math._release(cx, magnitude, unchanged, reset)
    disturbance = cx.temp(bodies, 6)
    cx.issue('fill', disturbance, disturbance, 0.)
    if slots:
        _events(cx, bodies, slots, count, disturbance)
    cx.issue('add', total, user, disturbance)
    fields.update(xfrc_applied=total, user=user, disturbance=disturbance)


def build(nbody, nslot, nknots=0, G=1):
    """Specialize only capacities. Zero knots selects unit rectangles."""
    if nbody < 1 or nslot < 0 or nknots < 0 or nknots == 1:
        raise ValueError('invalid disturbance capacities')
    cx = _conv.Context(G)
    sizes = ([(nbody, 6)] * 3 + [(1, 1)] * 3 + [(nslot, 1)] * 3 + [(nslot, 3)] * 4
             + [(nbody, 3), (nbody, 4), (nbody, 3)] + [(nslot, nknots)] * 2)
    reads = BINDING.reads[:(18 if nknots else 16) if nslot else 4]
    writes = BINDING.writes if nslot else BINDING.writes[:3]
    for name, shape in zip(reads, sizes[:len(reads)], strict=True):
        dtype = nl.int32 if name in ('body_id', 'reset') else nl.float32
        cx.fields[name] = cx.temp(*shape, dtype)
    emit(cx, nbody, nslot, nknots)
    outputs = tuple(cx.fields[name].slot for name in writes)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(reads) + len(outputs)

    @nki.jit
    def kernel(xfrc_applied, user, disturbance, reset, time=None, dt=None, start=None, stop=None, body_id=None,
               local_pos=None, local_end=None, force=None, torque=None, xpos=None, xquat=None, xipos=None,
               knots=None, values=None):
        args = (xfrc_applied, user, disturbance, reset, time, dt, start, stop, body_id, local_pos, local_end,
                force, torque, xpos, xquat, xipos, knots, values)
        tiles = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(len(reads)):
            nisa.dma_copy(dst=tiles[index], src=args[index])
        _conv.execute_ops(tiles, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=tiles[index])
            results.append(result)
        return tuple(results)

    types = tuple(np.int32 if name in ('body_id', 'reset') else np.float32 for name in reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(reads)], types, reads, writes)


def frame(time, dt, start, stop, body_id, local_pos, local_end, force, torque, xpos, xquat, xipos,
          xfrc_applied, history=None, *, knots=None, values=None, reset_ids=()):
    """Pack raw schedules and feedback. Active phases must increase strictly from 0 to 1."""
    nenv, bodies, width = xfrc_applied.shape
    step = np.asarray(dt, np.float32)
    if step.ndim or not np.isfinite(step) or step <= 0:
        raise ValueError('expected a positive finite float32 step')
    if body_id.ndim != 2 or body_id.shape[0] != nenv or body_id.dtype.kind not in 'iu':
        raise ValueError('expected integer body table')
    if body_id.size and (body_id.max() > np.iinfo(np.int32).max or body_id.min() < np.iinfo(np.int32).min):
        raise ValueError('body ids must fit int32')
    shape = body_id.shape
    if (width != 6 or time.shape != (nenv,) or start.shape != shape or stop.shape != shape
            or xpos.shape != (nenv, bodies, 3) or xipos.shape != xpos.shape or xquat.shape != (nenv, bodies, 4)
            or any(field.shape != (*shape, 3) for field in (local_pos, local_end, force, torque))):
        raise ValueError('inconsistent event or pose shapes')
    if knots is None and values is None:
        knots = values = np.empty((*shape, 0), np.float32)
    elif (knots is None or values is None or knots.ndim != 3 or knots.shape[:2] != shape
          or knots.shape[-1] < 2 or knots.shape != values.shape):
        raise ValueError('expected matching phase and amplitude tables')
    if history is None:
        history = DisturbanceHistory(np.zeros_like(xfrc_applied), np.zeros_like(xfrc_applied))
    if any(field.shape != xfrc_applied.shape for field in history):
        raise ValueError('history must match loads')
    arrays = (time, start, stop, local_pos, local_end, force, torque, xpos, xquat, xipos, xfrc_applied,
              *history, knots, values)
    if any(field.dtype != np.float32 for field in arrays):
        raise TypeError('expected float32 inputs')
    if knots.shape[-1]:
        begin = start - time[:, None]
        end = stop - time[:, None]
        active = (np.minimum(end, step) > np.maximum(begin, 0)) & (body_id > 0) & (body_id < bodies)
        phases, gains = knots[active], values[active]
        if (not np.isfinite(phases).all() or (phases[:, 0] != 0).any() or (phases[:, -1] != 1).any()
                or (np.diff(phases) <= 0).any() or not np.isfinite(gains).all()):
            raise ValueError('expected finite amplitudes and strictly increasing phases from 0 to 1')
    ids = np.asarray(reset_ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu'):
        raise ValueError('expected integer reset indices')
    if ids.size and (ids.min() < 0 or ids.max() >= nenv):
        raise IndexError('reset outside batch')
    reset = np.zeros(nenv, np.int32)
    reset[ids.astype(int)] = 1
    return Frame(nenv, np.float32, xfrc_applied, *history, reset, time, np.full(nenv, step, np.float32),
                 start, stop, body_id.astype(np.int32, copy=False), local_pos, local_end, force, torque,
                 xpos, xquat, xipos, knots, values, np.empty(shape, bool), np.empty(shape, bool))


def run(*args, **kwargs):
    """Simulate a frame with the reference's return convention; Frame also exposes step-end expiry."""
    data = frame(*args, **kwargs)
    kernel = build(data.xpos.shape[1], data.start.shape[1], data.knots.shape[2])
    result = kernel.simulate(data)
    return result.xfrc_applied, result.active, DisturbanceHistory(result.user, result.disturbance)
