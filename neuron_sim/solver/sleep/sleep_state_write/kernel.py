"""Atomic external records and a world-frame step on the touched islands."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.types import Binding

_STATE = ('xpos', 'xquat', 'qvel', 'qacc_warmstart', 'sleeping')
BINDING = Binding('sleep_state_write', tuple('old_' + name for name in _STATE) + (
    'quiet_time', 'dynamic', 'edges', 'valid', 'record_valid', 'selected', 'xpos', 'xquat', 'qvel', 'qacc', 'dt'),
    ('applied', 'rejected', 'wake', 'new_quiet_time') + tuple(
        stage + name for stage in ('written_', 'advanced_') for name in _STATE))


class StateWriteResult(NamedTuple):
    applied: np.ndarray
    rejected: np.ndarray
    wake: np.ndarray
    quiet_time: np.ndarray
    written: tuple
    advanced: tuple


def _execute(slots, ops):
    for op, dest, left, right in ops:
        dst = _conv._view(slots, dest)
        src = _conv._view(slots, left)
        if op == 'endpoint':
            ids = src.broadcast(3, dst.shape[3])
            ends = _conv._view(slots, right).permute((0, 1, 3, 2)).broadcast(2, dst.shape[2])
            nisa.tensor_tensor(dst=dst, data1=ids, data2=ends, op=nl.equal, engine=nisa.vector_engine)
        elif op == 'route':
            flags = _conv._view(slots, right).permute((0, 1, 3, 2)).broadcast(2, dst.shape[2])
            nisa.tensor_tensor(dst=dst, data1=src, data2=flags, op=nl.multiply, engine=nisa.vector_engine)
        elif op == 'transpose':
            nisa.tensor_copy(dst=dst, src=src.permute((0, 1, 3, 2)), engine=nisa.vector_engine)
        elif op == 'max_cols':
            nisa.tensor_reduce(dst=dst, data=src, op=nl.max, axis=(3,), engine=nisa.vector_engine)
        elif op == 'merge':
            mask = _conv._view(slots, right).view(nl.uint32).broadcast(3, dst.shape[3])
            nisa.tensor_copy_predicated(dst=dst, src=src, predicate=mask)
        else:
            _conv.execute_ops(slots, ((op, dest, left, right),))


def _issue(cx, op, dst, src, other=None):
    cx.ops.append((op, dst.ref(), src.ref(), other.ref() if other is not None else None))
    cx.instructions['Vector'] += 1
    return dst


def _maximum(cx, field):
    return _issue(cx, 'max_cols', cx.temp(field.shape[0], 1), field)


def _merge(cx, old, new, mask):
    return _issue(cx, 'merge', cx.binary('copy', old), new, mask)


def _wake(cx, applied, dynamic, edges, valid):
    """Alternate body-to-edge and edge-to-body OR over the runtime incidence matrix."""
    bodies, count = dynamic.shape[0], valid.shape[0]
    ids = cx.temp(bodies, 1)
    for body in range(bodies):
        cx.issue('fill', ids.rows(body, 1), ids.rows(body, 1), float(body))
    ends = cx.binary('copy', edges)
    left, right = (_issue(cx, 'endpoint', cx.temp(bodies, count), ids, ends.cols(col)) for col in range(2))
    cx.issue('add', left, left, right)
    incidence = _issue(cx, 'route', right, left, valid)
    reverse = _issue(cx, 'transpose', cx.temp(count, bodies), incidence)
    _math._release(cx, ids, ends, left)
    wake = cx.binary('copy', applied)
    for _ in range(min(bodies - 1, count)):
        work = _issue(cx, 'route', cx.temp(count, bodies), reverse, wake)
        hit = _maximum(cx, work)
        cx.release(work)
        work = _issue(cx, 'route', cx.temp(bodies, count), incidence, hit)
        reached = _maximum(cx, work)
        cx.issue('add', wake, wake, reached)
        cx.issue('ge', wake, wake, 1.)
        cx.issue('mul', wake, wake, dynamic)
        _math._release(cx, hit, work, reached)
    _math._release(cx, incidence, reverse)
    return wake


def _records(cx, dynamic, enabled, selected, values):
    requested = _maximum(cx, selected)
    cx.issue('mul', requested, requested, dynamic)
    cx.issue('mul', requested, requested, enabled)
    applied = cx.binary('copy', requested)
    for index, field in enumerate(values):
        exponent = cx.binary('mask_bits', field, 0x7f800000)
        cx.issue('lt', exponent, exponent, float('inf'))
        good = cx.temp(*applied.shape)
        cx.issue('min_cols', good, exponent)
        cx.release(exponent)
        if index == 1:
            clean = _issue(cx, 'merge', cx.binary('fill', field, 0.), field, good)
            magnitude = cx.binary('abs', clean)
            peak = _maximum(cx, magnitude)
            _math._release(cx, clean, magnitude)
            nonzero = cx.binary('ge', peak, 2.**-149)
            cx.issue('mul', good, good, nonzero)
            cx.release(nonzero)
        accept = cx.select(selected.cols(index), good, 1.)
        cx.issue('mul', applied, applied, accept)
        _math._release(cx, good, accept)
    rejected = cx.binary('sub', requested, applied)
    cx.release(requested)
    return applied, rejected, peak


def _orientation(cx, quat, peak, mask):
    safe = cx.select(mask, peak, 1.)
    clean = _issue(cx, 'merge', cx.binary('fill', quat, 0.), quat, mask)
    factor = cx.binary('fill', safe, 1.)
    for comparison, threshold, scale in (('lt', 2.**-64, 2.**64), ('ge', 2.**64, 2.**-64)):
        extreme = cx.binary(comparison, safe, threshold)
        constant = cx.binary('fill', safe, scale)
        cx.issue('copy_if', factor, constant, extreme)
        _math._release(cx, extreme, constant)
    cx.issue('mul', safe, safe, factor)
    inverse = emit_recip(cx, safe)
    scaled = _math._scale(cx, factor, clean)
    unit_range = _math._scale(cx, inverse, scaled)
    result = _math._normalize_quat(cx, unit_range)
    _math._release(cx, safe, clean, factor, inverse, scaled, unit_range)
    return result


def emit(cx, old, quiet_time, dynamic, edges, valid, record_valid, selected, values, qacc, dt):
    dynamic, valid, enabled, selected = (cx.binary('copy', tile) for tile in (dynamic, valid, record_valid, selected))
    applied, rejected, peak = _records(cx, dynamic, enabled, selected, values)
    wake = _wake(cx, applied, dynamic, edges, valid)
    _math._release(cx, dynamic, valid, enabled)
    written = []
    for index, value in enumerate(values):
        mask = cx.binary('mul', applied, selected.cols(index))
        if index == 1:
            value = _orientation(cx, value, peak, mask)
        written.append(_merge(cx, old[index], value, mask))
        if index == 1:
            cx.release(value)
        cx.release(mask)
    _math._release(cx, peak, selected)
    keep = cx.binary('lt', wake, 1.)
    timer = cx.select(keep, quiet_time, 0.)
    zero = cx.binary('fill', old[3], 0.)
    history = _merge(cx, old[3], zero, wake)
    sleeping = cx.binary('copy', old[4])
    cx.issue('mul', sleeping, sleeping, keep)
    _math._release(cx, zero, keep)

    position, orientation, velocity = written
    step = cx.binary('fill', wake, 1.)
    cx.issue('mul_rows', step, step, dt)
    speed = _math.emit_scale_add(cx, velocity, step, qacc)
    moved = _math.emit_scale_add(cx, position, step, speed.cols(0, 3))
    axis, norm = emit_normalize3(cx, speed.cols(3, 3))
    angle = cx.binary('mul', norm, step)
    delta = _math.emit_axis_angle_to_quat(cx, axis, angle)
    unit = _math._normalize_quat(cx, orientation)
    rotated = _math.emit_quat_mul(cx, delta, unit)
    advanced = tuple(_merge(cx, before, after, wake) for before, after in zip(
        (*written, history), (moved, rotated, speed, qacc), strict=True))
    _math._release(cx, step, speed, moved, axis, norm, angle, delta, unit, rotated)

    def flag(tile):
        result = cx.temp(*tile.shape, nl.int32)
        cx.issue('copy', result, tile)
        return result

    return (flag(applied), flag(rejected), flag(wake), timer, *written, history, flag(sleeping),
            *advanced, flag(sleeping))


def build(m=None, G=1, *, nbody=None, nedge=None):
    if m is not None:
        bodies = m.nbody if nbody is None else nbody
        edges = getattr(m, 'nedge', 0) if nedge is None else nedge
        return m.cache((__name__, G, bodies, edges), lambda: build(G=G, nbody=bodies, nedge=edges))
    if not nbody or nbody < 1 or nedge is None or nedge < 0:
        raise ValueError('expected positive nbody and nonnegative nedge')
    cx = _conv.Context(G)
    widths = (3, 4, 6, 6, 1, 1, 1, 2, 1, 1, 3, 3, 4, 6, 6, 1)
    types = tuple(np.int32 if index in (4, 6, 7, 8, 9, 10) else np.float32 for index in range(len(widths)))
    rows = (nbody,) * 7 + (max(1, nedge),) * 2 + (nbody,) * 6 + (1,)
    inputs = [cx.temp(size, width, nl.int32 if dtype == np.int32 else nl.float32)
              for size, width, dtype in zip(rows, widths, types, strict=True)]
    outputs = emit(cx, inputs[:5], *inputs[5:11], inputs[11:14], *inputs[14:])
    indices = tuple(output.slot for output in outputs)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(cx.slot_bytes)

    @nki.jit
    def kernel(old_xpos, old_xquat, old_qvel, old_qacc_warmstart, old_sleeping, quiet_time, dynamic, edges,
               valid, record_valid, selected, xpos, xquat, qvel, qacc, dt):
        args = (old_xpos, old_xquat, old_qvel, old_qacc_warmstart, old_sleeping, quiet_time, dynamic, edges,
                valid, record_valid, selected, xpos, xquat, qvel, qacc, dt)
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        for idx in range(len(args)):
            nisa.dma_copy(dst=slots[idx], src=args[idx])
        _execute(slots, ops)
        results = []
        for idx in indices:
            target = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[idx])
            results.append(target)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], types)


def run(state, quiet_time, dynamic, edges, valid, *, record_valid, selected, xpos, xquat, qvel, qacc, dt,
        G=1, launch=None):
    """Pack arrays, execute physical batches, and discard padded lanes."""
    shape = state.sleeping.shape
    nenv, nbody = shape
    fields = (*state[:4], xpos, xquat, qvel, qacc)
    if any(field.dtype != np.float32 or field.shape != (*shape, width)
           for field, width in zip(fields, (3, 4, 6, 6, 3, 4, 6, 6), strict=True)):
        raise ValueError('expected float32 body fields')
    if quiet_time.shape != shape or quiet_time.dtype != np.float32:
        raise ValueError('expected float32 quiet_time')
    if any(mask.dtype != bool or mask.shape != shape for mask in (dynamic, state.sleeping, record_valid)):
        raise ValueError('expected boolean body masks')
    if selected.dtype != bool or selected.shape != (*shape, 3):
        raise ValueError('expected three field selectors')
    if (valid.ndim != 2 or valid.shape[0] != nenv or valid.dtype != bool or edges.dtype.kind not in 'iu'
            or edges.shape != (*valid.shape, 2)):
        raise ValueError('invalid edge shape or type')
    endpoints = edges[valid]
    if endpoints.size and (endpoints.min() < 0 or endpoints.max() >= nbody):
        raise ValueError('enabled edge endpoint out of range')
    dt = np.asarray(dt, np.float32)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected positive finite scalar dt')
    if not valid.shape[1]:
        edges, valid = np.zeros((nenv, 1, 2), np.int32), np.zeros((nenv, 1), bool)
    program = build(G=G, nbody=nbody, nedge=valid.shape[1])
    values = (*state, quiet_time, dynamic, edges, valid, record_valid, selected, xpos, xquat, qvel, qacc,
              np.broadcast_to(dt, (nenv,)))
    data = SimpleNamespace(nenv=nenv, **dict(zip(program.reads, values, strict=True)))
    results = [np.empty_like(field) for field in (dynamic, dynamic, dynamic, quiet_time, *state, *state)]
    width = 128 * G
    for batch, args in enumerate(program.batches(data)):
        outputs = program.simulate_batch(*args) if launch is None else launch(program, *args)
        for target, output in zip(results, outputs, strict=True):
            chunk = target[batch * width:(batch + 1) * width]
            chunk[:] = output.reshape(width, *target.shape[1:])[:len(chunk)]
    return StateWriteResult(*results[:4], type(state)(*results[4:9]), type(state)(*results[9:]))
