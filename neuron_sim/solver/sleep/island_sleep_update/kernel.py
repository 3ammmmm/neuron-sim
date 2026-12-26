"""Static, per-environment connectivity and rigid-body sleep transition."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.flags import bit
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.types import Binding

BINDING = Binding('island_sleep_update', (
    'body_island', 'dynamic', 'velocity', 'omega', 'linear_threshold', 'angular_threshold',
    'sleep_duration', 'dt', 'quiet_time', 'asleep', 'wake', 'edges', 'valid', 'flags',
), ('quiet_time', 'asleep', 'flags'))
_MAX = float(np.finfo(np.float32).max)


class SleepResult(NamedTuple):
    quiet_time: np.ndarray
    asleep: np.ndarray
    flags: np.ndarray


def _issue(cx, op, dst, left, right=None):
    cx.ops.append((op, dst.ref(), left.ref(), right.ref() if right is not None else None))
    cx.instructions['Vector'] += 1
    return dst


def execute_ops(slots, ops):
    for op, dest, left, right in ops:
        dst = _conv._view(slots, dest)
        source = _conv._view(slots, left)
        if op == 'zero':
            nisa.tensor_scalar(dst=dst, data=source, op0=nl.equal, operand0=0, engine=nisa.vector_engine)
        elif op == 'min_body':
            nisa.tensor_reduce(dst=dst, data=source.permute((0, 1, 3, 2)), op=nl.min, axis=(3,))
        elif op == 'members':
            values = source.permute((0, 1, 3, 2)).broadcast(2, dst.shape[2])
            nisa.tensor_copy_predicated(dst=dst, src=values, predicate=_conv._view(slots, right).view(nl.uint32))
        elif op in ('outer', 'xor', 'diagonal'):
            column = source.broadcast(3, dst.shape[3])
            row = _conv._view(slots, right).permute((0, 1, 3, 2)).broadcast(2, dst.shape[2])
            func = nl.multiply if op == 'outer' else (nl.bitwise_xor if op == 'xor' else nl.equal)
            nisa.tensor_tensor(dst=dst, data1=column, data2=row, op=func, engine=nisa.vector_engine)
        elif op in ('match', 'spread', 'maximum', 'minimum', 'scale_xyz'):
            other = _conv._view(slots, right)
            if op in ('match', 'spread'):
                other = other.broadcast(2, dst.shape[2])
            if op == 'scale_xyz':
                other = other.broadcast(3, dst.shape[3])
            func = nl.multiply
            if op == 'match':
                func = nl.equal
            elif op == 'maximum':
                func = nl.maximum
            elif op == 'minimum':
                func = nl.minimum
            nisa.tensor_tensor(dst=dst, data1=source, data2=other, op=func, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, ((op, dest, left, right),))


def _closure(cx, labels, dynamic, edges, valid, good_env, nbody, nedge):
    count = labels.shape[0]
    ids = cx.temp(count, 1)
    for index in range(count):
        cx.issue('fill', ids.rows(index, 1), ids.rows(index, 1), float(index))
    different = _issue(cx, 'xor', cx.temp(count, count, nl.int32), labels, labels)
    connected = _issue(cx, 'zero', cx.temp(count, count), different)
    cx.release(different)
    assigned = cx.binary('ge', labels, 0)
    scratch = _issue(cx, 'outer', cx.temp(count, count), assigned, assigned)
    cx.issue('mul', connected, connected, scratch)
    cx.release(assigned)
    _issue(cx, 'diagonal', scratch, ids, ids)
    _issue(cx, 'maximum', connected, connected, scratch)
    if nedge:
        lower = cx.binary('ge', edges, 0)
        upper = cx.binary('lt', edges, nbody)
        cx.issue('mul', lower, lower, upper)
        live = cx.temp(nedge, 1)
        cx.issue('min_cols', live, lower)
        cx.issue('lt', live, live, 1.)
        cx.issue('mul', live, live, valid)
        cx.issue('lt', live, live, 1.)
        legal = _issue(cx, 'min_body', cx.temp(1, 1), live)
        cx.issue('mul', good_env, good_env, legal)
        for temp in (lower, upper, live, legal):
            cx.release(temp)
    for slot in range(nedge):
        enabled = valid.rows(slot, 1)
        ends = []
        for side in range(2):
            endpoint = edges.rows(slot, 1).cols(side)
            ends.append(_issue(cx, 'match', cx.temp(count, 1), ids, endpoint))
        _issue(cx, 'spread', ends[0], ends[0], enabled)
        for side in range(2):
            _issue(cx, 'outer', scratch, ends[side], ends[1 - side])
            _issue(cx, 'maximum', connected, connected, scratch)
        for end in ends:
            cx.release(end)
    cx.release(ids)
    _issue(cx, 'outer', scratch, dynamic, dynamic)
    cx.issue('mul', connected, connected, scratch)
    for pivot in range(count):
        column = connected.cols(pivot)
        _issue(cx, 'outer', scratch, column, column)
        _issue(cx, 'maximum', connected, connected, scratch)
    cx.release(scratch)
    return connected


def _member_min(cx, graph, values, default=1.):
    selected = cx.temp(*graph.shape)
    cx.issue('fill', selected, selected, default)
    _issue(cx, 'members', selected, values, graph)
    result = cx.temp(*values.shape)
    cx.issue('min_cols', result, selected)
    cx.release(selected)
    return result


def _speed(cx, speed, limit, good, still):
    magnitude = cx.binary('abs', speed)
    bounded = cx.binary('le', magnitude, 1e10)
    safe = cx.select(bounded, magnitude, 0.)
    valid = cx.temp(*good.shape)
    cx.issue('min_cols', valid, bounded)
    cx.issue('mul', good, good, valid)
    cx.issue('le', bounded, magnitude, 2.**-50)
    cx.issue('min_cols', valid, bounded)
    tiny = cx.binary('le', limit, 2.**-50)
    cx.issue('mul', tiny, tiny, valid)
    cx.issue('scale', tiny, tiny, 2.**80)
    cx.issue('offset', tiny, tiny, 1.)
    _issue(cx, 'scale_xyz', safe, safe, tiny)
    norm = _math.emit_dot3(cx, safe, safe)
    usable = cx.binary('le', limit, 2e10)
    squared = cx.select(usable, limit, 2e10)
    cx.issue('mul', squared, squared, tiny)
    cx.issue('mul', squared, squared)
    moving = cx.binary('greater', norm, squared)
    cx.issue('lt', moving, moving, 1.)
    cx.issue('mul', still, still, moving)
    for temp in (magnitude, bounded, safe, valid, tiny, norm, usable, squared, moving):
        cx.release(temp)


def emit(cx, nbody, nedge):
    fields = cx.fields
    labels, dynamic, timer = (fields[name] for name in ('body_island', 'dynamic', 'quiet_time'))
    good_env = cx.binary('le', fields['dt'], 0.)
    cx.issue('lt', good_env, good_env, 1.)
    ones = cx.temp(*timer.shape)
    cx.issue('fill', ones, ones, 1.)
    params = []
    for name in BINDING.reads[4:8]:
        value = fields[name]
        lower = cx.binary('ge', value, 0.)
        upper = cx.binary('le', value, _MAX)
        cx.issue('mul', lower, lower, upper)
        cx.issue('mul', good_env, good_env, lower)
        safe = cx.select(lower, value, 0.)
        params.append(_issue(cx, 'spread', cx.temp(*timer.shape), ones, safe))
        cx.release(safe)
        cx.release(lower)
        cx.release(upper)
    linear, angular, duration, step = params
    graph = _closure(cx, labels, dynamic, fields['edges'], fields['valid'], good_env, nbody, nedge)
    good = cx.binary('ge', labels, -1)
    for op, bound in (('ge', 0.), ('le', _MAX)):
        ok = cx.binary(op, timer, bound)
        cx.issue('mul', good, good, ok)
        cx.release(ok)
    still = cx.binary('lt', fields['wake'], 1)
    _speed(cx, fields['velocity'], linear, good, still)
    _speed(cx, fields['omega'], angular, good, still)
    cx.release(linear)
    cx.release(angular)
    cx.issue('mul', still, still, good)
    checked = cx.select(dynamic, good, ones)
    clean = _issue(cx, 'min_body', cx.temp(1, 1), checked)
    cx.issue('mul', clean, clean, good_env)
    cx.issue('lt', clean, clean, 1.)
    flags = cx.temp(1, 1, nl.int32)
    cx.issue('copy', flags, fields['flags'])
    flagged = cx.temp(1, 1, nl.int32)
    cx.issue('or_mask', flagged, fields['flags'], 1 << bit('BAD_STATE'))
    cx.issue('copy_if', flags, flagged, clean)
    for temp in (ones, good, checked, clean, flagged):
        cx.release(temp)

    allowed = _member_min(cx, graph, still)
    cx.issue('ge', still, fields['asleep'], 1)
    asleep = _member_min(cx, graph, still)
    cx.issue('lt', still, fields['asleep'], 1)
    awake = _member_min(cx, graph, still)
    cx.issue('add', awake, awake, asleep)
    cx.issue('mul', allowed, allowed, awake)
    cx.issue('mul', allowed, allowed, dynamic)
    _issue(cx, 'spread', allowed, allowed, good_env)
    inherited = _member_min(cx, graph, timer, _MAX)
    elapsed = cx.binary('add', inherited, step)
    _issue(cx, 'minimum', elapsed, elapsed, duration)
    cx.issue('copy_if', elapsed, duration, asleep)
    next_time = cx.select(allowed, elapsed, 0.)
    short = cx.binary('greater', duration, next_time)
    cx.issue('lt', short, short, 1.)
    sleeping = cx.temp(*timer.shape, nl.int32)
    cx.issue('mul', sleeping, allowed, short)
    for temp in (graph, still, allowed, asleep, awake, good_env, inherited, step, duration, elapsed, short):
        cx.release(temp)
    return next_time, sleeping, flags


def build(nbody, nedge, G=1):
    if nbody < 0 or nedge < 0:
        raise ValueError('negative capacity')
    cx = _conv.Context(G)
    bodies, edges = max(nbody, 1), max(nedge, 1)
    rows = (bodies,) * 4 + (1,) * 4 + (bodies,) * 3 + (edges, edges, 1)
    widths = (1, 1, 3, 3, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1)
    for name, count, width in zip(BINDING.reads, rows, widths, strict=True):
        integer = name in ('body_island', 'dynamic', 'asleep', 'wake', 'edges', 'valid', 'flags')
        cx.fields[name] = cx.temp(count, width, nl.int32 if integer else nl.float32)
    ports = tuple(tile.slot for tile in emit(cx, nbody, nedge))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    cx.instructions['DMA'] = len(rows) + len(ports)

    @nki.jit
    def kernel(body_island, dynamic, velocity, omega, linear_threshold, angular_threshold, sleep_duration,
               dt, quiet_time, asleep, wake, edges, valid, flags):
        inputs = (body_island, dynamic, velocity, omega, linear_threshold, angular_threshold, sleep_duration,
                  dt, quiet_time, asleep, wake, edges, valid, flags)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        execute_ops(slots, ops)
        outputs = [nl.ndarray(shapes[port], types[port], buffer=nl.shared_hbm) for port in ports]
        for index, port in enumerate(ports):
            nisa.dma_copy(dst=outputs[index], src=slots[port])
        return outputs[0], outputs[1], outputs[2]

    dtypes = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in types[:len(rows)])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(rows)], dtypes)


def bind(body_island, dynamic, velocity, omega, linear_threshold, angular_threshold, sleep_duration,
         dt, quiet_time, asleep, wake, edges, valid, flags=None):
    """Pack standalone arrays; empty axes occupy one inactive physical row."""
    nenv, nbody = body_island.shape
    if any(field.dtype != np.float32 for field in (velocity, omega, quiet_time)):
        raise TypeError('expected float32 velocities and timers')
    if any(field.dtype != np.bool_ for field in (dynamic, asleep, wake, valid)):
        raise TypeError('expected boolean masks')
    if flags is None:
        flags = np.zeros(nenv, np.int32)
    if any(field.dtype != np.int32 for field in (body_island, edges, flags)):
        raise TypeError('expected int32 labels, endpoints and flags')
    if any(field.shape != body_island.shape for field in (dynamic, quiet_time, asleep, wake)) or (
        velocity.shape != (nenv, nbody, 3) or omega.shape != velocity.shape or flags.shape != (nenv,)
    ):
        raise ValueError('inconsistent body or flag shapes')
    if valid.ndim != 2 or valid.shape[0] != nenv or edges.shape != (*valid.shape, 2):
        raise ValueError('inconsistent edge shapes')
    params = (linear_threshold, angular_threshold, sleep_duration, dt)
    expanded = [np.broadcast_to(np.asarray(value, np.float32), (nenv,)) for value in params]
    values = (body_island, dynamic, velocity, omega, *expanded, quiet_time, asleep, wake, edges, valid, flags)
    data = SimpleNamespace(nenv=nenv, nbody=nbody, nedge=valid.shape[1])
    for name, field in zip(BINDING.reads, values, strict=True):
        if field.ndim > 1 and not field.shape[1]:
            field = np.zeros((nenv, 1, *field.shape[2:]), field.dtype)
        setattr(data, name, field)
    return data


def run(*args, G=1, **kwargs):
    data = bind(*args, **kwargs)
    kernel = build(data.nbody, data.nedge, G)
    if not data.nenv:
        return SleepResult(data.quiet_time[:, :data.nbody], data.asleep[:, :data.nbody], data.flags)
    outputs = [kernel.simulate_batch(*batch) for batch in kernel.batches(data)]
    timers, masks, flags = (np.concatenate(parts).reshape(-1, parts[0].shape[2])[:data.nenv]
                            for parts in zip(*outputs, strict=True))
    return SleepResult(timers[:, :data.nbody], masks[:, :data.nbody].astype(bool), flags[:, 0])
