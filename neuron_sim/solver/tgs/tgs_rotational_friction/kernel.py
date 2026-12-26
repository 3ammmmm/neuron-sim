"""Resident substep solver for persistent angular friction contacts."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.types import Binding


class RotationalTrace(NamedTuple):
    relative: np.ndarray
    response: np.ndarray
    impulse: np.ndarray
    delta: np.ndarray
    angular: np.ndarray
    xquat: np.ndarray


BINDING = Binding('tgs_rotational_friction',
                  ('xquat', 'angular', 'inv_inertia', 'body', 'frame', 'normal_impulse', 'friction',
                   'valid', 'timestep'),
                  RotationalTrace._fields)


def _assign(cx, dst, src, mask):
    for col in range(dst.shape[1]):
        cx.issue('copy_if', dst.cols(col), src.cols(col), mask)


def _masked(cx, src, mask):
    result = cx.binary('fill', src, 0.)
    _assign(cx, result, src, mask)
    return result


def _gather(cx, field, masks):
    result = cx.temp(masks[0].shape[0], field.shape[1])
    cx.issue('fill', result, result, 0.)
    for slot in range(result.shape[0]):
        for index, mask in enumerate(masks):
            _assign(cx, result.rows(slot, 1), field.rows(index, 1), mask.rows(slot, 1))
    return result


def _integrate(cx, quat, spin, duration):
    axis, speed = emit_normalize3(cx, spin)
    angle = cx.binary('mul_rows', speed, duration)
    increment = _math.emit_axis_angle_to_quat(cx, axis, angle)
    product = _math.emit_quat_mul(cx, increment, quat)
    rotated = _math._normalize_quat(cx, product)
    result = cx.binary('copy', quat)
    _assign(cx, result, rotated, speed)
    _math._release(cx, axis, speed, angle, increment, product, rotated)
    return result


def _sweep(cx, spin, masks, axes, responses, inverse, limit, impulse):
    for slot in range(axes.shape[0]):
        pair = [_gather(cx, spin, [mask.rows(slot, 1) for mask in side]) for side in masks]
        for axis in range(3):
            direction = axes.rows(slot, 1).cols(3 * axis, 3)
            relative = cx.binary('sub', pair[1], pair[0])
            speed = _math.emit_dot3(cx, relative, direction)
            correction = cx.binary('mul', speed, inverse.rows(slot, 1).cols(axis))
            previous = impulse.rows(slot, 1).cols(axis)
            projected = cx.binary('sub', previous, correction)
            upper = limit.rows(slot, 1).cols(axis)
            lower = cx.binary('neg', upper)
            for left, right, bound in ((projected, upper, upper), (lower, projected, lower)):
                outside = cx.binary('greater', left, right)
                cx.issue('copy_if', projected, bound, outside)
                cx.release(outside)
            change = cx.binary('sub', projected, previous)
            cx.issue('copy', previous, projected)
            for index, op in enumerate(('sub', 'add')):
                response = responses[index].rows(slot, 1).cols(3 * axis, 3)
                update = _math._scale(cx, change, response)
                changed = cx.binary('mask_bits', update, 0x7fffffff)
                cx.issue(op, update, pair[index], update)
                cx.issue('copy_if', pair[index], update, changed)
                _math._release(cx, update, changed)
            _math._release(cx, relative, speed, correction, projected, lower, change)
        for velocity, side in zip(pair, masks, strict=True):
            for index, mask in enumerate(side):
                _assign(cx, spin.rows(index, 1), velocity, mask.rows(slot, 1))
            cx.release(velocity)


def _solve(cx, spin, inertia, masks, axes, load, friction, world, iterations):
    first, second = (_gather(cx, spin, side) for side in masks)
    difference = cx.binary('sub', second, first)
    relative = _math.emit_mat_vec(cx, axes, difference)
    _math._release(cx, first, second, difference)
    endpoints = [_gather(cx, inertia, side) for side in masks]
    total = cx.binary('add', *endpoints)
    rows = _math.emit_mat_mat(cx, axes, total)
    cx.release(total)
    response = cx.temp(axes.shape[0], 3)
    responses = []
    for local in endpoints:
        transpose = _math.emit_mat_t(cx, local)
        responses.append(_math.emit_mat_mat(cx, axes, transpose))
        _math._release(cx, local, transpose)
    combined = cx.binary('add', *responses)
    diagonal = cx.temp(axes.shape[0], 3)
    for axis in range(3):
        column = 3 * axis
        for matrix, target in ((rows, response), (combined, diagonal)):
            term = _math.emit_dot3(cx, axes.cols(column, 3), matrix.cols(column, 3))
            cx.issue('copy', target.cols(axis), term)
            cx.release(term)
    _math._release(cx, rows, combined)
    zero = cx.binary('fill', diagonal, 0.)
    active = cx.binary('greater', diagonal, zero)
    inverse = emit_recip_or(cx, diagonal, active, 0.)
    history = _math.emit_mat_vec(cx, axes, world)
    initial = cx.select(active, history, 0.)
    budget = _math._scale(cx, load, friction)
    limit = cx.select(active, budget, 0.)
    _math._release(cx, zero, active, history, budget, diagonal)
    impulse = cx.binary('copy', initial)
    for _ in range(iterations):
        _sweep(cx, spin, masks, axes, responses, inverse, limit, impulse)
    delta = cx.binary('sub', impulse, initial)
    _math._release(cx, *responses, inverse, limit, initial)
    return relative, response, impulse, delta


def emit(cx, xquat, angular, inv_inertia, body, frame, normal_impulse, friction, valid, timestep, iterations=1):
    """Borrow input tiles; return six owned traces with step-major columns per row."""
    nbody, nslot, steps = angular.shape[0], *normal_impulse.shape
    traces = [cx.temp(nslot, steps * 3) for _ in range(4)] + [cx.temp(nbody, steps * width) for width in (3, 4)]
    masks = [[], []]
    for side, entries in enumerate(masks):
        for index in range(nbody):
            low = cx.binary('ge', body.cols(side), index)
            high = cx.binary('le', body.cols(side), index)
            match = cx.binary('mul', low, high)
            entries.append(cx.select(valid, match, 0.))
            _math._release(cx, low, high, match)
    duration = cx.binary('scale', timestep, 1. / steps)
    spin = cx.binary('copy', angular)
    quat = cx.binary('copy', xquat)
    world = cx.binary('fill', friction, 0.)
    coefficients = _masked(cx, friction, valid)
    for step in range(steps):
        rotation = _math.emit_quat_to_mat(cx, quat)
        left = _math.emit_mat_mat(cx, rotation, inv_inertia)
        transpose = _math.emit_mat_t(cx, rotation)
        inertia = _math.emit_mat_mat(cx, left, transpose)
        _math._release(cx, rotation, left, transpose)
        axes = _masked(cx, frame.cols(9 * step, 9), valid)
        load = cx.select(valid, normal_impulse.cols(step), 0.)
        contact = _solve(cx, spin, inertia, masks, axes, load, coefficients, world, iterations)
        _math._release(cx, inertia, load, world)
        world = _math.emit_mat_t_vec(cx, axes, contact[2])
        rotated = _integrate(cx, quat, spin, duration)
        _math._release(cx, axes, quat)
        quat = rotated
        for target, value in zip(traces, (*contact, spin, quat), strict=True):
            width = value.shape[1]
            cx.issue('copy', target.cols(step * width, width), value)
        _math._release(cx, *contact)
    _math._release(cx, *masks[0], *masks[1], coefficients, duration, spin, quat, world)
    return tuple(traces)


def build(m=None, G=1, *, nbody=2, nslot=1, steps=1, iterations=1):
    if any(type(size) is not int or size < 1 for size in (nbody, nslot, steps, iterations)):
        raise ValueError('expected positive static sizes')
    if m is not None:
        return m.cache((__name__, G, nbody, nslot, steps, iterations),
                       lambda: build(G=G, nbody=nbody, nslot=nslot, steps=steps, iterations=iterations))
    cx = _conv.Context(G)
    inputs = (cx.temp(nbody, 4), cx.temp(nbody, 3), cx.temp(nbody, 9), cx.temp(nslot, 2, nl.int32),
              cx.temp(nslot, steps * 9), cx.temp(nslot, steps), cx.temp(nslot, 3), cx.temp(nslot, 1, nl.int32),
              cx.temp(1, 1))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs, iterations=iterations))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')

    @nki.jit
    def kernel(xquat, angular, inv_inertia, body, frame, normal_impulse, friction, valid, timestep):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        sources = (xquat, angular, inv_inertia, body, frame, normal_impulse, friction, valid, timestep)
        for index, source in enumerate(sources):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            target = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[index])
            result.append(target)
        return tuple(result)

    types = tuple(np.int32 if name in ('body', 'valid') else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], types)


def advance(xquat, angular, inv_inertia, body, frame, normal_impulse, friction, valid, timestep, iterations=1, *, G=1):
    """Simulate float32 batches, preserving the reference's body/slot and substep axes."""
    nenv, nslot, steps = normal_impulse.shape
    nbody = angular.shape[1]
    if any(field.dtype != np.float32 for field in (angular, xquat, inv_inertia, frame, normal_impulse)):
        raise ValueError('expected float32 arrays')
    if valid.dtype != np.bool_ or body.dtype.kind not in 'iu':
        raise ValueError('expected boolean validity and integer body ids')
    ids = body[valid]
    if ((ids < 0) | (ids >= nbody)).any() or (ids[:, 0] == ids[:, 1]).any():
        raise ValueError('expected distinct in-range body ids')
    if np.ndim(timestep) or not np.isfinite(timestep) or timestep <= 0:
        raise ValueError('expected positive finite timestep')
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 1 or not steps:
        raise ValueError('expected positive sweep and step counts')
    tails = [(nslot, steps, 3)] * 4 + [(nbody, steps, 3), (nbody, steps, 4)]
    if not nenv:
        return RotationalTrace(*(np.empty((0, *tail), np.float32) for tail in tails))
    friction = np.broadcast_to(np.asarray(friction, np.float32), (*valid.shape, 3))
    if not nslot:
        body, frame, normal_impulse, friction, valid = (np.zeros((nenv, 1, *field.shape[2:]), field.dtype)
                                                      for field in (body, frame, normal_impulse, friction, valid))
    data = SimpleNamespace(nenv=nenv, xquat=xquat, angular=angular, inv_inertia=inv_inertia, body=body, frame=frame,
                           normal_impulse=normal_impulse, friction=friction, valid=valid,
                           timestep=np.full(nenv, timestep, np.float32))
    kernel = build(G=G, nbody=nbody, nslot=max(nslot, 1), steps=steps, iterations=int(iterations))
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    return RotationalTrace(*(np.concatenate(parts).reshape(-1, parts[0].shape[2], *tail[1:])[:nenv, :tail[0]]
                             for parts, tail in zip(zip(*batches, strict=True), tails, strict=True)))
