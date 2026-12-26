"""Batched signed path timing with coupled inverse dynamics on resident tiles."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

_STATE = ('phase', 'speed', 'endpoint', 'timestep')
BINDING = Binding(
    'drive_path_timing',
    ('inertia', 'qpos', 'tangent', 'curvature', 'qfrc_bias', *_STATE,
     'velocity_min', 'velocity_max', 'force_min', 'force_max', 'enabled'),
    ('acceleration_min', 'acceleration_max', 'feasible', 'phase', 'speed', 'acceleration',
     'target_qpos', 'target_qvel', 'target_qacc', 'qfrc_inverse', 'history_phase', 'history_speed'),
)


def _inverse(cx, value):
    return emit_recip(cx, value, seed=lambda context, arg: context.binary('recip_exact', arg), steps=0)


def _matvec(cx, matrix, vector):
    result = cx.binary('mul_rows', matrix.cols(0), vector.rows(0, 1))
    for index in range(1, vector.shape[0]):
        term = cx.binary('mul_rows', matrix.cols(index), vector.rows(index, 1))
        cx.issue('add', result, result, term)
        cx.release(term)
    return result


def _extreme(cx, left, right, maximum):
    choose = cx.binary('greater', left, right) if maximum else cx.binary('greater', right, left)
    result = cx.select(choose, left, right)
    cx.release(choose)
    return result


def _reduce(cx, values, maximum):
    result = cx.binary('copy', values.rows(0, 1))
    for index in range(1, values.shape[0]):
        row = values.rows(index, 1)
        mask = cx.binary('greater', row, result) if maximum else cx.binary('greater', result, row)
        cx.issue('copy_if', result, row, mask)
        cx.release(mask)
    return result


def _interval(cx, slope, offset, lower, upper, enabled):
    op = cx.binary
    if offset is not None:
        lower, upper = op('sub', lower, offset), op('sub', upper, offset)
    moving = op('mul', enabled, op('lt', op('le', op('abs', slope), 0.), 1.))
    inverse = _inverse(cx, cx.select(moving, slope, 1.))
    first, last = op('mul', lower, inverse), op('mul', upper, inverse)
    valid = op('mul', op('le', lower, 0.), op('ge', upper, 0.))
    invalid = op('mul', enabled, op('lt', valid, 1.))
    infinity = cx.temp(*slope.shape)
    cx.issue('fill', infinity, infinity, float('inf'))
    constant = cx.select(invalid, infinity, -float('inf'))
    low = cx.select(moving, _extreme(cx, first, last, False), constant)
    high = cx.select(moving, _extreme(cx, first, last, True), op('neg', constant))
    return _reduce(cx, low, True), _reduce(cx, high, False)


def _approach(cx, distance, dt, forward, amin, amax):
    op = cx.binary
    authority = cx.select(forward, op('neg', amin), amax)
    positive = op('mul', op('lt', authority, float('inf')), op('lt', op('neg', authority), 0.))
    brake = op('mul', dt, cx.select(positive, authority, 0.))
    magnitude = op('abs', distance)
    ratio = op('mul', magnitude, _inverse(cx, cx.select(positive, brake, 1.)))
    radicand = op('offset', op('scale', cx.select(positive, ratio, 0.), 2.), .25)
    root = op('offset', op('mul', radicand, emit_rsqrt(cx, radicand)), -.5)
    small = op('lt', root, 2.**23)
    integer = cx.temp(1, 1, nl.int32)
    cx.issue('copy', integer, cx.select(small, root, 0.))
    rounded = op('copy', integer)
    ceiling = op('add', rounded, op('greater', root, rounded))
    steps = cx.select(small, ceiling, root)
    steps = cx.select(op('ge', steps, 1.), steps, 1.)
    correction = op('scale', op('mul', brake, op('offset', steps, -1.)), .5)
    desired = op('add', op('mul', magnitude, _inverse(cx, steps)), correction)
    return cx.select(forward, desired, op('neg', desired))


def _advance(cx, fields, amin, amax, slow, fast, active):
    op = cx.binary
    phase, speed, endpoint, dt = (fields[name] for name in _STATE)
    inverse = _inverse(cx, dt)

    def clip(value, low, high):
        return _extreme(cx, _extreme(cx, value, low, True), high, False)

    def equal(left, right):
        return op('le', op('abs', op('sub', left, right)), 0.)

    lower = _extreme(cx, amin, op('mul', op('sub', slow, speed), inverse), True)
    upper = _extreme(cx, amax, op('mul', op('sub', fast, speed), inverse), False)
    forward = op('greater', endpoint, phase)
    distance = op('mul', op('sub', endpoint, phase), inverse)
    desired = _approach(cx, distance, dt, forward, amin, amax)
    minimum = _extreme(cx, slow, op('add', speed, op('mul', dt, amin)), True)
    maximum = _extreme(cx, fast, op('add', speed, op('mul', dt, amax)), False)
    candidate = clip(desired, minimum, maximum)
    advanced = cx.select(equal(candidate, distance), endpoint, op('add', phase, op('mul', dt, candidate)))
    scale = _extreme(cx, op('abs', phase), op('abs', endpoint), True)
    scale = op('add', scale, op('mul', dt, op('offset', op('abs', speed), 1.)))
    far = op('greater', op('abs', op('sub', advanced, endpoint)), op('scale', scale, 2.**-21))
    near = op('mul', op('lt', far, 1.), op('greater', op('abs', speed), op('abs', candidate)))
    crossed = cx.select(forward, op('greater', advanced, endpoint), op('greater', endpoint, advanced))
    cx.issue('copy_if', advanced, endpoint, op('mul', crossed, near))
    at_end = equal(endpoint, phase)
    can_stop = op('mul', op('le', slow, 0.), op('ge', fast, 0.))
    stopped = op('mul', op('mul', at_end, can_stop), _extreme(cx, near, op('le', op('abs', candidate), 0.), True))
    safe = cx.select(at_end, stopped, op('le', op('sub', crossed, near), 0.))
    feasible = op('mul', active, op('mul', safe, op('le', op('greater', lower, upper), 0.)))
    velocity = cx.select(feasible, cx.select(op('lt', stopped, 1.), candidate, 0.), speed)
    position = cx.select(feasible, cx.select(stopped, endpoint, advanced), phase)
    accel = cx.select(feasible, clip(op('mul', op('sub', velocity, speed), inverse), lower, upper), 0.)
    return lower, upper, feasible, position, velocity, accel


def emit(cx, fields):
    """Keep caller inputs live and return resident results in binding order."""
    op = cx.binary
    live = set(range(len(cx.shapes))) - cx.free

    def retain(*tiles):
        keep = live | {tile.slot for tile in tiles}
        for slot in set(range(len(cx.shapes))) - cx.free - keep:
            cx.release(_conv.Tile(slot, 0, cx.shapes[slot][2], 0, cx.shapes[slot][3]))

    enabled = op('copy', fields['enabled'])
    tangent = cx.select(enabled, fields['tangent'], 0.)
    curvature = cx.select(enabled, fields['curvature'], 0.)
    normal = op('mul_rows', curvature, op('mul', fields['speed'], fields['speed']))
    matrix, bias = fields['inertia'], fields['qfrc_bias']
    slope = _matvec(cx, matrix, tangent)
    offset = op('add', _matvec(cx, matrix, normal), bias)
    torque = _interval(cx, slope, offset, fields['force_min'], fields['force_max'], enabled)
    retain(enabled, tangent, curvature, normal, *torque)
    limits = _interval(cx, tangent, None, fields['velocity_min'], fields['velocity_max'], enabled)
    retain(enabled, tangent, curvature, normal, *torque, *limits)
    state = _advance(cx, fields, *torque, *limits, _reduce(cx, enabled, True))
    retain(enabled, tangent, curvature, normal, *state)
    lower, upper, feasible, phase, speed, accel = state
    delta = op('sub', phase, fields['phase'])
    direction = op('add', tangent, op('scale', op('mul_rows', curvature, delta), .5))
    position = op('add', fields['qpos'], op('mul_rows', direction, delta))
    commit = op('mul_rows', enabled, feasible)
    velocity = cx.select(commit, op('mul_rows', tangent, speed), 0.)
    acceleration = cx.select(commit, op('add', op('mul_rows', tangent, accel), normal), 0.)
    force = cx.select(commit, op('add', _matvec(cx, matrix, acceleration), bias), 0.)
    flag = cx.temp(1, 1, nl.int32)
    cx.issue('copy', flag, feasible)
    result = (lower, upper, flag, phase, speed, accel, position, velocity, acceleration, force, phase, speed)
    retain(*result)
    return result


def build(m=None, G=1, *, nv=None):
    if m is not None:
        axes = m.nv if nv is None else nv
        return m.cache((__name__, G, axes), lambda: build(G=G, nv=axes))
    if type(nv) is not int or nv < 1:
        raise ValueError('expected positive nv')
    cx = _conv.Context(G)
    for name in BINDING.reads:
        cx.fields[name] = cx.temp(1 if name in _STATE else nv, nv if name == 'inertia' else 1,
                                  nl.int32 if name == 'enabled' else nl.float32)
    outputs = tuple(tile.slot for tile in emit(cx, cx.fields))
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    count = len(BINDING.reads)
    cx.instructions['DMA'] += count + len(outputs)

    @nki.jit
    def kernel(inertia, qpos, tangent, curvature, bias, phase, speed, endpoint, dt, vmin, vmax, fmin, fmax, enabled):
        inputs = (inertia, qpos, tangent, curvature, bias, phase, speed, endpoint, dt, vmin, vmax, fmin, fmax, enabled)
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

    dtypes = tuple(np.int32 if name == 'enabled' else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:count], dtypes)
