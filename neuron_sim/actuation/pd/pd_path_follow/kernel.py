"""Resident polyline claim and implicit lateral drive with unilateral end stops."""

from collections import namedtuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    'pd_path_follow',
    ('xpos', 'path', 'jacp', 'qvel', 'mass_response', 'kp', 'kd', 'timestep', 'previous_segment',
     'previous_arc', 'force_min', 'force_max', 'enabled'),
    ('valid', 'segment', 'arc', 'closest', 'tangent', 'lateral_error', 'endpoint', 'unlimited_force',
     'qfrc_actuator', 'qacc', 'next_qvel'),
)
_Data = make_data_class(BINDING.reads + BINDING.writes)
PathResult = namedtuple('PathResult', (*BINDING.writes[:-1], 'qvel'))
_INT = {'previous_segment', 'enabled', 'valid', 'segment', 'endpoint'}


def _inverse(cx, value):
    return emit_recip(cx, value, seed=lambda ctx, tile: ctx.binary('recip_exact', tile), steps=0)


def _live(cx):
    return set(range(len(cx.shapes))) - cx.free


def _release_scratch(cx, keep):
    for slot in _live(cx) - keep:
        rows, width = cx.shapes[slot][2:]
        cx.release(_conv.Tile(slot, 0, rows, 0, width))


def _claim(cx, zero, one):
    """Stream a lexicographic minimum; only a strictly better candidate replaces it."""
    fields, op, pick = cx.fields, cx.binary, cx.select
    path, position = fields['path'], fields['xpos']
    previous = op('copy', fields['previous_segment'])
    enabled = op('copy', fields['enabled'])
    distance = op('fill', zero, float('inf'))
    score, prior, prefix, seen, first, last = (op('copy', zero) for _ in range(6))
    segment = op('fill', zero, -1.)
    closest, tangent, arc = fields['closest'], fields['tangent'], fields['arc']
    for output in (closest, tangent, arc):
        cx.issue('fill', output, output, 0.)
    carry = _live(cx)
    for index in range(path.shape[0] - 1):
        start, end = path.rows(index, 1), path.rows(index + 1, 1)
        edge = op('sub', end, start)
        squared = _math.emit_dot3(cx, edge, edge)
        usable = op('mul', enabled, op('greater', squared, zero))
        safe = pick(usable, squared, 1.)
        length = op('mul', squared, emit_rsqrt(cx, safe))
        along = _math.emit_dot3(cx, op('sub', position, start), edge)
        fraction = op('mul', along, _inverse(cx, safe))
        at_end = pick(op('ge', fraction, 1.), one, op('le', op('sub', squared, along), 0.))
        fraction = pick(at_end, one, pick(op('greater', along, zero), fraction, 0.))
        point = _math.emit_scale_add(cx, start, fraction, edge)
        for col in range(3):
            cx.issue('copy_if', point.cols(col), end.cols(col), at_end)
        delta = op('sub', point, position)
        cost = _math.emit_dot3(cx, delta, delta)
        candidate = op('add', prefix, op('mul', length, fraction))
        cx.issue('add', prefix, prefix, length)
        change = op('abs', op('sub', candidate, fields['previous_arc']))
        number = op('fill', zero, float(index))
        old = op('le', op('abs', op('sub', previous, number)), 0.)
        tie = pick(prior, zero, pick(old, one, op('greater', score, change)))
        closer = op('greater', distance, cost)
        take = op('mul', usable, pick(op('greater', cost, distance), zero, pick(closer, one, tie)))
        cx.issue('copy_if', last, take, usable)
        for dest, src in ((first, op('sub', one, seen)), (distance, cost), (prior, old), (score, change),
                          (segment, number), (arc, candidate), (seen, one)):
            cx.issue('copy_if', dest, src, take)
        for col in range(3):
            cx.issue('copy_if', closest.cols(col), point.cols(col), take)
            cx.issue('copy_if', tangent.cols(col), edge.cols(col), take)
        _release_scratch(cx, carry)
    cx.issue('copy', fields['valid'], seen)
    cx.issue('copy', fields['segment'], segment)
    norm = pick(seen, _math.emit_dot3(cx, tangent, tangent), 1.)
    cx.issue('copy', tangent, _math._scale(cx, emit_rsqrt(cx, norm), tangent))
    return seen, first, last


def _frame(cx, valid, one):
    op = cx.binary
    tangent = cx.fields['tangent']
    absolute = op('abs', tangent)
    smallest = cx.temp(1, 1)
    cx.issue('min_cols', smallest, absolute)
    axis = cx.temp(1, 3)
    remaining = one
    for col in range(3):
        larger = op('greater', absolute.cols(col), smallest)
        cx.issue('mul', axis.cols(col), remaining, op('sub', one, larger))
        remaining = op('mul', remaining, larger)
    normal = _math.emit_cross(cx, tangent, axis)
    squared = cx.select(valid, _math.emit_dot3(cx, normal, normal), 1.)
    normal = _math._scale(cx, emit_rsqrt(cx, squared), normal)
    return normal, _math.emit_cross(cx, tangent, normal), tangent


def emit(cx, model=None, constants=()):
    """Solve two normal RHS together; border the system by the tangent only for a stop."""
    resident = _live(cx)
    fields, op, pick = cx.fields, cx.binary, cx.select
    pos, path, jac, vel, mass, kp, kd, dt = (fields[name] for name in BINDING.reads[:8])
    zero, one = op('fill', dt, 0.), op('fill', dt, 1.)
    valid, first, last = _claim(cx, zero, one)
    frame = _frame(cx, valid, one)
    offset = op('sub', fields['closest'], pos)
    error = [_math.emit_dot3(cx, offset, axis) for axis in frame[:2]]
    lateral = _math.emit_scale_add(cx, _math._scale(cx, error[0], frame[0]), error[1], frame[1])
    cx.issue('copy', fields['lateral_error'], lateral)
    joints = range(jac.shape[0])
    axes = range(3)

    def dot(left, right):
        result = cx.temp(1, 1)
        _math._products(cx, result, zip(left, right, strict=True))
        return result

    def response(force):
        return [dot([mass.rows(row, 1).cols(col) for col in joints], force) for row in joints]

    local = [[_math.emit_dot3(cx, jac.rows(row, 1), axis) for row in joints] for axis in frame]
    mapped = [response(direction) for direction in local]
    mobility = [[dot(mapped[row], local[col]) for col in axes] for row in axes]
    velocity = [dot(direction, [vel.cols(col) for col in joints]) for direction in local]
    slope = op('add', kd, op('mul', dt, kp))
    weight = op('mul', dt, slope)
    live = op('mul', valid, op('greater', weight, zero))
    active = [op('mul', live, op('greater', mobility[row][row], zero)) for row in axes]

    def feedback(row, displacement, speed):
        predicted = op('sub', displacement, op('mul', dt, velocity[row]))
        drive = op('add', op('mul', kp, predicted), op('mul', kd, op('sub', speed, velocity[row])))
        return pick(active[row], drive, 0.)

    def system(row, col):
        entry = op('mul', weight, mobility[row][col])
        entry = pick(op('mul', active[row], active[col]), entry, 0.)
        return op('add', one, entry) if row == col else entry

    normal, rhs = cx.temp(2, 2), cx.temp(2, 2)
    for row in range(2):
        for col in range(2):
            cx.issue('copy', normal.rows(row, 1).cols(col), system(row, col))
        cx.issue('copy', rhs.rows(row, 1).cols(0), feedback(row, error[row], zero))
        cx.issue('copy', rhs.rows(row, 1).cols(1), system(row, 2))
    inverse, failed = _chol.emit_factor(cx, normal)
    _chol.emit_solve(cx, normal, inverse, rhs)
    cx.release(failed)
    free_force, correction = ([rhs.rows(row, 1).cols(col) for row in range(2)] for col in range(2))
    free = op('add', velocity[2], op('mul', dt, dot(mobility[2][:2], free_force)))
    threshold = op('mul', slope, free)
    inv_dt = _inverse(cx, dt)

    def limit(index, side, outer):
        gap = _math.emit_dot3(cx, op('sub', path.rows(index, 1), pos), frame[2])
        speed = op('mul', inv_dt, pick(op('greater', op('scale', gap, side), zero), gap, 0.))
        demand = op('add', op('mul', kp, gap), op('mul', kd, speed))
        exceed = op('greater', threshold, demand) if side > 0 else op('greater', demand, threshold)
        return op('mul', outer, exceed), feedback(2, gap, speed)

    low, start = limit(0, -1., first)
    high, finish = limit(path.shape[0] - 1, 1., last)
    active[2] = op('mul', active[2], pick(low, one, high))
    cx.issue('copy', fields['endpoint'], pick(active[2], pick(low, op('neg', one), one), 0.))
    border = [system(2, col) for col in range(2)]
    pivot = op('sub', system(2, 2), dot(border, correction))
    drive = op('sub', pick(low, start, finish), dot(border, free_force))
    axial = pick(active[2], op('mul', drive, _inverse(cx, pivot)), 0.)
    forces = [op('sub', free_force[row], op('mul', correction[row], axial)) for row in range(2)] + [axial]
    submitted = []
    for joint in joints:
        column = [local[row][joint] for row in axes]
        raw = dot(column, forces)
        cx.issue('copy', fields['unlimited_force'].cols(joint), raw)
        lower, upper = fields['force_min'].cols(joint), fields['force_max'].cols(joint)
        clipped = pick(op('greater', lower, raw), lower, pick(op('greater', raw, upper), upper, raw))
        driven = op('greater', dot(active, [op('abs', value) for value in column]), zero)
        submitted.append(pick(driven, clipped, 0.))
        cx.issue('copy', fields['qfrc_actuator'].cols(joint), submitted[-1])
    for joint, accel in enumerate(response(submitted)):
        cx.issue('copy', fields['qacc'].cols(joint), accel)
        cx.issue('add', fields['next_qvel'].cols(joint), vel.cols(joint), op('mul', dt, accel))
    _release_scratch(cx, resident)


def build(m=None, G=1, *, nv=None, npoint=None):
    if m is not None:
        return m.cache((__name__, G, nv, npoint), lambda: build(G=G, nv=m.nv if nv is None else nv,
                                                               npoint=m.npoint if npoint is None else npoint))
    if not nv or not npoint or nv < 1 or npoint < 2:
        raise ValueError('Expected positive nv and at least two points')
    cx = _conv.Context(G)
    shapes = {'path': (npoint, 3), 'jacp': (nv, 3), 'mass_response': (nv, nv)}
    for name in ('xpos', 'closest', 'tangent', 'lateral_error'):
        shapes[name] = (1, 3)
    for name in ('qvel', 'force_min', 'force_max', *BINDING.writes[-4:]):
        shapes[name] = (1, nv)
    for name in BINDING.reads + BINDING.writes:
        cx.fields[name] = cx.temp(*shapes.get(name, (1, 1)), dtype=nl.int32 if name in _INT else nl.float32)
    emit(cx)
    layouts, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(xpos, path, jacp, qvel, mass_response, kp, kd, timestep, previous_segment, previous_arc,
               force_min, force_max, enabled):
        slots = [nl.ndarray(shape, dtype=types[index], buffer=nl.sbuf) for index, shape in enumerate(layouts)]
        inputs = (xpos, path, jacp, qvel, mass_response, kp, kd, timestep, previous_segment, previous_arc,
                  force_min, force_max, enabled)
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        _chol.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(layouts[index], dtype=types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    dtypes = tuple(np.int32 if name in _INT else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, layouts[:len(dtypes)], dtypes)


def bind(xpos, path, jacp, qvel, mass_response, kp, kd, timestep, previous_segment=-1, previous_arc=0,
         force_min=-np.inf, force_max=np.inf, enabled=True):
    mass = np.asarray(mass_response)
    if mass.ndim != 3 or mass.dtype != np.float32 or not np.array_equal(mass, mass.swapaxes(1, 2)):
        raise ValueError('Expected a symmetric float32 inverse mass batch')
    nenv, nv = mass.shape[:2]

    def batch(value, *shape, dtype=np.float32):
        return np.broadcast_to(np.asarray(value, dtype), (nenv, *shape))

    path = np.asarray(path, np.float32)
    if path.ndim not in (2, 3) or path.shape[-2] < 2 or path.shape[-1] != 3:
        raise ValueError('Expected at least two 3D path points')
    if np.shape(jacp) != (nenv, nv, 3) or np.shape(qvel) != (nenv, nv):
        raise ValueError('Incompatible jacp or qvel shape')
    lower, upper = batch(force_min, nv), batch(force_max, nv)
    kp, kd, dt = batch(kp), batch(kd), batch(timestep)
    if (lower > upper).any() or (dt <= 0).any() or (kp < 0).any() or (kd < 0).any():
        raise ValueError('Expected ordered limits, positive timestep and nonnegative gains')
    inputs = (batch(xpos, 3), batch(path, *path.shape[-2:]), batch(jacp, nv, 3), batch(qvel, nv), mass,
              kp, kd, dt, batch(previous_segment, dtype=np.int32), batch(previous_arc), lower, upper,
              batch(enabled, dtype=bool))
    outputs = (np.empty(nenv, bool), np.empty(nenv, np.int32), np.empty(nenv, np.float32),
               *(np.empty((nenv, 3), np.float32) for _ in range(3)), np.empty(nenv, np.int32),
               *(np.empty((nenv, nv), np.float32) for _ in range(4)))
    return _Data(nenv, np.float32, *inputs, *outputs)


def step(*args, **kwargs):
    data = bind(*args, **kwargs)
    result = build(nv=data.qvel.shape[1], npoint=data.path.shape[1]).simulate(data)
    return PathResult(*(getattr(result, name) for name in BINDING.writes))
