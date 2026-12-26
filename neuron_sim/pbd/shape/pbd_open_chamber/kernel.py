"""Resident XPBD projection with runtime face and boundary incidence."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math.kernel import emit_cross, emit_dot3
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding

BINDING = Binding('pbd_open_chamber',
                  ('timestep', 'position', 'velocity', 'acceleration', 'inv_mass', 'rest_volume',
                   'compliance', 'triangles', 'rings', 'valid', 'constraint_valid'),
                  ('predicted_position', 'position', 'velocity', 'multiplier', 'volume', 'gradient', 'active'))


def _execute(slots, ops):
    for op, dest, left, right in ops:
        dst = conv._view(slots, dest)
        src = conv._view(slots, left)
        if op == 'ids':
            nisa.iota(dst=dst, pattern=[[0, dst.shape[1]], [0, 1], [1, dst.shape[3]]])
        elif op == 'match':
            ids = conv._view(slots, right)
            nisa.tensor_tensor(dst=dst, data1=src.broadcast(3, dst.shape[3]), data2=ids.broadcast(2, dst.shape[2]),
                               op=nl.equal, engine=nisa.vector_engine)
        elif op == 'spread':
            nisa.tensor_copy(dst=dst, src=src.broadcast(2, dst.shape[2]), engine=nisa.vector_engine)
        elif op == 'transpose':
            nisa.tensor_copy(dst=dst, src=src.permute((0, 1, 3, 2)), engine=nisa.vector_engine)
        elif op == 'weight':
            values = conv._view(slots, right).permute((0, 1, 3, 2)).broadcast(2, dst.shape[2])
            nisa.tensor_tensor(dst=dst, data1=src, data2=values, op=nl.multiply, engine=nisa.vector_engine)
        else:
            conv.execute_ops(slots, ((op, dest, left, right),))


def _op(cx, op, dst, src, other=None):
    cx.ops.append((op, dst.ref(), src.ref(), None if other is None else other.ref()))
    cx.instructions['GpSimd' if op == 'ids' else 'Vector'] += 1
    return dst


def _transpose(cx, src):
    return _op(cx, 'transpose', cx.temp(*src.shape[::-1]), src)


def _reduce(cx, column, op='sum_cols'):
    row = _transpose(cx, column)
    result = cx.temp(1, 1)
    cx.issue(op, result, row)
    cx.release(row)
    return result


def _apply(cx, matrix, vectors):
    result = cx.temp(matrix.shape[0], vectors.shape[1])
    terms = cx.temp(*matrix.shape)
    selected = cx.temp(*matrix.shape)
    for axis in range(vectors.shape[1]):
        _op(cx, 'weight', terms, matrix, vectors.cols(axis))
        cx.issue('fill', selected, selected, 0.)
        cx.issue('copy_if', selected, terms, matrix)
        cx.issue('sum_cols', result.cols(axis), selected)
    cx.release(terms)
    cx.release(selected)
    return result


def _incidence(cx, lengths):
    """Each virtual corner is a row of mean weights; its transpose is the chain rule."""
    fields = cx.fields
    triangles, rings = fields['triangles'], fields['rings']
    count = triangles.shape[0]
    particles = fields['valid'].shape[0]
    faces = count + sum(lengths)
    ids = cx.temp(1, particles, nl.int32)
    _op(cx, 'ids', ids, ids)
    corners = [cx.temp(faces, particles) for _ in range(3)]
    for axis, matrix in enumerate(corners):
        _op(cx, 'match', matrix.rows(0, count), triangles.cols(axis), ids)
    offset = 0
    for length in lengths:
        start = count + offset
        current = corners[1].rows(start, length)
        _op(cx, 'match', current, rings.rows(offset, length), ids)
        cx.issue('copy', corners[0].rows(start, length - 1), current.rows(1, length - 1))
        cx.issue('copy', corners[0].rows(start + length - 1, 1), current.rows(0, 1))
        members = _transpose(cx, current)
        weights = cx.temp(particles, 1)
        cx.issue('sum_cols', weights, members)
        cx.release(members)
        cx.issue('scale', weights, weights, 1. / length)
        center = _transpose(cx, weights)
        cx.release(weights)
        _op(cx, 'spread', corners[2].rows(start, length), center)
        cx.release(center)
        offset += length
    combined = cx.binary('add', corners[0], corners[1])
    cx.issue('add', combined, combined, corners[2])
    scatter = _transpose(cx, combined)
    cx.release(combined)
    degree = cx.temp(particles, 1)
    cx.issue('sum_cols', degree, scatter)
    unused = cx.binary('le', degree, 0.)
    cx.release(degree)
    ones = cx.binary('fill', unused, 1.)
    present = cx.select(fields['valid'], ones, unused)
    complete = _reduce(cx, present, 'min_cols')
    cx.release(present)
    active = cx.select(fields['constraint_valid'], complete, 0.)
    cx.release(complete)
    cx.issue('copy', fields['active'], active)
    used = cx.binary('sub', ones, unused)
    cx.release(ones)
    enabled = cx.binary('mul_rows', used, active)
    cx.release(used)
    cx.release(active)
    cx.release(unused)
    minima = cx.temp(count, 1)
    cx.issue('min_cols', minima, triangles)
    anchor = _reduce(cx, minima, 'min_cols')
    cx.release(minima)
    origin = _op(cx, 'match', cx.temp(1, particles), anchor, ids)
    cx.release(anchor)
    cx.release(ids)
    return corners, scatter, origin, enabled


def _geometry(cx, corners, scatter, origin, enabled):
    fields = cx.fields
    points = fields['position']
    local = cx.binary('fill', points, 0.)
    for axis in range(3):
        cx.issue('copy_if', local.cols(axis), points.cols(axis), enabled)
    anchor = _apply(cx, origin, local)
    shift = _op(cx, 'spread', cx.temp(*points.shape), anchor)
    cx.release(anchor)
    cx.issue('sub', local, local, shift)
    cx.release(shift)
    first, second, third = [_apply(cx, matrix, local) for matrix in corners]
    cx.release(local)
    cx.issue('sub', second, second, first)
    cx.issue('sub', third, third, first)
    normal = emit_cross(cx, second, third)
    cx.release(second)
    cx.release(third)
    flux = emit_dot3(cx, first, normal)
    cx.release(first)
    volume = _reduce(cx, flux)
    cx.release(flux)
    cx.issue('scale', fields['volume'], volume, 1. / 6)
    cx.release(volume)
    gradient = _apply(cx, scatter, normal)
    cx.release(normal)
    cx.issue('scale', fields['gradient'], gradient, 1. / 6)
    cx.release(gradient)


def _project(cx, weights, alpha, target):
    fields = cx.fields
    gradient, total = fields['gradient'], fields['multiplier']
    norm = emit_dot3(cx, gradient, gradient)
    cx.issue('mul', norm, norm, weights)
    response = _reduce(cx, norm)
    cx.release(norm)
    zero = cx.binary('fill', response, 0.)
    positive = cx.binary('greater', response, zero)
    cx.release(zero)
    cx.issue('add', response, response, alpha)
    safe = cx.select(positive, response, 1.)
    cx.release(response)
    residual = cx.binary('sub', target, fields['volume'])
    penalty = cx.binary('mul', alpha, total)
    cx.issue('sub', residual, residual, penalty)
    cx.release(penalty)
    quotient = emit_div(cx, residual, safe)
    cx.release(safe)
    cx.release(residual)
    change = cx.select(positive, quotient, 0.)
    cx.release(positive)
    cx.release(quotient)
    cx.issue('add', total, total, change)
    scale = cx.binary('mul_rows', weights, change)
    cx.release(change)
    magnitude = cx.binary('abs', scale)
    zero = cx.binary('fill', magnitude, 0.)
    moving = cx.binary('greater', magnitude, zero)
    cx.release(magnitude)
    cx.release(zero)
    for axis in range(3):
        column = fields['position'].cols(axis)
        update = cx.binary('mul', scale, gradient.cols(axis))
        cx.issue('add', update, column, update)
        cx.issue('copy_if', column, update, moving)
        cx.release(update)
    cx.release(moving)
    cx.release(scale)


def emit(cx, model, constants):
    lengths, iterations = model
    fields = cx.fields
    step, mass, valid = fields['timestep'], fields['inv_mass'], fields['valid']
    zero = cx.binary('fill', mass, 0.)
    positive = cx.binary('greater', mass, zero)
    cx.release(zero)
    dynamic = cx.select(valid, positive, 0.)
    cx.release(positive)
    predicted = fields['predicted_position']
    cx.issue('fill', predicted, predicted, 0.)
    for axis in range(3):
        original = fields['original_position'].cols(axis)
        advance = cx.binary('mul_rows', fields['acceleration'].cols(axis), step)
        cx.issue('add', advance, fields['initial_velocity'].cols(axis), advance)
        cx.issue('mul_rows', advance, advance, step)
        cx.issue('add', advance, original, advance)
        cx.issue('copy_if', predicted.cols(axis), original, valid)
        cx.issue('copy_if', predicted.cols(axis), advance, dynamic)
        cx.release(advance)
    cx.issue('copy', fields['position'], predicted)
    cx.issue('fill', fields['multiplier'], fields['multiplier'], 0.)
    geometry = _incidence(cx, lengths)
    weights = cx.select(geometry[-1], mass, 0.)
    target = cx.select(fields['active'], fields['rest_volume'], 0.)
    softness = cx.select(fields['active'], fields['compliance'], 0.)
    squared = cx.binary('mul', step, step)
    alpha = emit_div(cx, softness, squared)
    cx.release(squared)
    cx.release(softness)
    for iteration in range(iterations + 1):
        _geometry(cx, *geometry)
        if iteration < iterations:
            _project(cx, weights, alpha, target)
    corners, scatter, origin, enabled = geometry
    for tile in (*corners, scatter, origin, enabled, weights, target, alpha):
        cx.release(tile)
    delta = cx.binary('sub', fields['position'], fields['original_position'])
    duration = cx.temp(*delta.shape)
    for axis in range(3):
        _op(cx, 'spread', duration.cols(axis), step)
    speed = emit_div(cx, delta, duration, seed=lambda ctx, value: ctx.binary('recip_exact', value), steps=0)
    cx.release(delta)
    cx.release(duration)
    cx.issue('fill', fields['velocity'], fields['velocity'], 0.)
    for axis in range(3):
        cx.issue('copy_if', fields['velocity'].cols(axis), speed.cols(axis), dynamic)
    cx.release(speed)
    cx.release(dynamic)


def build(nparticle, nface, ring_lengths, iterations, G=1):
    """Specialize sizes only. Pack nonempty loops consecutively, without repeated endpoints."""
    lengths = tuple(length for length in ring_lengths if length)
    if any(type(size) is not int or size < 0 for size in (nparticle, nface, iterations, *lengths)):
        raise ValueError('expected nonnegative integer sizes')
    if not nface or nparticle < 3 or any(length < 3 for length in lengths) or sum(lengths) > nparticle:
        raise ValueError('invalid chamber dimensions')
    cx = conv.Context(G)
    scalars = ('timestep', 'rest_volume', 'compliance', 'constraint_valid', 'multiplier', 'volume', 'active')
    integers = ('triangles', 'rings', 'valid', 'constraint_valid', 'active')
    inputs = ('timestep', 'original_position', 'initial_velocity', *BINDING.reads[3:])
    for name in (*inputs, *BINDING.writes):
        rows = {'triangles': nface, 'rings': max(1, sum(lengths))}.get(name, 1 if name in scalars else nparticle)
        width = 1 if name in (*scalars, 'rings', 'valid', 'inv_mass') else 3
        cx.fields[name] = cx.temp(rows, width, nl.int32 if name in integers else nl.float32)
    emit(cx, (lengths, iterations), ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(inputs) + len(outputs)
    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError(f'{cx.slot_bytes} bytes per partition')

    @nki.jit
    def chamber(timestep, position, velocity, acceleration, inv_mass, rest_volume, compliance, triangles,
                rings, valid, constraint_valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((timestep, position, velocity, acceleration, inv_mass, rest_volume,
                                       compliance, triangles, rings, valid, constraint_valid)):
            nisa.dma_copy(dst=slots[index], src=field)
        _execute(slots, ops)
        result = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm) for index in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        return result[0], result[1], result[2], result[3], result[4], result[5], result[6]

    types = tuple(np.int32 if name in integers else np.float32 for name in inputs)
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       chamber, shapes[:len(inputs)], types)
