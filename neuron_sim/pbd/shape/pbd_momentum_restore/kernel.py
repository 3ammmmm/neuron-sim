"""Device-side constrained momentum recovery for independent particle snapshots."""

from collections import namedtuple
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math.kernel import emit_cross
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding

BINDING = Binding('pbd_momentum_restore',
                  ('position', 'velocity', 'mass', 'target_linear', 'target_angular', 'fixed', 'valid'),
                  ('center', 'linear_delta', 'angular_delta', 'response', 'inertia', 'rank', 'correction',
                   'velocity', 'linear_residual', 'angular_residual'))
MomentumRestore = namedtuple('MomentumRestore', BINDING.writes)


def _reduce(cx, tile, op='total'):
    result = cx.temp(1, 1)
    cx.ops.append((op, result.ref(), tile.ref(), None))
    cx.instructions['Vector'] += 1
    return result


def _scale(cx, tile, factor):
    result = cx.temp(*tile.shape)
    cx.ops.append(('stretch', result.ref(), tile.ref(), factor.ref()))
    cx.instructions['Vector'] += 1
    return result


def execute_ops(slots, ops):
    for instruction in ops:
        op, dest, left, right = instruction
        if op == 'total' or op == 'minimum':
            nisa.tensor_reduce(dst=conv._view(slots, dest), data=conv._view(slots, left), axis=(2, 3),
                               op=nl.add if op == 'total' else nl.minimum, engine=nisa.vector_engine)
        elif op == 'stretch':
            dst = conv._view(slots, dest)
            factor = conv._view(slots, right).broadcast(3, dst.shape[3])
            if factor.shape[2] != dst.shape[2]:
                factor = factor.broadcast(2, dst.shape[2])
            nisa.tensor_tensor(dst=dst, data1=conv._view(slots, left), data2=factor, op=nl.multiply,
                               engine=nisa.vector_engine)
        else:
            conv.execute_ops(slots, (instruction,))


def _dot(cx, left, right):
    product = cx.binary('mul', left, right)
    total = _reduce(cx, product)
    cx.release(product)
    return total


def _axpy(cx, dest, direction, factor, op='sub'):
    term = _scale(cx, direction, factor)
    cx.issue(op, dest, dest, term)
    cx.release(term)


def _geometry(cx, position, mass, active):
    total = _reduce(cx, mass)
    zero = cx.binary('fill', total, 0.)
    present = cx.binary('greater', total, zero)
    cx.release(zero)
    inverse = emit_recip_or(cx, total, present, 0.)
    center = cx.temp(1, 3)
    radius = cx.temp(*position.shape)
    ones = cx.binary('fill', mass, 1.)
    for axis in range(3):
        coord = position.cols(axis)
        masked = cx.select(active, coord, float('inf'))
        minimum = _reduce(cx, masked, 'minimum')
        origin = cx.select(present, minimum, 0.)
        local = _scale(cx, ones, origin)
        cx.issue('sub', local, coord, local)
        clean = cx.select(active, local, 0.)
        mean = _dot(cx, clean, mass)
        cx.issue('mul', mean, mean, inverse)
        cx.issue('add', center.cols(axis), origin, mean)
        _axpy(cx, clean, ones, mean)
        cx.issue('fill', radius.cols(axis), clean, 0.)
        cx.issue('copy_if', radius.cols(axis), clean, active)
        for tile in (masked, minimum, origin, local, clean, mean):
            cx.release(tile)
    for tile in (ones, total, present, inverse):
        cx.release(tile)
    return center, radius


def _deficit(cx, radius, speed, mass, active):
    momentum = cx.temp(*speed.shape)
    for axis in range(3):
        value = cx.select(active, speed.cols(axis), 0.)
        cx.issue('mul', momentum.cols(axis), value, mass)
        cx.release(value)
    angular = emit_cross(cx, radius, momentum)
    result = cx.temp(1, 6)
    for offset, current, name in ((0, momentum, 'target_linear'), (3, angular, 'target_angular')):
        for axis in range(3):
            total = _reduce(cx, current.cols(axis))
            cx.issue('sub', result.cols(offset + axis), cx.fields[name].cols(axis), total)
            cx.release(total)
        cx.release(current)
    return result


def _design(cx, radius, active):
    rows = [cx.binary('fill', radius, 0.) for _ in range(6)]
    for axis in range(3):
        head, tail = (axis + 1) % 3, (axis + 2) % 3
        free = rows[axis].cols(axis)
        cx.issue('copy', free, active)
        zero = cx.binary('fill', active, 0.)
        cx.issue('copy_if', free, zero, cx.fields['fixed'].cols(axis))
        cx.release(zero)
        cx.issue('mul', rows[3 + head].cols(axis), free, radius.cols(tail))
        negative = rows[3 + tail].cols(axis)
        cx.issue('mul', negative, free, radius.cols(head))
        cx.issue('neg', negative, negative)
    return rows


def _pivot(cx, direction, remaining, mass, norm):
    """Take the largest remaining angular row independently in each environment."""
    ones = cx.binary('fill', direction, 1.)
    for candidate in remaining:
        weighted = _scale(cx, candidate, mass)
        size = _dot(cx, candidate, weighted)
        larger = cx.binary('greater', size, norm)
        mask = _scale(cx, ones, larger)
        cx.issue('copy_if', norm, size, larger)
        saved = cx.binary('copy', direction)
        cx.issue('copy_if', direction, candidate, mask)
        cx.issue('copy_if', candidate, saved, mask)
        for tile in (weighted, size, larger, mask, saved):
            cx.release(tile)
    cx.release(ones)


def _solve(cx, rows, mass, delta):
    """Factor the free rows in the mass metric, then QR their images in momentum space."""
    response = cx.temp(6, 6)
    weighted = [_scale(cx, row, mass) for row in rows]
    largest = cx.temp(1, 1)
    cx.issue('fill', largest, largest, 0.)
    for index, row in enumerate(rows):
        for other in range(index + 1):
            value = _dot(cx, row, weighted[other])
            cx.issue('copy', response.rows(index, 1).cols(other), value)
            if index != other:
                cx.issue('copy', response.rows(other, 1).cols(index), value)
            else:
                larger = cx.binary('greater', value, largest)
                cx.issue('copy_if', largest, value, larger)
                cx.release(larger)
            cx.release(value)
    cutoff = cx.binary('scale', largest, (6 * 2.**-23)**2)
    cx.release(largest)
    rank = cx.binary('fill', cutoff, 0.)
    correction = cx.binary('fill', rows[0], 0.)
    basis = []
    for index, direction in enumerate(rows):
        remaining = rows[index + 1:]
        normal = _scale(cx, direction, mass)
        norm = _dot(cx, direction, normal)
        if index >= 3 and remaining:
            _pivot(cx, direction, remaining, mass, norm)
            cx.release(normal)
            normal = _scale(cx, direction, mass)
        keep = cx.binary('greater', norm, cutoff)
        cx.issue('add', rank, rank, keep)
        if remaining:
            inverse = emit_recip_or(cx, norm, keep, 0.)
            for rest in remaining:
                factor = _dot(cx, normal, rest)
                cx.issue('mul', factor, factor, inverse)
                _axpy(cx, rest, direction, factor)
                cx.release(factor)
            cx.release(inverse)
        cx.release(normal)
        cx.release(norm)
        image = cx.temp(1, 6)
        for axis, source in enumerate(weighted):
            value = _dot(cx, source, direction)
            cx.issue('copy', image.cols(axis), value)
            cx.release(value)
        for previous, vector, reciprocal in basis:
            factor = _dot(cx, previous, image)
            cx.issue('mul', factor, factor, reciprocal)
            _axpy(cx, image, previous, factor)
            _axpy(cx, direction, vector, factor)
            cx.release(factor)
        length = _dot(cx, image, image)
        reciprocal = emit_recip_or(cx, length, keep, 0.)
        basis.append((image, direction, reciprocal))
        factor = _dot(cx, image, delta)
        cx.issue('mul', factor, factor, reciprocal)
        _axpy(cx, correction, direction, factor, 'add')
        for tile in (factor, length, keep):
            cx.release(tile)
    for tile in (*weighted, cutoff):
        cx.release(tile)
    for triple in basis:
        for tile in triple:
            cx.release(tile)
    return response, rank, correction


def emit(cx, model, constants):
    fields = cx.fields
    mass = cx.select(fields['valid'], fields['mass'], 0.)
    zero = cx.binary('fill', mass, 0.)
    active = cx.binary('greater', mass, zero)
    cx.release(zero)
    center, radius = _geometry(cx, fields['position'], mass, active)
    speed = cx.binary('fill', radius, 0.)
    for axis in range(3):
        cx.issue('copy_if', speed.cols(axis), fields['velocity'].cols(axis), fields['valid'])
    delta = _deficit(cx, radius, speed, mass, active)
    response, count, correction = _solve(cx, _design(cx, radius, active), mass, delta)
    rank = cx.temp(1, 1, nl.int32)
    cx.issue('copy', rank, count)
    cx.release(count)
    restored = cx.binary('add', speed, correction)
    unchanged = cx.binary('abs', correction)
    cx.issue('le', unchanged, unchanged, 0.)
    cx.issue('copy_if', restored, speed, unchanged)
    residual = _deficit(cx, radius, restored, mass, active)
    for tile in (mass, active, radius, speed, unchanged):
        cx.release(tile)
    outputs = (center, cx.binary('copy', delta.cols(0, 3)), cx.binary('copy', delta.cols(3, 3)), response,
               cx.binary('copy', response.rows(3, 3).cols(3, 3)), rank, correction, restored,
               cx.binary('copy', residual.cols(0, 3)), cx.binary('copy', residual.cols(3, 3)))
    cx.release(delta)
    cx.release(residual)
    fields.update(zip(BINDING.writes, outputs, strict=True))


def build(m, G=1):
    """Specialize only on the particle capacity and environments per partition."""
    cx = conv.Context(G)
    for name in BINDING.reads:
        rows = 1 if name.startswith('target_') else m
        width = 1 if name in ('mass', 'valid') else 3
        cx.fields[name] = cx.temp(rows, width, nl.int32 if name in ('fixed', 'valid') else nl.float32)
    emit(cx, m, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)

    @nki.jit
    def restore_kernel(position, velocity, mass, target_linear, target_angular, fixed, valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((position, velocity, mass, target_linear, target_angular, fixed, valid)):
            nisa.dma_copy(dst=slots[index], src=field)
        execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm) for index in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        return (result[0], result[1], result[2], result[3], result[4], result[5], result[6], result[7],
                result[8], result[9])

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       restore_kernel, shapes[:7], (np.float32,) * 5 + (np.int32,) * 2)


def pbd_momentum_restore(position, velocity, mass, target_linear, target_angular, fixed, valid):
    arrays = (position, velocity, mass, target_linear, target_angular)
    if any(array.dtype != np.float32 for array in arrays):
        raise TypeError('expected float32 particle state and targets')
    if position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape:
        raise ValueError('expected matching (E,P,3) vectors')
    nenv, particles = position.shape[:2]
    if target_linear.shape != (nenv, 3) or target_angular.shape != (nenv, 3):
        raise ValueError('expected (E,3) targets')
    if mass.shape != (nenv, particles) or valid.shape != mass.shape or valid.dtype != np.bool_:
        raise ValueError('expected (E,P) mass and boolean validity')
    if fixed.dtype != np.bool_ or fixed.shape not in (mass.shape, position.shape):
        raise ValueError('expected boolean particle or component locks')
    if not np.isfinite(mass[valid]).all() or (mass[valid] < 0).any():
        raise ValueError('valid mass must be finite and nonnegative')
    if fixed.ndim == 2:
        fixed = np.broadcast_to(fixed[..., None], position.shape)
    if not particles:
        position, velocity, mass, fixed, valid = (np.pad(array, [(0, 0), (0, 1)] + [(0, 0)] * (array.ndim - 2))
                                                  for array in (position, velocity, mass, fixed, valid))
    kernel = build(max(particles, 1))
    data = SimpleNamespace(nenv=nenv, position=position, velocity=velocity, mass=mass, fixed=fixed, valid=valid,
                           target_linear=target_linear, target_angular=target_angular)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    shapes = ((3,), (3,), (3,), (6, 6), (3, 3), (), position.shape[1:], position.shape[1:], (3,), (3,))
    values = []
    for index, shape in enumerate(shapes):
        value = (np.concatenate([batch[index] for batch in batches]).reshape(-1, *shape)[:nenv] if batches
                 else np.empty((0, *shape), np.float32))
        if index in (6, 7):
            value = value[:, :particles]
        values.append(value.astype(np.int64) if index == 5 else value)
    return MomentumRestore(*values)
