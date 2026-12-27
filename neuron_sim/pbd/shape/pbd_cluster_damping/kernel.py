"""Mass-weighted rigid velocity fitting and simultaneous cluster damping."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math.kernel import emit_cross, emit_dot3
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding


class ClusterDamping(NamedTuple):
    center: np.ndarray
    center_velocity: np.ndarray
    angular_momentum: np.ndarray
    angular_velocity: np.ndarray
    reaction_impulse: np.ndarray
    velocity: np.ndarray


BINDING = Binding('pbd_cluster_damping', ('position', 'initial_velocity', 'mass', 'fixed', 'valid', 'damping'),
                  ClusterDamping._fields)


def execute_ops(slots, ops):
    for op, dest, left, right in ops:
        if op in ('transpose', 'expand'):
            src = conv._view(slots, left)
            dst = conv._view(slots, dest)
            if op == 'transpose':
                src = src.permute((0, 1, 3, 2))
            else:
                src = src.broadcast(3, dst.shape[3])
            nisa.tensor_copy(dst=dst, src=src, engine=nisa.vector_engine)
        else:
            conv.execute_ops(slots, ((op, dest, left, right),))


def _reshape(cx, src, width=None):
    dst = cx.temp(*(src.shape[::-1] if width is None else (src.shape[0], width)))
    cx.ops.append(('transpose' if width is None else 'expand', dst.ref(), src.ref(), None))
    cx.instructions['Vector'] += 1
    return dst


def _reduce(cx, values, op='sum_cols'):
    result = cx.temp(values.shape[0], 1)
    cx.issue(op, result, values)
    return result


def _node_sum(cx, values):
    transposed = _reshape(cx, values)
    total = _reduce(cx, transposed)
    cx.release(transposed)
    return total


def _center(cx, source, target, members, weights, occupied, inverse):
    offsets = []
    for axis in range(3):
        row = _reshape(cx, source.cols(axis))
        values = cx.binary('mul_rows', members, row)
        cx.release(row)
        masked = cx.select(members, values, float('inf'))
        minimum = _reduce(cx, masked, 'min_cols')
        cx.release(masked)
        origin = cx.select(occupied, minimum, 0.)
        cx.release(minimum)
        spread = _reshape(cx, origin, members.shape[1])
        cx.issue('sub', values, values, spread)
        cx.release(spread)
        product = cx.binary('mul', weights, values)
        total = _reduce(cx, product)
        cx.release(product)
        cx.issue('mul', target.cols(axis), total, inverse)
        cx.release(total)
        mean = _reshape(cx, target.cols(axis), members.shape[1])
        cx.issue('sub', values, values, mean)
        cx.release(mean)
        cx.issue('add', target.cols(axis), target.cols(axis), origin)
        cx.release(origin)
        cx.issue('mul', values, values, members)
        offsets.append(values)
    return offsets


def _cross_component(cx, left, right, axis):
    first, second = (axis + 1) % 3, (axis + 2) % 3
    result = cx.binary('mul', left[first], right[second])
    other = cx.binary('mul', left[second], right[first])
    cx.issue('sub', result, result, other)
    cx.release(other)
    return result


def _spin(cx, weights, radius, relative):
    """Normalize inertia by the second moment trace; rank two is a projector."""
    momentum, spin = (cx.fields[name] for name in ('angular_momentum', 'angular_velocity'))
    weighted = [cx.binary('mul', weights, component) for component in radius]
    rows = [cx.temp(*spin.shape) for _ in range(3)]
    for axis, row in enumerate(rows):
        torque = _cross_component(cx, weighted, relative, axis)
        cx.issue('sum_cols', momentum.cols(axis), torque)
        cx.release(torque)
        for col in range(axis + 1):
            product = cx.binary('mul', radius[axis], weighted[col])
            cx.issue('sum_cols', row.cols(col), product)
            cx.release(product)
            if axis != col:
                cx.issue('copy', rows[col].cols(axis), row.cols(col))
    for tile in weighted:
        cx.release(tile)
    trace = cx.binary('add', rows[0].cols(0), rows[1].cols(1))
    cx.issue('add', trace, trace, rows[2].cols(2))
    positive = cx.binary('ge', trace, 2.**-126)
    inverse = emit_recip_or(cx, trace, positive, 0., exact=True)
    cx.release(positive)
    for axis, row in enumerate(rows):
        cx.issue('neg', row, row)
        cx.issue('add', row.cols(axis), trace, row.cols(axis))
        for col in range(3):
            cx.issue('mul', row.cols(col), row.cols(col), inverse)
    cx.release(trace)
    cofactors = [emit_cross(cx, rows[(axis + 1) % 3], rows[(axis + 2) % 3]) for axis in range(3)]
    determinant = emit_dot3(cx, rows[0], cofactors[0])
    full = cx.binary('ge', determinant, 3 * 2.**-23)
    reciprocal = emit_recip_or(cx, determinant, full, 0., exact=True)
    cx.release(determinant)
    for axis, (row, cofactor) in enumerate(zip(rows, cofactors, strict=True)):
        projected = emit_dot3(cx, row, momentum)
        solution = emit_dot3(cx, cofactor, momentum)
        cx.issue('mul', solution, solution, reciprocal)
        cx.issue('copy_if', projected, solution, full)
        cx.issue('mul', spin.cols(axis), projected, inverse)
        for tile in (row, cofactor, projected, solution):
            cx.release(tile)
    for tile in (inverse, full, reciprocal):
        cx.release(tile)


def _fraction(cx, members, count):
    active = cx.binary('ge', count, 2.)
    incidence = _reshape(cx, active, members.shape[1])
    cx.issue('mul', incidence, incidence, members)
    degree = _node_sum(cx, incidence)
    row = _reshape(cx, degree)
    cx.release(degree)
    cx.issue('mul_rows', incidence, incidence, row)
    cx.release(row)
    cx.issue('neg', incidence, incidence)
    maximum = _reduce(cx, incidence, 'min_cols')
    cx.release(incidence)
    cx.issue('neg', maximum, maximum)
    scale = emit_recip_or(cx, maximum, active, 0., exact=True)
    cx.release(maximum)
    cx.release(active)
    cx.issue('mul_rows', scale, scale, cx.fields['damping'])
    result = _reshape(cx, scale, members.shape[1])
    cx.release(scale)
    return result


def emit(cx, model, constants):
    fields = cx.fields
    valid, fixed = fields['valid'], fields['fixed']
    ones = cx.binary('fill', valid, 1.)
    enabled = cx.select(valid, ones, 0.)
    cx.issue('fill', ones, ones, 0.)
    moving = cx.select(fixed, ones, enabled)
    cx.release(ones)
    mass = cx.select(valid, fields['mass'], 0.)
    position = cx.temp(*fields['position'].shape)
    speed = fields['velocity']
    for src, dst, mask in ((fields['position'], position, valid), (fields['initial_velocity'], speed, moving)):
        cx.issue('fill', dst, dst, 0.)
        for axis in range(3):
            cx.issue('copy_if', dst.cols(axis), src.cols(axis), mask)
    members = cx.temp(*model.shape)
    cx.issue('fill', members, members, 0.)
    validity = _reshape(cx, enabled)
    cx.release(enabled)
    for cluster, membership in enumerate(model):
        for _, start, length in conv._runs(np.flatnonzero(membership)):
            cx.issue('copy', members.rows(cluster, 1).cols(start, length), validity.cols(start, length))
    cx.release(validity)
    row = _reshape(cx, mass)
    weights = cx.binary('mul_rows', members, row)
    cx.release(row)
    count = _reduce(cx, members)
    occupied = cx.binary('ge', count, 1.)
    total = _reduce(cx, weights)
    inverse = emit_recip_or(cx, total, occupied, 0., exact=True)
    cx.release(total)
    radius = _center(cx, position, fields['center'], members, weights, occupied, inverse)
    relative = _center(cx, speed, fields['center_velocity'], members, weights, occupied, inverse)
    for tile in (position, inverse, occupied):
        cx.release(tile)
    _spin(cx, weights, radius, relative)
    cx.release(weights)
    fraction = _fraction(cx, members, count)
    cx.release(count)
    cx.release(members)
    spin = [_reshape(cx, fields['angular_velocity'].cols(axis), model.shape[1]) for axis in range(3)]
    support = cx.select(fixed, mass, 0.)
    cx.release(mass)
    for axis in range(3):
        rotation = _cross_component(cx, spin, radius, axis)
        internal = relative[axis]
        cx.issue('sub', internal, internal, rotation)
        cx.release(rotation)
        cx.issue('mul', internal, internal, fraction)
        change = _node_sum(cx, internal)
        cx.issue('neg', change, change)
        cx.issue('mul', fields['reaction_impulse'].cols(axis), support, change)
        updated = cx.binary('add', speed.cols(axis), change)
        magnitude = cx.binary('mask_bits', change, 0x7fffffff)
        commit = cx.select(moving, magnitude, 0.)
        cx.issue('copy_if', speed.cols(axis), updated, commit)
        for tile in (updated, change, magnitude, commit):
            cx.release(tile)
    for tile in (*spin, *radius, *relative, fraction, support, moving):
        cx.release(tile)


def build(membership, G=1):
    if membership.ndim != 2 or membership.dtype != np.bool_ or not all(membership.shape):
        raise ValueError('expected nonempty boolean (C,P) membership')
    clusters, particles = membership.shape
    cx = conv.Context(G)
    for name in (*BINDING.reads, *BINDING.writes):
        rows = clusters if name in BINDING.writes[:4] else particles
        width = 1 if name in ('mass', 'fixed', 'valid', 'damping') else 3
        dtype = nl.int32 if name in ('fixed', 'valid') else nl.float32
        cx.fields[name] = cx.temp(1 if name == 'damping' else rows, width, dtype)
    emit(cx, membership, ())
    shapes, ops, dtypes = tuple(cx.shapes), tuple(cx.ops), tuple(cx.dtypes)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)
    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {conv.CAPACITY}')

    @nki.jit
    def cluster_kernel(position, initial_velocity, mass, fixed, valid, damping):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, field in enumerate((position, initial_velocity, mass, fixed, valid, damping)):
            nisa.dma_copy(dst=slots[index], src=field)
        execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm) for index in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        return result[0], result[1], result[2], result[3], result[4], result[5]

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       cluster_kernel, shapes[:len(BINDING.reads)], (np.float32,) * 3 + (np.int32,) * 2 + (np.float32,))


def pbd_cluster_damping(position, velocity, mass, membership, fixed, valid, damping):
    if any(array.dtype != np.float32 for array in (position, velocity, mass)):
        raise TypeError('expected float32 inputs')
    if position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape:
        raise ValueError('expected matching (E,P,3) vectors')
    if mass.shape != position.shape[:2] or any(mask.shape != mass.shape or mask.dtype != np.bool_
                                               for mask in (fixed, valid)):
        raise ValueError('expected (E,P) mass and boolean masks')
    if membership.ndim != 2 or membership.shape[1] != mass.shape[1] or membership.dtype != np.bool_:
        raise ValueError('expected boolean (C,P) membership')
    valid_mass = mass[valid]
    if not (np.isfinite(valid_mass) & (valid_mass > 0)).all():
        raise ValueError('valid nodes require finite positive mass')
    if np.ndim(damping) or not 0 <= damping <= 1:
        raise ValueError('expected scalar damping in [0,1]')
    nenv, particles = mass.shape
    if not nenv or not particles:
        return ClusterDamping(*(np.zeros((nenv, len(membership), 3), np.float32) for _ in range(4)),
                              np.empty_like(velocity), np.empty_like(velocity))
    kernel = build(membership if len(membership) else np.zeros((1, particles), bool))
    data = SimpleNamespace(nenv=nenv, position=position, initial_velocity=velocity, mass=mass, fixed=fixed,
                           valid=valid, damping=np.broadcast_to(np.float32(damping), (nenv,)))
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    return ClusterDamping(*(np.concatenate(parts)[:nenv, 0, :len(membership) if index < 4 else particles]
                            for index, parts in enumerate(zip(*batches, strict=True))))
