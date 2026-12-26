"""Resident mass-weighted cluster fits and simultaneous XPBD projection."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math.kernel import (
    _join,
    _normalize_quat,
    _release,
    _scale,
    emit_cross,
    emit_mat_vec,
    emit_quat_to_mat,
)
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding


class OverlapStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray


BINDING = Binding('pbd_overlap_clusters',
                  ('timestep', 'position', 'velocity', 'acceleration', 'mass', 'rest_position',
                   'member_weight', 'compliance', 'fixed', 'valid'),
                  (*OverlapStep._fields, 'rotation', 'solvable', 'target'))
_PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))


def _zeros(cx, rows, width=1):
    result = cx.temp(rows, width)
    cx.issue('fill', result, result, 0.)
    return result


def _positive(cx, value):
    zero = _zeros(cx, *value.shape)
    result = cx.binary('greater', value, zero)
    cx.release(zero)
    return result


def _safe_inverse(cx, value):
    positive = _positive(cx, value)
    safe = cx.select(positive, value, 1.)
    inverse = emit_recip(cx, safe)
    _release(cx, positive, safe)
    return inverse


def _max_abs(cx, entries):
    result = cx.binary('abs', entries[0])
    for entry in entries[1:]:
        magnitude = cx.binary('abs', entry)
        larger = cx.binary('greater', magnitude, result)
        cx.issue('copy_if', result, magnitude, larger)
        _release(cx, magnitude, larger)
    return result


def _plane(cx, gap, cross):
    norm = cx.binary('mul', gap, gap)
    square = cx.binary('mul', cross, cross)
    cx.issue('add', norm, norm, square)
    positive = _positive(cx, norm)
    safe = cx.select(positive, norm, 1.)
    inverse = emit_rsqrt(cx, safe)
    cx.issue('mul', safe, safe, inverse)
    negative = cx.binary('signbit', gap)
    opposite = cx.binary('neg', safe)
    cx.issue('copy_if', safe, opposite, negative)
    cx.issue('add', safe, gap, safe)
    reciprocal = emit_recip(cx, safe)
    tangent = cx.binary('mul', cross, reciprocal)
    cx.issue('mul', square, tangent, tangent)
    cx.issue('offset', square, square, 1.)
    cosine = emit_rsqrt(cx, square)
    sine = cx.binary('mul', cosine, tangent)
    _release(cx, norm, square, positive, safe, inverse, negative, opposite, reciprocal)
    return tangent, cosine, sine


def _rotate_pair(cx, left, right, cosine, sine):
    first = cx.binary('mul', left, cosine)
    second = cx.binary('mul', right, sine)
    cx.issue('sub', first, first, second)
    cx.issue('mul', second, right, cosine)
    cx.issue('mul', left, left, sine)
    cx.issue('add', right, left, second)
    cx.issue('copy', left, first)
    _release(cx, first, second)


def _rotation(cx, moment):
    """Cyclic Jacobi, storing one triangle and rotating the basis by columns."""
    trace = cx.binary('add', moment[0], moment[4])
    cx.issue('add', trace, trace, moment[8])
    diag = [trace]
    edges = {}
    for axis in range(3):
        value = cx.binary('scale', moment[4 * axis], 2.)
        cx.issue('sub', value, value, trace)
        diag.append(value)
        head, tail = (axis + 2) % 3, (axis + 1) % 3
        lower, upper = moment[3 * head + tail], moment[3 * tail + head]
        edges[0, axis + 1] = cx.binary('sub', lower, upper)
        edges[min(head, tail) + 1, max(head, tail) + 1] = cx.binary('add', lower, upper)
    basis = [[cx.binary('fill', trace, float(row == col)) for col in range(4)] for row in range(4)]
    resolution = _max_abs(cx, [*diag, *edges.values()])
    cx.issue('scale', resolution, resolution, 2.**-46)
    for _ in range(5):
        for left, right in _PAIRS:
            pivot = edges[left, right]
            for value in (diag[left], diag[right], pivot):
                magnitude = cx.binary('abs', value)
                keep = cx.binary('greater', magnitude, resolution)
                cx.issue('mul', value, value, keep)
                _release(cx, magnitude, keep)
            gap = cx.binary('sub', diag[right], diag[left])
            cross = cx.binary('scale', pivot, 2.)
            tangent, cosine, sine = _plane(cx, gap, cross)
            cx.issue('mul', tangent, tangent, pivot)
            cx.issue('sub', diag[left], diag[left], tangent)
            cx.issue('add', diag[right], diag[right], tangent)
            cx.issue('fill', pivot, pivot, 0.)
            for row in range(4):
                if row not in (left, right):
                    _rotate_pair(cx, edges[min(row, left), max(row, left)],
                                 edges[min(row, right), max(row, right)], cosine, sine)
                _rotate_pair(cx, basis[row][left], basis[row][right], cosine, sine)
            _release(cx, gap, cross, tangent, cosine, sine)
    for col in range(1, 4):
        better = cx.binary('greater', diag[col], diag[0])
        cx.issue('copy_if', diag[0], diag[col], better)
        for row in basis:
            cx.issue('copy_if', row[0], row[col], better)
        cx.release(better)
    quat = _join(cx, *(row[0] for row in basis))
    unit = _normalize_quat(cx, quat)
    result = emit_quat_to_mat(cx, unit)
    _release(cx, quat, unit, resolution, *diag, *edges.values())
    for row in basis:
        _release(cx, *row)
    return result


def _fit(cx, indices, masses, offsets, projected, enough):
    count = enough.shape[0]
    center = _zeros(cx, count, 3)
    points = []
    for nodes, mass in zip(indices, masses, strict=True):
        point = conv.gather_static(cx, projected, nodes)
        points.append(point)
        term = _scale(cx, mass, point)
        cx.issue('add', center, center, term)
        cx.release(term)
    moment = [_zeros(cx, count) for _ in range(9)]
    for point, offset, mass in zip(points, offsets, masses, strict=True):
        cx.issue('sub', point, point, center)
        weighted = _scale(cx, mass, offset)
        for index, entry in enumerate(moment):
            term = cx.binary('mul', point.cols(index // 3), weighted.cols(index % 3))
            cx.issue('add', entry, entry, term)
            cx.release(term)
        _release(cx, point, weighted)
    scale = _max_abs(cx, moment)
    inverse = _safe_inverse(cx, scale)
    for entry in moment:
        cx.issue('mul', entry, entry, inverse)
    rows = [_join(cx, *moment[start:start + 3]) for start in (0, 3, 6)]
    minors = [emit_cross(cx, row, rows[index - 1]) for index, row in enumerate(rows)]
    rank = _max_abs(cx, [minor.cols(axis) for minor in minors for axis in range(3)])
    cutoff = cx.binary('fill', rank, 2.**-23)
    solvable = cx.binary('greater', rank, cutoff)
    cx.issue('mul', solvable, solvable, enough)
    for entry in moment:
        cx.issue('mul', entry, entry, solvable)
    rotation = _rotation(cx, moment)
    _release(cx, scale, inverse, *moment, *rows, *minors, rank, cutoff)
    return center, rotation, solvable


def _reference(cx, membership, mass, rest):
    groups = [np.flatnonzero(row) for row in membership]
    count = len(groups)
    total = _zeros(cx, count)
    number = _zeros(cx, count)
    indices, masses, offsets = [], [], []
    for slot in range(max(map(len, groups))):
        nodes = [int(group[slot]) if slot < len(group) else 0 for group in groups]
        indices.append(nodes)
        weight = conv.gather_static(cx, mass, nodes)
        for cluster, group in enumerate(groups):
            if slot >= len(group):
                pad = weight.rows(cluster, 1)
                cx.issue('fill', pad, pad, 0.)
        active = _positive(cx, weight)
        cx.issue('add', number, number, active)
        cx.release(active)
        cx.issue('add', total, total, weight)
        masses.append(weight)
    enough = cx.binary('ge', number, 3.)
    inverse = _safe_inverse(cx, total)
    center = _zeros(cx, count, 3)
    for nodes, weight in zip(indices, masses, strict=True):
        cx.issue('mul', weight, weight, inverse)
        point = conv.gather_static(cx, rest, nodes)
        offsets.append(point)
        term = _scale(cx, weight, point)
        cx.issue('add', center, center, term)
        cx.release(term)
    for point in offsets:
        cx.issue('sub', point, point, center)
    _release(cx, total, number, inverse, center)
    return indices, masses, offsets, enough


def _blend(cx, membership, offsets, center, rotation, solvable, dynamic, previous):
    particles = membership.shape[1]
    target = _zeros(cx, particles, 3)
    total = _zeros(cx, particles)
    changed = _zeros(cx, particles)
    weights = cx.fields['member_weight']
    groups = [np.flatnonzero(row) for row in membership]
    for slot, offset in enumerate(offsets):
        goal = emit_mat_vec(cx, rotation, offset)
        cx.issue('add', goal, goal, center)
        for cluster, group in enumerate(groups):
            if slot >= len(group):
                continue
            node = int(group[slot])
            eligible = cx.binary('mul', dynamic.rows(node, 1), solvable.rows(cluster, 1))
            weight = cx.select(eligible, weights.rows(cluster, 1).cols(node), 0.)
            active = _positive(cx, weight)
            key = cluster, node
            if key in previous:
                diff = cx.binary('sub', previous[key], active)
                cx.issue('abs', diff, diff)
                flag = changed.rows(node, 1)
                cx.issue('add', flag, flag, diff)
                _release(cx, diff, previous[key])
            previous[key] = active
            denominator = total.rows(node, 1)
            cx.issue('add', denominator, denominator, weight)
            term = _scale(cx, weight, goal.rows(cluster, 1))
            value = target.rows(node, 1)
            cx.issue('add', value, value, term)
            _release(cx, eligible, weight, term)
        cx.release(goal)
    inverse = _safe_inverse(cx, total)
    result = _scale(cx, inverse, target)
    active = _positive(cx, total)
    _release(cx, target, total, inverse)
    return result, active, changed


def _masked(cx, mask, vector):
    result = _zeros(cx, *vector.shape)
    for axis in range(3):
        cx.issue('copy_if', result.cols(axis), vector.cols(axis), mask)
    return result


def emit(cx, model, constants):
    membership, iterations = model
    clusters, particles = membership.shape
    fields = cx.fields
    valid = fields['valid']
    one = cx.binary('fill', fields['mass'], 1.)
    mobile = cx.select(fields['fixed'], one, 0.)
    cx.issue('sub', mobile, one, mobile)
    dynamic = cx.select(valid, mobile, 0.)
    mass = cx.select(valid, fields['mass'], 0.)
    rest = _masked(cx, valid, fields['rest_position'])
    original = _masked(cx, valid, fields['position'])
    step = cx.binary('mul_rows', one, fields['timestep'])
    speed = _scale(cx, step, fields['acceleration'])
    cx.issue('add', speed, speed, fields['velocity'])
    motion = _scale(cx, step, speed)
    cx.issue('add', motion, original, motion)
    predicted = cx.binary('copy', original)
    for axis in range(3):
        cx.issue('copy_if', predicted.cols(axis), motion.cols(axis), dynamic)
    fields['predicted_position'] = predicted
    projected = cx.binary('copy', predicted)
    multiplier = _zeros(cx, particles, 3)
    inverse = _safe_inverse(cx, mass)
    square = cx.binary('mul', step, step)
    factor = emit_recip(cx, square)
    alpha = cx.select(dynamic, fields['compliance'], 0.)
    cx.issue('mul', alpha, alpha, factor)
    denominator = cx.binary('add', inverse, alpha)
    response = emit_recip(cx, denominator)
    _release(cx, one, mobile, speed, motion, square, factor, denominator)
    indices, masses, offsets, enough = _reference(cx, membership, mass, rest)
    previous = {}
    for iteration in range(iterations):
        center, rotation, solvable = _fit(cx, indices, masses, offsets, projected, enough)
        target, active, changed = _blend(cx, membership, offsets, center, rotation, solvable, dynamic, previous)
        reset = _positive(cx, changed)
        zero = _zeros(cx, particles)
        for axis in range(3):
            cx.issue('copy_if', multiplier.cols(axis), zero, reset)
        residual = cx.binary('sub', target, projected)
        penalty = _scale(cx, alpha, multiplier)
        cx.issue('sub', residual, residual, penalty)
        change = _scale(cx, response, residual)
        delta = _masked(cx, active, change)
        cx.issue('add', multiplier, multiplier, delta)
        update = _scale(cx, inverse, delta)
        cx.issue('add', update, projected, update)
        for axis in range(3):
            cx.issue('copy_if', projected.cols(axis), update.cols(axis), active)
        _release(cx, center, active, changed, reset, zero, residual, penalty, change, delta, update)
        if iteration + 1 < iterations:
            _release(cx, rotation, solvable, target)
    if not iterations:
        rotation, solvable, target = _zeros(cx, clusters, 9), _zeros(cx, clusters), _zeros(cx, particles, 3)
    mask = cx.temp(clusters, 1, nl.int32)
    cx.issue('copy', mask, solvable)
    difference = cx.binary('sub', projected, original)
    rate = emit_recip(cx, step, seed=lambda context, value: context.binary('recip_exact', value), steps=0)
    recovered = _scale(cx, rate, difference)
    fields.update(position=projected, velocity=_masked(cx, dynamic, recovered), multiplier=multiplier,
                  rotation=rotation, solvable=mask, target=target)
    _release(cx, dynamic, mass, rest, original, step, inverse, alpha, response, *masses, *offsets, enough,
             *previous.values(), solvable, difference, rate, recovered)


def build(membership, G=1, *, iterations=1):
    """Specialize only the shared incidence table and the projection count."""
    membership = np.asarray(membership)
    if membership.ndim != 2 or membership.dtype != np.bool_ or not membership.shape[1]:
        raise ValueError('expected boolean (C,P) membership with P > 0')
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    if not len(membership):
        membership = np.zeros((1, membership.shape[1]), bool)
    clusters, particles = membership.shape
    cx = conv.Context(G)
    for name in BINDING.reads:
        if name == 'timestep':
            cx.fields[name] = cx.temp(1, 1)
        elif name == 'member_weight':
            cx.fields[name] = cx.temp(clusters, particles)
        else:
            width = 3 if name in ('position', 'velocity', 'acceleration', 'rest_position') else 1
            dtype = nl.int32 if name in ('fixed', 'valid') else nl.float32
            cx.fields[name] = cx.temp(particles, width, dtype)
    emit(cx, (membership, iterations), ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    inputs = len(BINDING.reads)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += inputs + len(outputs)

    @nki.jit
    def overlap_kernel(timestep, position, velocity, acceleration, mass, rest_position, member_weight,
                       compliance, fixed, valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((timestep, position, velocity, acceleration, mass, rest_position,
                                       member_weight, compliance, fixed, valid)):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       overlap_kernel, shapes[:inputs], (np.float32,) * 8 + (np.int32,) * 2)


def pack(timestep, position, velocity, acceleration, mass, rest_position, membership, member_weight,
         compliance, fixed, valid):
    """Pack shared parameters without deriving any fit or projection on the host."""
    nenv, particles = mass.shape
    if any(array.dtype != np.float32 for array in (position, velocity, acceleration, mass, rest_position,
                                                   member_weight, compliance)):
        raise TypeError('expected float32 inputs')
    if any(array.shape != (nenv, particles, 3) for array in (position, velocity, acceleration, rest_position)):
        raise ValueError('expected (E,P,3) vectors')
    if compliance.shape != mass.shape or any(mask.shape != mass.shape or mask.dtype != np.bool_
                                             for mask in (fixed, valid)):
        raise ValueError('expected (E,P) compliance and boolean masks')
    if membership.shape[1] != particles or member_weight.shape not in (membership.shape, (nenv, *membership.shape)):
        raise ValueError('expected (C,P) or (E,C,P) weights')
    step = np.asarray(timestep, np.float32)
    if step.ndim or not np.isfinite(step) or step <= 0:
        raise ValueError('expected finite positive timestep')
    weights = np.broadcast_to(member_weight, (nenv, *membership.shape))
    if not (np.isfinite(mass[valid]) & (mass[valid] > 0)).all():
        raise ValueError('expected finite positive mass')
    if not (np.isfinite(compliance[valid]) & (compliance[valid] >= 0)).all():
        raise ValueError('expected finite nonnegative compliance')
    members = weights[valid[:, None] & membership]
    if not (np.isfinite(members) & (members >= 0)).all():
        raise ValueError('expected finite nonnegative member weights')
    if not len(membership):
        weights = np.zeros((nenv, 1, particles), np.float32)
    return SimpleNamespace(nenv=nenv, timestep=np.broadcast_to(step, (nenv,)), position=position, velocity=velocity,
                           acceleration=acceleration, mass=mass, rest_position=rest_position, member_weight=weights,
                           compliance=compliance, fixed=fixed, valid=valid)


def pbd_overlap_clusters(timestep, position, velocity, acceleration, mass, rest_position, membership,
                         member_weight, compliance, fixed, valid, iterations) -> OverlapStep:
    kernel = build(membership, iterations=iterations)
    data = pack(timestep, position, velocity, acceleration, mass, rest_position, membership,
                member_weight, compliance, fixed, valid)
    batches = [kernel.simulate_batch(*args)[:4] for args in kernel.batches(data)]
    return OverlapStep(*(np.concatenate(parts)[:data.nenv, 0] for parts in zip(*batches, strict=True)))
