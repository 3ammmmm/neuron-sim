"""Resident weighted cluster fits and ordered compliant material-point sweeps."""

from contextlib import contextmanager
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math import kernel as math
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_normalize3, emit_rsqrt
from neuron_sim.types import Binding


class ClusterTargets(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    translation: np.ndarray
    rotation: np.ndarray
    free_rotation: np.ndarray
    fitted_target: np.ndarray
    multiplier: np.ndarray
    reaction_force: np.ndarray
    active: np.ndarray
    bad_target: np.ndarray
    no_response: np.ndarray


BINDING = Binding('pbd_cluster_targets', ('timestep', 'position', 'velocity', 'acceleration', 'mass', 'membership',
                                          'barycentric', 'target', 'weights', 'compliance', 'fixed', 'valid',
                                          'target_valid'), ClusterTargets._fields)
MASKS = {'fixed', 'valid', 'target_valid', 'membership', 'active', 'bad_target', 'no_response'}
EPS = float(np.finfo(np.float32).eps)


@contextmanager
def _scratch(cx):
    """Only results copied into pre-existing slots survive this scope."""
    borrowed = set(range(len(cx.shapes))) - cx.free
    yield
    for slot in set(range(len(cx.shapes))) - borrowed - cx.free:
        rows, width = cx.shapes[slot][2:]
        cx.release(conv.Tile(slot, 0, rows, 0, width))


def _choose(cx, mask, yes, no=0.):
    if yes.shape == mask.shape:
        return cx.select(mask, yes, no)
    result = cx.binary('copy', no) if isinstance(no, conv.Tile) else cx.binary('fill', yes, no)
    for col in range(yes.shape[1]):
        cx.issue('copy_if', result.cols(col), yes.cols(col), mask)
    return result


def _positive(cx, value):
    return cx.binary('greater', value, cx.binary('fill', value, 0.))


def _not(cx, mask):
    return cx.binary('lt', mask, .5)


def _safe(cx, value):
    return cx.select(_positive(cx, value), value, 1.)


def _max(cx, left, right):
    return cx.select(cx.binary('greater', left, right), left, right)


def _jacobi(cx, first, second):
    """One-sided Jacobi on two covariance columns and their right basis."""
    op = cx.binary
    left, right = first.cols(0, 3), second.cols(0, 3)
    delta = op('sub', math.emit_dot3(cx, left, left), math.emit_dot3(cx, right, right))
    twice = op('scale', math.emit_dot3(cx, left, right), 2.)
    radius2 = op('add', op('mul', delta, delta), op('mul', twice, twice))
    radius = op('mul', radius2, emit_rsqrt(cx, _safe(cx, radius2)))
    adjacent = op('add', op('abs', delta), radius)
    opposite = cx.select(op('lt', delta, 0.), op('neg', twice), twice)
    norm2 = op('add', op('mul', adjacent, adjacent), op('mul', opposite, opposite))
    inv = emit_rsqrt(cx, _safe(cx, norm2))
    cosine = cx.select(_positive(cx, norm2), op('mul', adjacent, inv), 1.)
    sine = op('mul', opposite, inv)
    new_left = op('add', math._scale(cx, cosine, first), math._scale(cx, sine, second))
    cx.issue('sub', second, math._scale(cx, cosine, second), math._scale(cx, sine, first))
    cx.issue('copy', first, new_left)


def _frame(cx, first, second):
    normal, _ = emit_normalize3(cx, math.emit_cross(cx, first, second))
    return math._join(cx, first, math.emit_cross(cx, normal, first), normal)


def _swing(cx, source, destination, basis):
    op = cx.binary
    magnitude = op('abs', source)
    index = basis[0]
    smallest = magnitude.cols(0)
    for col in (1, 2):
        smaller = op('greater', smallest, magnitude.cols(col))
        index = _choose(cx, smaller, basis[col], index)
        smallest = cx.select(smaller, magnitude.cols(col), smallest)
    cross = math.emit_cross(cx, source, destination)
    axis, sine = emit_normalize3(cx, cross)
    fallback, _ = emit_normalize3(cx, math.emit_cross(cx, source, index))
    axis = _choose(cx, _positive(cx, sine), axis, fallback)
    cosine = math.emit_dot3(cx, source, destination)
    factor = op('sub', op('fill', cosine, 1.), cosine)
    rows = []
    for row in range(3):
        skew = math.emit_cross(cx, basis[row], cross)
        diagonal = math.emit_scale_add(cx, skew, cosine, basis[row])
        rows.append(math.emit_scale_add(cx, diagonal, op('mul', factor, axis.cols(row)), axis))
    return math._join(cx, *rows)


def _pose(cx, columns):
    op = cx.binary
    basis = [op('fill', columns[0], 0.) for _ in range(3)]
    scale = op('fill', columns[0].cols(0), 0.)
    for col, vector in enumerate(columns):
        cx.issue('fill', basis[col].cols(col), basis[col].cols(col), 1.)
        for axis in range(3):
            scale = _max(cx, scale, op('abs', vector.cols(axis)))
    inverse = emit_recip(cx, _safe(cx, scale))
    pairs = [math._join(cx, math._scale(cx, inverse, vector), unit)
             for vector, unit in zip(columns, basis, strict=True)]
    for _ in range(4):
        for head, tail in ((0, 1), (0, 2), (1, 2)):
            with _scratch(cx):
                _jacobi(cx, pairs[head], pairs[tail])
    lengths = [math.emit_dot3(cx, pair.cols(0, 3), pair.cols(0, 3)) for pair in pairs]
    for head, tail in ((0, 1), (0, 2), (1, 2)):
        swap = op('greater', lengths[tail], lengths[head])
        for values in (pairs, lengths):
            left, right = values[head], values[tail]
            values[head], values[tail] = _choose(cx, swap, right, left), _choose(cx, swap, left, right)
    world, local = [[emit_normalize3(cx, pair.cols(start, 3))[0] for pair in pairs[:2]] for start in (0, 3)]
    rigid = math.emit_mat_mat(cx, math.emit_mat_t(cx, _frame(cx, *world)), _frame(cx, *local))
    swing = _swing(cx, local[0], world[0], basis)
    projector = math._join(cx, *(math._scale(cx, world[0].cols(axis), world[0]) for axis in range(3)))
    identity = math._join(cx, *basis)
    full = op('greater', lengths[1], op('scale', lengths[0], (3 * EPS) ** 2))
    nonzero = _positive(cx, scale)
    rotation = _choose(cx, nonzero, _choose(cx, full, rigid, swing), identity)
    free = _choose(cx, nonzero, _choose(cx, _not(cx, full), projector), identity)
    cx.issue('copy', cx.fields['rotation'], rotation)
    cx.issue('copy', cx.fields['free_rotation'], free)


def _center(cx, vectors, weights, fractions):
    origin = cx.binary('fill', vectors[0], 0.)
    for vector, weight in reversed(list(zip(vectors, weights, strict=True))):
        origin = _choose(cx, _positive(cx, weight), vector, origin)
    offsets = [cx.binary('sub', vector, origin) for vector in vectors]
    mean = cx.binary('fill', origin, 0.)
    for offset, fraction in zip(offsets, fractions, strict=True):
        mean = math.emit_scale_add(cx, mean, fraction, offset)
    return cx.binary('add', origin, mean), [cx.binary('sub', offset, mean) for offset in offsets]


def _fit(cx, points, targets, weights):
    op = cx.binary
    maximum = weights[0]
    for weight in weights[1:]:
        maximum = _max(cx, maximum, weight)
    inverse = emit_recip(cx, _safe(cx, maximum))
    relative = [op('mul', weight, inverse) for weight in weights]
    total = op('fill', maximum, 0.)
    for weight in relative:
        cx.issue('add', total, total, weight)
    inverse = emit_recip(cx, _safe(cx, total))
    fractions = [op('mul', weight, inverse) for weight in relative]
    source, local = _center(cx, points, weights, fractions)
    destination, world = _center(cx, targets, weights, fractions)
    columns = [op('fill', source, 0.) for _ in range(3)]
    for offset, vector, fraction in zip(local, world, fractions, strict=True):
        for axis in range(3):
            factor = op('mul', fraction, offset.cols(axis))
            columns[axis] = math.emit_scale_add(cx, columns[axis], factor, vector)
    with _scratch(cx):
        _pose(cx, columns)
    rotation = cx.fields['rotation']
    cx.issue('sub', cx.fields['translation'], destination, math.emit_mat_vec(cx, rotation, source))
    for row, offset in enumerate(local):
        fitted = op('add', math.emit_mat_vec(cx, rotation, offset), destination)
        cx.issue('copy', cx.fields['fitted_target'].cols(3 * row, 3), _choose(cx, _positive(cx, weights[row]), fitted))


def _finite(cx, value):
    exponent = cx.binary('mask_bits', value, 0x7f800000)
    return cx.binary('le', exponent, 2.**127)


def _sample(cx, row, members, predicted, inverse, dt2):
    fields, op = cx.fields, cx.binary
    count = len(members)
    weight = fields['weights'].cols(row)
    compliance = fields['compliance'].cols(row)
    target = fields['target'].cols(3 * row, 3)
    bary = fields['barycentric'].cols(count * row, count)
    good = op('mul', _finite(cx, weight), _positive(cx, weight))
    for check in (_finite(cx, compliance), op('ge', compliance, 0.),
                  *(_finite(cx, target.cols(axis)) for axis in range(3))):
        cx.issue('mul', good, good, check)
    total = op('fill', weight, 0.)
    supported = op('fill', weight, 1.)
    for node, member in enumerate(members):
        coeff = bary.cols(node)
        bounded = op('mul', op('ge', coeff, 0.), op('le', coeff, 1.))
        cx.issue('mul', good, good, bounded)
        cx.issue('add', total, total, cx.select(bounded, coeff, 0.))
        cx.issue('mul', supported, supported, cx.select(_positive(cx, coeff), member, 1.))
    cx.issue('mul', good, good, op('le', op('abs', op('offset', total, -1.)), count * EPS))
    zero = op('mul', op('ge', weight, 0.), op('le', weight, 0.))
    enabled = cx.select(fields['target_valid'].cols(row), _not(cx, zero), 0.)
    active = op('mul', enabled, op('mul', good, supported))
    cx.issue('copy', fields['active'].cols(row), active)
    cx.issue('mul', fields['bad_target'].cols(row), enabled, _not(cx, good))
    gradient = _choose(cx, active, bary)
    point = op('fill', target, 0.)
    response = op('fill', weight, 0.)
    mobility = cx.temp(*gradient.shape)
    for node in range(count):
        coeff, gain = gradient.cols(node), mobility.cols(node)
        point = math.emit_scale_add(cx, point, coeff, predicted[node])
        cx.issue('mul', gain, coeff, inverse[node])
        cx.issue('add', response, response, op('mul', coeff, gain))
    solve = _positive(cx, response)
    cx.issue('copy', fields['no_response'].cols(row), _not(cx, solve))
    denom = op('mul_rows', cx.select(solve, weight, 1.), dt2)
    alpha = op('mul', cx.select(solve, compliance, 0.), emit_recip(cx, denom))
    step = emit_recip_or(cx, op('add', response, alpha), solve, 0.)
    return point, _choose(cx, active, target), cx.select(active, weight, 0.), (gradient, mobility, alpha, step)


def _project(cx, cluster, row, constraint):
    op = cx.binary
    position = cx.fields['position']
    gradient, mobility, alpha, step = [value.rows(cluster, 1) for value in constraint]
    fitted = cx.fields['fitted_target'].rows(cluster, 1).cols(3 * row, 3)
    multiplier = cx.fields['multiplier'].rows(cluster, 1).cols(3 * row, 3)
    anchor = op('fill', fitted, 0.)
    for node in range(position.shape[0]):
        anchor = math.emit_scale_add(cx, anchor, gradient.cols(node), position.rows(node, 1))
    residual = op('sub', op('sub', fitted, anchor), math._scale(cx, alpha, multiplier))
    change = math._scale(cx, step, residual)
    cx.issue('add', multiplier, multiplier, change)
    for node in range(position.shape[0]):
        current = position.rows(node, 1)
        gain = mobility.cols(node)
        updated = math.emit_scale_add(cx, current, gain, change)
        cx.issue('copy', current, _choose(cx, _positive(cx, gain), updated, current))


def emit(cx, model, constants):
    particles, clusters, rows, iterations = model
    fields, op = cx.fields, cx.binary
    dt = fields['timestep']
    dt2 = op('mul', dt, dt)
    original = op('copy', fields['position'])
    dynamic = cx.select(fields['valid'], _not(cx, fields['fixed']), 0.)
    inverse = emit_recip_or(cx, fields['mass'], dynamic, 0.)
    speed = fields['velocity']
    predicted = fields['predicted_position']
    for axis in range(3):
        velocity = op('add', speed.cols(axis), op('mul_rows', fields['acceleration'].cols(axis), dt))
        moved = op('add', original.cols(axis), op('mul_rows', velocity, dt))
        rest = cx.select(fields['valid'], original.cols(axis), 0.)
        cx.issue('copy', predicted.cols(axis), cx.select(dynamic, moved, rest))
    cx.issue('copy', fields['position'], predicted)
    members, vectors, masses = [], [], []
    ones = op('fill', fields['weights'].cols(0), 1.)
    for node in range(particles):
        valid = op('mul_rows', ones, fields['valid'].rows(node, 1))
        members.append(cx.select(fields['membership'].cols(node), valid, 0.))
        vectors.append(op('mul_rows', op('fill', fields['translation'], 1.), predicted.rows(node, 1)))
        masses.append(op('mul_rows', ones, inverse.rows(node, 1)))
    samples = [_sample(cx, row, members, vectors, masses, dt2) for row in range(rows)]
    points, targets, weights, constraints = zip(*samples, strict=True)
    with _scratch(cx):
        _fit(cx, points, targets, weights)
    multiplier = fields['multiplier']
    cx.issue('fill', multiplier, multiplier, 0.)
    for _ in range(iterations):
        for cluster in range(clusters):
            for row, constraint in enumerate(constraints):
                with _scratch(cx):
                    _project(cx, cluster, row, constraint)
    inv_dt = emit_recip(cx, dt)
    for axis in range(3):
        delta = op('sub', fields['position'].cols(axis), original.cols(axis))
        cx.issue('copy', speed.cols(axis), cx.select(dynamic, op('mul_rows', delta, inv_dt), 0.))
    factor = op('neg', emit_recip(cx, dt2))
    for row in range(rows):
        force = fields['reaction_force'].cols(3 * row, 3)
        for axis in range(3):
            value = op('mul_rows', multiplier.cols(3 * row + axis), factor)
            cx.issue('copy', force.cols(axis), cx.select(_not(cx, fields['no_response'].cols(row)), value, 0.))


def build(model, G=1):
    """Static model: (particle count, cluster count, targets per cluster, sweeps)."""
    particles, clusters, rows, iterations = model
    if any(type(size) is not int or size < 1 for size in (particles, clusters, rows)):
        raise ValueError('expected positive particle, cluster and target counts')
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    cx = conv.Context(G)
    layout = {'timestep': (1, 1), 'membership': (clusters, particles), 'barycentric': (clusters, rows * particles),
              'translation': (clusters, 3), 'rotation': (clusters, 9), 'free_rotation': (clusters, 9)}
    for name in dict.fromkeys((*BINDING.reads, *BINDING.writes)):
        if name in ('position', 'velocity', 'acceleration', 'predicted_position'):
            shape = particles, 3
        elif name in ('mass', 'fixed', 'valid'):
            shape = particles, 1
        elif name in ('target', 'fitted_target', 'multiplier', 'reaction_force'):
            shape = clusters, 3 * rows
        else:
            shape = layout.get(name, (clusters, rows))
        cx.fields[name] = cx.temp(*shape, nl.int32 if name in MASKS else nl.float32)
    emit(cx, model, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    inputs = len(BINDING.reads)
    cx.instructions['DMA'] += inputs + len(outputs)
    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {conv.CAPACITY}')

    @nki.jit
    def cluster_kernel(timestep, position, velocity, acceleration, mass, membership, barycentric, target, weights,
                       compliance, fixed, valid, target_valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((timestep, position, velocity, acceleration, mass, membership, barycentric,
                                       target, weights, compliance, fixed, valid, target_valid)):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    types = tuple(np.int32 if name in MASKS else np.float32 for name in BINDING.reads)
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       cluster_kernel, shapes[:inputs], types)


def pbd_cluster_targets(timestep, position, velocity, acceleration, mass, membership, barycentric, target,
                        weights, compliance, fixed, valid, target_valid, iterations) -> ClusterTargets:
    """Pack a cluster-targets frame and simulate the fused kernel."""
    data = SimpleNamespace(**locals())
    nenv, particles, xyz = position.shape
    batch, clusters, rows = weights.shape
    if xyz != 3 or batch != nenv or velocity.shape != position.shape or acceleration.shape != position.shape:
        raise ValueError('expected matching particle vectors and batch sizes')
    if (mass.shape != (nenv, particles) or valid.shape != mass.shape or fixed.shape != mass.shape
            or membership.shape != (nenv, clusters, particles) or target_valid.shape != weights.shape
            or compliance.shape != weights.shape or target.shape != (*weights.shape, 3)
            or barycentric.shape != (*weights.shape, particles)):
        raise ValueError('inconsistent particle or target shapes')
    for name in BINDING.reads[1:]:
        if getattr(data, name).dtype != (np.bool_ if name in MASKS else np.float32):
            raise TypeError(f'invalid dtype: {name}')
    dt = np.asarray(timestep, dtype=np.float32)
    if dt.ndim or not np.isfinite(dt) or dt <= 0 or not (np.isfinite(mass[valid]) & (mass[valid] > 0)).all():
        raise ValueError('expected positive finite timestep and valid masses')
    data.nenv = nenv
    data.timestep = np.broadcast_to(dt, (nenv, 1))
    if rows == 0:
        for name in ('weights', 'target_valid', 'compliance', 'target', 'barycentric'):
            field = getattr(data, name)
            setattr(data, name, np.zeros((nenv, clusters, 1, *field.shape[3:]), field.dtype))
    kernel = build((particles, clusters, max(rows, 1), iterations))
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    pose = (nenv, clusters, 3)
    shapes = [position.shape] * 3 + [pose, (*pose, 3), (*pose, 3)] + [target.shape] * 3 + [weights.shape] * 3
    outputs = []
    for index, (name, shape) in enumerate(zip(kernel.writes, shapes, strict=True)):
        dtype = bool if name in MASKS else np.float32
        array = np.concatenate([batch[index] for batch in batches])[:nenv] if nenv and all(shape) else np.empty(shape)
        outputs.append(array.reshape(shape).astype(dtype, copy=False))
    return ClusterTargets(*outputs)
