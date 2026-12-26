"""Resident local material fitting and simultaneous compliant node updates."""

from itertools import combinations
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math.kernel import _join, _scale, emit_cross, emit_dot3, emit_mat_t_vec, emit_mat_vec
from neuron_sim.pbd.shape.pbd_cluster_targets.kernel import _finite
from neuron_sim.pbd.shape.pbd_overlap_clusters.kernel import (
    _masked,
    _max_abs,
    _plane,
    _positive,
    _rotate_pair,
    _rotation,
    _safe_inverse,
    _zeros,
)
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding


class LocalModesStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray
    rotation: np.ndarray
    coefficient: np.ndarray
    target: np.ndarray
    active: np.ndarray


BINDING = Binding('pbd_local_modes', ('timestep', 'position', 'velocity', 'acceleration', 'mass', 'rest_position',
                                     'membership', 'modes', 'limits', 'member_weight', 'compliance', 'fixed', 'valid',
                                     'initial_multiplier', 'previous_votes'),
                  LocalModesStep._fields)


def _live(cx):
    return set(range(len(cx.shapes))) - cx.free


def _discard(cx, borrowed, *keep):
    for slot in _live(cx) - borrowed - {tile.slot for tile in keep}:
        rows, width = cx.shapes[slot][2:]
        cx.release(conv.Tile(slot, 0, rows, 0, width))


def _sum(cx, terms):
    terms = iter(terms)
    result = cx.binary('copy', next(terms))
    for term in terms:
        cx.issue('add', result, result, term)
    return result


def _center(cx, values, weights):
    origin = _zeros(cx, *values[0].shape)
    for point, weight in reversed(list(zip(values, weights, strict=True))):
        present = _positive(cx, weight)
        for axis in range(3):
            cx.issue('copy_if', origin.cols(axis), point.cols(axis), present)
    relative = [cx.binary('sub', point, origin) for point in values]
    mean = _sum(cx, (_scale(cx, weight, point) for weight, point in zip(weights, relative, strict=True)))
    for point in relative:
        cx.issue('sub', point, point, mean)
    return cx.binary('add', origin, mean), relative


def _rank(cx, gram):
    """Compare the extreme eigenvalues of the symmetric centered Gram matrix."""
    op = cx.binary
    count = len(gram)
    diag = [op('copy', gram[index][index]) for index in range(count)]
    edges = {(left, right): op('copy', gram[left][right]) for left, right in combinations(range(count), 2)}
    for _ in range(1 if count == 2 else 5):
        for (left, right), pivot in edges.items():
            borrowed = _live(cx)
            tangent, cosine, sine = _plane(cx, op('sub', diag[right], diag[left]), op('scale', pivot, 2.))
            change = op('mul', tangent, pivot)
            cx.issue('sub', diag[left], diag[left], change)
            cx.issue('add', diag[right], diag[right], change)
            cx.issue('fill', pivot, pivot, 0.)
            for row in range(count):
                if row not in (left, right):
                    _rotate_pair(cx, edges[min(row, left), max(row, left)],
                                 edges[min(row, right), max(row, right)], cosine, sine)
            _discard(cx, borrowed)
    smallest = op('copy', diag[0])
    largest = op('copy', diag[0])
    for value in diag[1:]:
        cx.issue('copy_if', smallest, value, op('greater', smallest, value))
        cx.issue('copy_if', largest, value, op('greater', value, largest))
    return op('greater', smallest, op('scale', largest, count * 2.**-23))


def _solve(cx, gram, rhs, bounds):
    """Profile the first coordinate: test both face derivatives, else use its Schur complement."""
    borrowed = _live(cx)
    op = cx.binary
    inverse = _safe_inverse(cx, gram[0][0])
    lower, upper = bounds[0]
    if len(rhs) == 1:
        value = op('mul', rhs[0], inverse)
        cx.issue('copy_if', value, lower, op('greater', lower, value))
        cx.issue('copy_if', value, upper, op('greater', value, upper))
        result = [value]
    else:
        tail = [row[1:] for row in gram[1:]]
        cross = gram[0][1:]

        def shifted(value):
            return [op('sub', term, op('mul', entry, value)) for entry, term in zip(cross, rhs[1:], strict=True)]

        def residual(values):
            return op('sub', rhs[0], _sum(cx, (op('mul', entry, val)
                                               for entry, val in zip(cross, values, strict=True))))

        ratios = [op('mul', entry, inverse) for entry in cross]
        schur = [[op('sub', entry, op('mul', ratio, other)) for entry, other in zip(row, cross, strict=True)]
                 for row, ratio in zip(tail, ratios, strict=True)]
        free = _solve(cx, schur, shifted(op('mul', rhs[0], inverse)), bounds[1:])
        result = [op('mul', residual(free), inverse), *free]
        for side, bound in enumerate((lower, upper)):
            face = _solve(cx, tail, shifted(bound), bounds[1:])
            slope = op('sub', op('mul', gram[0][0], bound), residual(face))
            use = op('le' if side else 'ge', slope, 0.)
            for dest, value in zip(result, [bound, *face], strict=True):
                cx.issue('copy_if', dest, value, use)
    _discard(cx, borrowed, *result)
    return result


def _inner(cx, left, right):
    return _sum(cx, (emit_dot3(cx, lhs, rhs) for lhs, rhs in zip(left, right, strict=True)))


def _material(cx, particles, clusters, count, mass):
    fields, op = cx.fields, cx.binary
    one = cx.temp(clusters, 1)
    cx.issue('fill', one, one, 1.)
    masses = [cx.select(fields['membership'].cols(node), op('mul_rows', one, mass.rows(node, 1)), 0.)
              for node in range(particles)]
    members = [_positive(cx, value) for value in masses]
    good = op('ge', _sum(cx, members), 3.)
    inverse = _safe_inverse(cx, _sum(cx, masses))
    weights = [op('mul', value, inverse) for value in masses]

    def clean(value):
        finite = _finite(cx, value)
        cx.issue('mul', good, good, finite)
        return cx.select(finite, value, 0.)

    def centered(source):
        points = [_join(cx, *(clean(cx.select(member, source.cols(3 * node + axis), 0.)) for axis in range(3)))
                  for node, member in enumerate(members)]
        return _center(cx, points, weights)[1]

    offsets = centered(fields['rest_position'])
    basis = [centered(fields['modes'].cols(mode * particles * 3, particles * 3)) for mode in range(count)]
    blend = [clean(cx.select(member, fields['member_weight'].cols(node), 0.)) for node, member in enumerate(members)]
    for weight in blend:
        cx.issue('mul', good, good, op('ge', weight, 0.))
    bounds = [(clean(fields['limits'].cols(2 * mode)), clean(fields['limits'].cols(2 * mode + 1)))
              for mode in range(count)]
    for lower, upper in bounds:
        cx.issue('mul', good, good, op('le', op('sub', lower, upper), 0.))
    weighted = [[_scale(cx, weight, point) for weight, point in zip(weights, mode, strict=True)] for mode in basis]
    gram = [[_inner(cx, row, col) for col in basis] for row in weighted]
    cx.issue('mul', good, good, _rank(cx, gram))
    return one, members, weights, offsets, basis, weighted, bounds, gram, blend, good


def _pose(cx, relative, offsets, weights, good):
    op = cx.binary
    weighted = [_scale(cx, weight, offset) for weight, offset in zip(weights, offsets, strict=True)]
    moment = [_sum(cx, (op('mul', point.cols(row), rest.cols(col))
                        for point, rest in zip(relative, weighted, strict=True)))
              for row in range(3) for col in range(3)]
    inverse = _safe_inverse(cx, _max_abs(cx, moment))
    for entry in moment:
        cx.issue('mul', entry, entry, inverse)
    rows = [_join(cx, *moment[start:start + 3]) for start in (0, 3, 6)]
    minors = [emit_cross(cx, row, rows[index - 1]) for index, row in enumerate(rows)]
    rank = _max_abs(cx, [minor.cols(axis) for minor in minors for axis in range(3)])
    active = op('mul', good, op('greater', rank, op('fill', rank, 2.**-23)))
    return _rotation(cx, [cx.select(active, entry, 0.) for entry in moment]), active


def _round(cx, material, projected, dynamic, previous, multiplier, alpha, response, inverse):
    one, members, weights, offsets, basis, weighted, bounds, gram, blend, good = material
    op = cx.binary
    particles, clusters = len(weights), one.shape[0]
    points = [op('mul_rows', _join(cx, one, one, one), projected.rows(node, 1)) for node in range(particles)]
    center, relative = _center(cx, points, weights)
    rotation, active = _pose(cx, relative, offsets, weights, good)
    local = [op('sub', emit_mat_t_vec(cx, rotation, point), offset)
             for point, offset in zip(relative, offsets, strict=True)]
    rhs = [_inner(cx, row, local) for row in weighted]
    values = [cx.select(active, value, 0.) for value in _solve(cx, gram, rhs, bounds)]
    goals, votes = [], []
    for node, offset in enumerate(offsets):
        shape = op('add', offset, _sum(cx, (_scale(cx, value, mode[node])
                                            for value, mode in zip(values, basis, strict=True))))
        goal = op('add', center, emit_mat_vec(cx, rotation, shape))
        goals.append(_masked(cx, op('mul', active, members[node]), goal))
        mobile = op('mul_rows', one, dynamic.rows(node, 1))
        weight = cx.select(op('mul', active, mobile), blend[node], 0.)
        votes.append(_positive(cx, weight))
        changed = op('abs', op('sub', previous[node], votes[node]))
        reset = _positive(cx, _sum(cx, (changed.rows(group, 1) for group in range(clusters))))
        zero = _zeros(cx, 1)
        for axis in range(3):
            cx.issue('copy_if', multiplier.rows(node, 1).cols(axis), zero, reset)
        total = _sum(cx, (weight.rows(group, 1) for group in range(clusters)))
        terms = _scale(cx, weight, op('sub', goals[-1], points[node]))
        correction = _scale(cx, _safe_inverse(cx, total), _sum(cx, (terms.rows(group, 1) for group in range(clusters))))
        history = multiplier.rows(node, 1)
        residual = op('sub', correction, _scale(cx, alpha.rows(node, 1), history))
        voting = _positive(cx, total)
        delta = _masked(cx, voting, _scale(cx, response.rows(node, 1), residual))
        cx.issue('add', history, history, delta)
        point = projected.rows(node, 1)
        update = op('add', point, _scale(cx, inverse.rows(node, 1), delta))
        for axis in range(3):
            cx.issue('copy_if', point.cols(axis), update.cols(axis), voting)
    return rotation, _join(cx, *values), _join(cx, *goals), active, votes


def emit(cx, model, constants=()):
    particles, clusters, count, iterations = model
    fields, op = cx.fields, cx.binary
    borrowed = _live(cx)
    one = op('fill', fields['mass'], 1.)
    dynamic = cx.select(fields['valid'], op('sub', one, cx.select(fields['fixed'], one, 0.)), 0.)
    mass = cx.select(fields['valid'], fields['mass'], 0.)
    original = _masked(cx, fields['valid'], fields['position'])
    step = op('mul_rows', one, fields['timestep'])
    speed = op('add', fields['velocity'], _scale(cx, step, fields['acceleration']))
    motion = op('add', original, _scale(cx, step, speed))
    predicted = op('copy', original)
    for axis in range(3):
        cx.issue('copy_if', predicted.cols(axis), motion.cols(axis), dynamic)
    projected = op('copy', predicted)
    multiplier = _zeros(cx, particles, 3)
    inverse = _safe_inverse(cx, mass)
    alpha = op('mul', cx.select(dynamic, fields['compliance'], 0.), emit_recip(cx, op('mul', step, step)))
    response = emit_recip(cx, op('add', inverse, alpha))
    if iterations and count:
        material = _material(cx, particles, clusters, count, mass)
        resident = _live(cx)
        previous = [op('copy', fields['previous_votes'].cols(node)) for node in range(particles)]
        cx.issue('copy', multiplier, _masked(cx, dynamic, fields['initial_multiplier']))
        for _ in range(iterations):
            rotation, coefficient, target, active, previous = _round(
                cx, material, projected, dynamic, previous, multiplier, alpha, response, inverse)
            _discard(cx, resident, rotation, coefficient, target, active, *previous)
    else:
        rotation = _zeros(cx, clusters, 9)
        for axis in (0, 4, 8):
            cx.issue('fill', rotation.cols(axis), rotation.cols(axis), 1.)
        coefficient = _zeros(cx, clusters, max(count, 1))
        target = _zeros(cx, clusters, particles * 3)
        active = _zeros(cx, clusters)
    mask = cx.temp(clusters, 1, nl.int32)
    cx.issue('copy', mask, active)
    rate = emit_recip(cx, step, seed=lambda context, value: context.binary('recip_exact', value), steps=0)
    velocity = _masked(cx, dynamic, _scale(cx, rate, op('sub', projected, original)))
    fields.update(predicted_position=predicted, position=projected, velocity=velocity, multiplier=multiplier,
                  rotation=rotation, coefficient=coefficient, target=target, active=mask)
    _discard(cx, borrowed, *fields.values())


def build(model, G=1, *, iterations=1):
    """Specialize only (particles, clusters, modes) and the projection count."""
    particles, clusters, count = model
    if particles < 1 or clusters < 0 or count < 0:
        raise ValueError('invalid local mode dimensions')
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    clusters = max(clusters, 1)
    width = max(count, 1)
    cx = conv.Context(G)
    vector = particles, 3
    scalar = particles, 1
    layouts = ((1, 1), vector, vector, vector, scalar, (clusters, 3 * particles), (clusters, particles),
               (clusters, 3 * particles * width), (clusters, 2 * width), (clusters, particles), scalar, scalar, scalar,
               vector, (clusters, particles))
    types = []
    for name, shape in zip(BINDING.reads, layouts, strict=True):
        integer = name in ('membership', 'fixed', 'valid', 'previous_votes')
        types.append(np.int32 if integer else np.float32)
        cx.fields[name] = cx.temp(*shape, nl.int32 if integer else nl.float32)
    emit(cx, (particles, clusters, count, iterations))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(layouts) + len(outputs)

    @nki.jit
    def kernel(timestep, position, velocity, acceleration, mass, rest_position, membership, modes, limits,
               member_weight, compliance, fixed, valid, initial_multiplier, previous_votes):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((timestep, position, velocity, acceleration, mass, rest_position, membership,
                                       modes, limits, member_weight, compliance, fixed, valid, initial_multiplier,
                                       previous_votes)):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            output = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            result.append(output)
        return tuple(result)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       kernel, shapes[:len(layouts)], tuple(types))


def pack(timestep, position, velocity, acceleration, mass, rest_position, membership, modes, limits, member_weight,
         compliance, fixed, valid, *, initial_multiplier=None, previous_votes=None):
    if any(array.dtype != np.float32 for array in (position, velocity, acceleration, mass, rest_position, modes,
                                                   limits, member_weight, compliance)):
        raise TypeError('expected float32 inputs')
    environments, particles = mass.shape
    if any(array.shape != (environments, particles, 3) for array in (position, velocity, acceleration)):
        raise ValueError('expected (E,P,3) vectors')
    if compliance.shape != mass.shape or any(mask.shape != mass.shape or mask.dtype != np.bool_
                                             for mask in (fixed, valid)):
        raise ValueError('expected (E,P) compliance and boolean masks')
    step = np.asarray(timestep, np.float32)
    if step.ndim or not np.isfinite(step) or step <= 0:
        raise ValueError('expected finite positive timestep')
    if not (np.isfinite(mass[valid]) & (mass[valid] > 0) & np.isfinite(compliance[valid])
            & (compliance[valid] >= 0)).all():
        raise ValueError('expected positive mass and nonnegative compliance on valid nodes')
    if membership.ndim != 2 or membership.shape[1] != particles or membership.dtype != np.bool_:
        raise ValueError('expected boolean (C,P) membership')
    clusters = len(membership)
    if modes.ndim != 4 or modes.shape[0] != clusters or modes.shape[2:] != (particles, 3):
        raise ValueError('expected (C,M,P,3) modes')
    count = modes.shape[1]
    if limits.shape != (clusters, count, 2) or member_weight.shape != membership.shape:
        raise ValueError('expected (C,M,2) limits and (C,P) weights')
    if rest_position.shape == position.shape:
        rest_position = np.broadcast_to(rest_position[:, None], (environments, clusters, particles, 3))
    if rest_position.shape != (environments, clusters, particles, 3):
        raise ValueError('expected shared or cluster-specific rest positions')
    if initial_multiplier is None and previous_votes is None:
        initial_multiplier = np.zeros_like(position)
        previous_votes = np.zeros((environments, clusters, particles), bool)
    if (initial_multiplier is None or previous_votes is None or initial_multiplier.shape != position.shape
            or initial_multiplier.dtype != np.float32 or previous_votes.dtype != np.bool_
            or previous_votes.shape != (environments, clusters, particles)):
        raise ValueError('expected float32 (E,P,3) multiplier and boolean (E,C,P) votes together')
    data = SimpleNamespace(nenv=environments, model=(particles, clusters, count), position=position, velocity=velocity,
                           acceleration=acceleration, mass=mass, compliance=compliance, fixed=fixed, valid=valid,
                           initial_multiplier=initial_multiplier, previous_votes=previous_votes if clusters else
                           np.zeros((environments, 1, particles), bool),
                           timestep=np.broadcast_to(step, (environments,)))
    for name, array in (('membership', membership), ('modes', modes), ('limits', limits),
                        ('member_weight', member_weight), ('rest_position', rest_position)):
        if not array.size:
            array = np.zeros(tuple(max(size, 1) for size in array.shape), array.dtype)
        if name != 'rest_position':
            array = np.broadcast_to(array, (environments, *array.shape))
        setattr(data, name, array)
    return data


def unpack(data, batches):
    particles, clusters, count = data.model
    vectors = (particles, 3)
    shapes = (vectors,) * 4 + ((max(clusters, 1), 3, 3), (max(clusters, 1), max(count, 1)),
                               (max(clusters, 1), particles, 3), (max(clusters, 1),))
    outputs = [np.concatenate(parts).reshape(-1, *shape)[:data.nenv]
               for parts, shape in zip(zip(*batches, strict=True), shapes, strict=True)]
    return LocalModesStep(*outputs[:4], outputs[4][:, :clusters], outputs[5][:, :clusters, :count],
                          outputs[6][:, :clusters], outputs[7][:, :clusters].astype(bool))


def pbd_local_modes(timestep, position, velocity, acceleration, mass, rest_position, membership, modes, limits,
                    member_weight, compliance, fixed, valid, iterations=1):
    data = pack(timestep, position, velocity, acceleration, mass, rest_position, membership, modes, limits,
                member_weight, compliance, fixed, valid)
    kernel = build(data.model, iterations=iterations)
    return unpack(data, [kernel.simulate_batch(*args) for args in kernel.batches(data)])
