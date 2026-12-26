"""Dynamic arc sampling and ordered progressive XPBD stitches on resident particles."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding


class ZipHistory(NamedTuple):
    reverse: bool
    endpoints: np.ndarray
    weights: np.ndarray
    closure: np.ndarray
    multiplier: np.ndarray


class ZipFront(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    anchor: np.ndarray
    response: np.ndarray
    no_response: np.ndarray
    migrated: np.ndarray
    history: ZipHistory


class Model(NamedTuple):
    particles: int
    side_a: int
    side_b: int
    count: int
    iterations: int


BINDING = Binding('pbd_zip_front', (
    'timestep', 'original', 'speed', 'acceleration', 'inv_mass', 'reference_position', 'curve_a', 'curve_b',
    'bounds', 'front', 'compliance', 'valid', 'constraint_valid', 'reverse', 'old_reverse', 'old_endpoints',
    'old_weights', 'old_closure', 'old_multiplier', 'ordinal'), ZipFront._fields[:-1] + ZipHistory._fields[1:])
_INTEGER = {'curve_a', 'curve_b', 'valid', 'constraint_valid', 'reverse', 'old_reverse', 'old_endpoints',
            'ordinal', 'endpoints', 'no_response'}


def _execute(slots, ops):
    for instruction in ops:
        name, dest, left, right = instruction
        target = conv._view(slots, dest)
        source = conv._view(slots, left)
        if name == 'transpose':
            nisa.tensor_copy(dst=target, src=source.permute((0, 1, 3, 2)), engine=nisa.vector_engine)
        elif name == 'reduce_rows':
            nisa.tensor_reduce(dst=target.permute((0, 1, 3, 2)), data=source.permute((0, 1, 3, 2)),
                               axis=(3,), op=nl.add, engine=nisa.vector_engine)
        elif name in ('expand', 'equal'):
            if source.shape[2] != target.shape[2]:
                source = source.broadcast(2, target.shape[2])
            if source.shape[3] != target.shape[3]:
                source = source.broadcast(3, target.shape[3])
            if name == 'expand':
                nisa.tensor_copy(dst=target, src=source, engine=nisa.vector_engine)
            else:
                other = conv._view(slots, right)
                if other.shape[2] != target.shape[2]:
                    other = other.broadcast(2, target.shape[2])
                nisa.tensor_tensor(dst=target, data1=source, data2=other, op=nl.equal, engine=nisa.vector_engine)
        else:
            conv.execute_ops(slots, (instruction,))


def _op(cx, name, source, shape, other=None, dtype=nl.float32):
    result = cx.temp(*shape, dtype)
    cx.ops.append((name, result.ref(), source.ref(), other.ref() if other is not None else None))
    cx.instructions['Vector'] += 1
    return result


def _expand(cx, tile, shape):
    return tile if tile.shape == shape else _op(cx, 'expand', tile, shape, dtype=cx.dtypes[tile.slot])


def _sum(cx, tile, op='sum_cols'):
    result = cx.temp(tile.shape[0], 1)
    cx.issue(op, result, tile)
    return result


def _positive(cx, tile):
    return cx.binary('greater', tile, cx.binary('fill', tile, 0.))


def _exact(cx, value):
    return cx.binary('recip_exact', value)


def _divide(cx, numerator, denominator):
    return emit_div(cx, numerator, denominator, seed=_exact, steps=0)


def _ratio(cx, numerator, denominator):
    return _divide(cx, numerator, cx.select(_positive(cx, denominator), denominator, 1.))


def _match(cx, indices):
    ordinal = cx.fields['ordinal']
    return _op(cx, 'equal', indices, (indices.shape[0], ordinal.shape[1]), ordinal)


def _gather(cx, matrix, points, *, one_hot=False):
    result = cx.temp(matrix.shape[0], points.shape[1])
    for axis in range(points.shape[1]):
        values = _op(cx, 'transpose', points.cols(axis), (1, points.shape[0]))
        if one_hot:
            expanded = _expand(cx, values, matrix.shape)
            products = cx.select(matrix, expanded, 0.)
            if expanded != values:
                cx.release(expanded)
        else:
            products = cx.binary('mul_rows', matrix, values)
        cx.issue('sum_cols', result.cols(axis), products)
        cx.release(products)
        cx.release(values)
    return result


def _sample(cx, curve, coordinate, offset):
    live = _live(cx)
    fields = cx.fields
    points = _gather(cx, _match(cx, curve), fields['reference_position'], one_hot=True)
    segments = curve.shape[0] - 1
    edge = cx.binary('sub', points.rows(1, segments), points.rows(0, segments))
    square = _sum(cx, cx.binary('mul', edge, edge))
    length = cx.binary('mul', square, emit_rsqrt(cx, cx.select(_positive(cx, square), square, 1.)))
    magnitude = cx.binary('abs', edge)
    axial = cx.binary('le', _sum(cx, _positive(cx, magnitude)), 1.)
    cx.issue('copy_if', length, _sum(cx, magnitude), axial)
    arc = cx.temp(segments + 1, 1)
    cx.issue('fill', arc.rows(0, 1), arc.rows(0, 1), 0.)
    for index in range(segments):
        cx.issue('add', arc.rows(index + 1, 1), arc.rows(index, 1), length.rows(index, 1))
    distance = cx.binary('mul_rows', coordinate, arc.rows(segments, 1))
    start = cx.binary('fill', distance, 0.)
    stop = cx.binary('fill', distance, 0.)
    nodes = fields['endpoints'].cols(offset, 2)
    cx.issue('fill', nodes, nodes, 0)
    for index in reversed(range(segments)):
        scratch = _live(cx)
        upper = _expand(cx, arc.rows(index + 1, 1), distance.shape)
        beyond = cx.binary('greater', distance, upper)
        take = cx.binary('mul_rows', cx.binary('le', beyond, 0.), _positive(cx, length.rows(index, 1)))
        cx.issue('copy_if', start, _expand(cx, arc.rows(index, 1), distance.shape), take)
        cx.issue('copy_if', stop, upper, take)
        for end in range(2):
            cx.issue('copy_if', nodes.cols(end), _expand(cx, curve.rows(index + end, 1), distance.shape), take)
        _release(cx, scratch)
    width = cx.binary('sub', stop, start)
    fraction = cx.select(cx.binary('greater', stop, distance), _ratio(cx, cx.binary('sub', distance, start), width), 1.)
    cx.issue('sub', fields['weights'].cols(offset), cx.binary('fill', fraction, 1.), fraction)
    cx.issue('copy', fields['weights'].cols(offset + 1), fraction)
    usable = _positive(cx, width)
    _release(cx, live, usable)
    return usable


def _geometry(cx):
    live = _live(cx)
    fields = cx.fields
    count = fields['closure'].shape[0]
    lower, upper = fields['bounds'].rows(0, count), fields['bounds'].rows(1, count)
    width = cx.binary('sub', upper, lower)
    front = _expand(cx, fields['front'], lower.shape)
    covered = cx.binary('sub', front, lower)
    closure = cx.select(cx.binary('greater', upper, front), _divide(cx, covered, width), 1.)
    active = cx.select(fields['constraint_valid'], _positive(cx, covered), 0.)
    sample = cx.binary('add', lower, cx.binary('scale', width, .5))
    flipped = cx.binary('sub', cx.binary('fill', sample, 1.), sample)
    second = cx.select(_expand(cx, fields['reverse'], sample.shape), flipped, sample)
    for curve, coordinate, offset in (('curve_a', sample, 0), ('curve_b', second, 2)):
        usable = _sample(cx, fields[curve], coordinate, offset)
        cx.issue('mul', active, active, usable)
    valid = cx.temp(*fields['valid'].shape)
    cx.issue('copy', valid, fields['valid'])
    masks = [_match(cx, fields['endpoints'].cols(end)) for end in range(4)]
    for mask in masks:
        cx.issue('mul', active, active, _gather(cx, mask, valid))
    cx.issue('copy', fields['closure'], cx.select(active, closure, 0.))
    disabled = _expand(cx, cx.binary('le', active, 0.), fields['weights'].shape)
    for name in ('endpoints', 'weights'):
        zero = cx.temp(*fields[name].shape, cx.dtypes[fields[name].slot])
        cx.issue('fill', zero, zero, 0)
        cx.issue('copy_if', fields[name], zero, disabled)
    weighted = [cx.binary('mul', mask, _expand(cx, fields['weights'].cols(end), mask.shape))
                for end, mask in enumerate(masks)]
    sides = [cx.binary('add', weighted[end], weighted[end + 1]) for end in (0, 2)]
    gradient = cx.binary('sub', *sides)
    mass = cx.select(fields['valid'], fields['inv_mass'], 0.)
    mobility = cx.binary('mul_rows', gradient, _op(cx, 'transpose', mass, (1, mass.shape[0])))
    cx.issue('sum_cols', fields['response'], cx.binary('mul', gradient, mobility))
    solve = _positive(cx, fields['response'])
    cx.issue('le', fields['no_response'], solve, 0.)
    _release(cx, live, *sides, gradient, mobility, solve)
    return sides, gradient, mobility, solve


def _migrate(cx, solve):
    live = _live(cx)
    fields = cx.fields
    old = fields['old_closure']
    keep = cx.binary('mul', solve, _positive(cx, old))
    for name in ('reverse', 'endpoints', 'weights'):
        same = _op(cx, 'equal', fields[name], fields[name].shape, fields['old_' + name])
        cx.issue('mul_rows' if name == 'reverse' else 'mul', keep, keep, _sum(cx, same, 'min_cols'))
    retreat = cx.binary('greater', old, fields['closure'])
    scale = cx.select(retreat, _ratio(cx, fields['closure'], old), 1.)
    prior = fields['old_multiplier']
    retained = cx.binary('mul', prior, _expand(cx, scale, prior.shape))
    cx.issue('copy', fields['migrated'], cx.select(_expand(cx, keep, prior.shape), retained, 0.))
    cx.issue('copy', fields['multiplier'], fields['migrated'])
    _release(cx, live)


def _project(cx, model, gradient, mobility, solve):
    fields = cx.fields
    points = fields['position']
    dt = fields['timestep']
    softness = cx.select(solve, fields['compliance'], 0.)
    alpha = _divide(cx, softness, _expand(cx, cx.binary('mul', dt, dt), solve.shape))
    denominator = cx.select(solve, cx.binary('add', fields['response'], alpha), 1.)
    relaxation = cx.select(solve, cx.binary('neg', fields['closure']), 0.)
    factor = cx.binary('mul', relaxation, emit_recip(cx, denominator, seed=_exact, steps=0))
    moves = _positive(cx, cx.binary('abs', mobility))
    for _ in range(model.iterations):
        for row in range(model.count):
            live = _live(cx)
            multiplier = fields['multiplier'].rows(row, 1)
            coeff, weight, mask = [_op(cx, 'transpose', tile.rows(row, 1), (model.particles, 1))
                                   for tile in (gradient, mobility, moves)]
            terms = cx.binary('mul', points, _expand(cx, coeff, points.shape))
            gap = _op(cx, 'reduce_rows', terms, (1, 3))
            soft = cx.binary('mul', multiplier, _expand(cx, alpha.rows(row, 1), (1, 3)))
            change = cx.binary('mul', cx.binary('add', gap, soft), _expand(cx, factor.rows(row, 1), (1, 3)))
            cx.issue('add', multiplier, multiplier, change)
            delta = cx.binary('mul_rows', _expand(cx, weight, points.shape), change)
            cx.issue('copy_if', points, cx.binary('add', points, delta), _expand(cx, mask, points.shape))
            _release(cx, live)


def _live(cx):
    return set(range(len(cx.shapes))) - cx.free


def _release(cx, live, *keep):
    for index in _live(cx) - live - {tile.slot for tile in keep}:
        rows, width = cx.shapes[index][2:]
        cx.release(conv.Tile(index, 0, rows, 0, width))


def emit(cx, model, constants):
    live = _live(cx)
    fields = cx.fields
    valid = fields['valid']
    dynamic = cx.select(valid, _positive(cx, fields['inv_mass']), 0.)
    original, points = fields['original'], fields['position']
    moving = _expand(cx, dynamic, original.shape)
    dt = _expand(cx, fields['timestep'], (1, 3))
    speed = cx.binary('add', fields['speed'], cx.binary('mul_rows', fields['acceleration'], dt))
    free = cx.binary('add', original, cx.binary('mul_rows', speed, dt))
    predicted = cx.select(_expand(cx, valid, original.shape), original, 0.)
    cx.issue('copy_if', predicted, free, moving)
    cx.issue('copy', fields['predicted_position'], predicted)
    cx.issue('copy', points, predicted)
    if model.count:
        sides, gradient, mobility, solve = _geometry(cx)
        _migrate(cx, solve)
        if model.iterations:
            _project(cx, model, gradient, mobility, solve)
        for side, matrix in enumerate(sides):
            cx.issue('copy', fields['anchor'].cols(side * 3, 3), _gather(cx, matrix, points))
    else:
        for name in BINDING.writes[3:]:
            cx.issue('fill', fields[name], fields[name], int(name == 'no_response'))
    delta = cx.select(moving, cx.binary('sub', points, original), 0.)
    cx.issue('copy', fields['velocity'], _divide(cx, delta, _expand(cx, dt, points.shape)))
    _release(cx, live)


def build(m, G=1):
    cx = conv.Context(G)
    count = max(m.count, 1)
    vector, scalar = (m.particles, 3), (m.particles, 1)
    row, triple, quad = (count, 1), (count, 3), (count, 4)
    inputs = ((1, 1), vector, vector, vector, scalar, vector, (m.side_a, 1), (m.side_b, 1), (m.count + 1, 1),
              (1, 1), row, scalar, row, (1, 1), (1, 1), quad, quad, row, triple, (1, m.particles))
    outputs = (vector, vector, vector, (count, 6), row, row, triple, quad, quad, row, triple)
    for name, shape in zip(BINDING.reads + BINDING.writes, inputs + outputs, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if name in _INTEGER else nl.float32)
    emit(cx, m, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    writes = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(inputs) + len(writes)

    @nki.jit
    def zip_kernel(timestep, original, speed, acceleration, inv_mass, reference_position, curve_a, curve_b,
                   bounds, front, compliance, valid, constraint_valid, reverse, old_reverse, old_endpoints,
                   old_weights, old_closure, old_multiplier, ordinal):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((timestep, original, speed, acceleration, inv_mass, reference_position,
                                       curve_a, curve_b, bounds, front, compliance, valid, constraint_valid, reverse,
                                       old_reverse, old_endpoints, old_weights, old_closure, old_multiplier, ordinal)):
            nisa.dma_copy(dst=slots[index], src=field)
        _execute(slots, ops)
        result = []
        for index in writes:
            output = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            result.append(output)
        return tuple(result)

    types = tuple(np.int32 if name in _INTEGER else np.float32 for name in BINDING.reads)
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       zip_kernel, shapes[:len(inputs)], types)


def prepare(timestep, position, velocity, acceleration, inv_mass, reference_position, curve_a, curve_b,
            bounds, front, compliance, valid, constraint_valid, iterations, reverse=False, previous=None):
    """Validate and pack dynamic inputs; the model contains dimensions only."""
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    if not isinstance(reverse, (bool, np.bool_)):
        raise TypeError('expected boolean reverse')
    dt = np.asarray(timestep, np.float32)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    if position.ndim != 3 or position.shape[-1] != 3 or any(
            array.shape != position.shape for array in (velocity, acceleration, reference_position)):
        raise ValueError('expected matching (E,N,3) vectors')
    envs, particles = position.shape[:2]
    if inv_mass.shape != (envs, particles) or valid.shape != inv_mass.shape:
        raise ValueError('expected per-particle inverse mass and validity')
    if compliance.ndim != 2 or compliance.shape[0] != envs or constraint_valid.shape != compliance.shape:
        raise ValueError('expected (E,C) compliance and validity')
    count = compliance.shape[1]
    if any(array.dtype != np.float32 for array in (position, velocity, acceleration, inv_mass, reference_position,
                                                    bounds, front, compliance)):
        raise TypeError('kernel simulation requires float32 arrays')
    if valid.dtype != np.bool_ or constraint_valid.dtype != np.bool_:
        raise TypeError('expected boolean masks')
    if not np.isfinite(inv_mass[valid]).all() or (inv_mass[valid] < 0).any():
        raise ValueError('invalid inverse mass')
    if (bounds.shape != (count + 1,) or bounds[0] != 0 or (count and bounds[-1] != 1)
            or not (bounds[1:] > bounds[:-1]).all()):
        raise ValueError('expected bounds partitioning [0,1]')
    if front.shape != (envs,) or not ((front >= 0) & (front <= 1)).all():
        raise ValueError('expected normalized front')
    for curve in (curve_a, curve_b):
        if (curve.ndim != 1 or curve.size < 2 or curve.dtype.kind not in 'iu'
                or (curve < 0).any() or (curve >= particles).any()):
            raise ValueError('expected ordered particle indices')
        if not np.isfinite(reference_position[:, curve]).all():
            raise ValueError('expected finite reference points')
    shapes = ((envs, count, 2, 2), (envs, count, 2, 2), (envs, count), (envs, count, 3))
    types = (np.int64, np.float32, np.float32, np.float32)
    if previous is None:
        previous = ZipHistory(False, *(np.zeros(shape, dtype) for shape, dtype in zip(shapes, types, strict=True)))
    for array, shape, dtype in zip(previous[1:], shapes, types, strict=True):
        if array.shape != shape or array.dtype != dtype:
            raise ValueError('incompatible zip history')

    def shared(array):
        return np.broadcast_to(array, (envs, *array.shape))

    def padded(array):
        return array if count else np.zeros((envs, 1, *array.shape[2:]), array.dtype)

    model = Model(particles, curve_a.size, curve_b.size, count, int(iterations))
    packed = SimpleNamespace(nenv=envs, timestep=shared(dt), original=position, speed=velocity,
                             acceleration=acceleration, inv_mass=inv_mass, reference_position=reference_position,
                             curve_a=shared(curve_a), curve_b=shared(curve_b), bounds=shared(bounds), front=front,
                             compliance=padded(compliance), valid=valid, constraint_valid=padded(constraint_valid),
                             reverse=np.full(envs, reverse), old_reverse=np.full(envs, previous.reverse),
                             old_endpoints=padded(previous.endpoints), old_weights=padded(previous.weights),
                             old_closure=padded(previous.closure), old_multiplier=padded(previous.multiplier),
                             ordinal=shared(np.arange(particles, dtype=np.int32)))
    return model, packed


def unpack(batches, envs, count, reverse):
    arrays = [np.concatenate(parts).reshape(-1, *parts[0].shape[2:])[:envs]
              for parts in zip(*batches, strict=True)]
    anchor, response, silent, migrated, nodes, weights, closure, multiplier = [part[:, :count] for part in arrays[3:]]
    history = ZipHistory(reverse, nodes.reshape(envs, count, 2, 2).astype(np.int64),
                         weights.reshape(envs, count, 2, 2), closure[..., 0], multiplier)
    return ZipFront(*arrays[:3], anchor.reshape(envs, count, 2, 3), response[..., 0], silent[..., 0].astype(bool),
                    migrated, history)


def pbd_zip_front(timestep, position, velocity, acceleration, inv_mass, reference_position, curve_a, curve_b,
                  bounds, front, compliance, valid, constraint_valid, iterations, reverse=False, previous=None):
    model, packed = prepare(timestep, position, velocity, acceleration, inv_mass, reference_position, curve_a,
                            curve_b, bounds, front, compliance, valid, constraint_valid, iterations, reverse, previous)
    kernel = build(model)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(packed)]
    result = unpack(batches, packed.nenv, model.count, reverse)
    used = compliance[result.history.closure > 0]
    if not np.isfinite(used).all() or (used < 0).any():
        raise ValueError('expected finite nonnegative compliance')
    return result
