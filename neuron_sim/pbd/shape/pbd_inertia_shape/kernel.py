"""Regional XPBD with a row-Jacobi minimum-norm solve on resident tiles."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding('pbd_inertia_shape',
                  ('position', 'velocity', 'acceleration', 'mass', 'membership', 'fixed', 'valid',
                   'frame', 'target', 'compliance'),
                  ('predicted_position', 'projected_position', 'recovered_velocity', 'center', 'tensor',
                   'error', 'gradient', 'multiplier', 'dynamic', 'occupied', 'responsive'))
_PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
_BITS = {'membership', 'fixed', 'valid', 'dynamic', 'occupied', 'responsive'}


def _execute(slots, ops):
    for op, dest, left, right in ops:
        if op == 'spread':
            dst = conv._view(slots, dest)
            src = conv._view(slots, left)
            nisa.tensor_copy(dst=dst, src=src.broadcast(3, dst.shape[3]), engine=nisa.vector_engine)
        elif op == 'pack':
            dst = conv._view(slots, dest)
            src = conv._view(slots, left)
            nisa.tensor_copy(dst=dst, src=src.reshape(dst.shape), engine=nisa.vector_engine)
        else:
            conv.execute_ops(slots, ((op, dest, left, right),))


class _Tiles(conv.Context):
    def spread(self, value, width):
        result = self.temp(value.shape[0], width)
        self.ops.append(('spread', result.ref(), value.ref(), None))
        self.instructions['Vector'] += 1
        return result

    def pack(self, dst, src):
        self.ops.append(('pack', dst.ref(), src.ref(), None))
        self.instructions['Vector'] += 1

    def reduce(self, value, op='sum_cols'):
        result = self.temp(value.shape[0], 1)
        self.issue(op, result, value)
        return result

    def dot(self, left, right):
        return self.reduce(self.binary('mul', left, right))

    def combine(self, terms):
        result = self.binary('add', terms[0], terms[1])
        for term in terms[2:]:
            self.issue('add', result, result, term)
        return result

    def mark(self):
        return set(range(len(self.shapes))) - self.free

    def rewind(self, mark):
        for slot in self.mark() - mark:
            self.release(conv.Tile(slot, 0, self.shapes[slot][2], 0, self.shapes[slot][3]))


def _inverse(cx, value, active):
    return emit_recip_or(cx, value, active, 0., seed=lambda ctx, tile: ctx.binary('recip_exact', tile), steps=0)


def _measure(cx, points, weights, mobility):
    fields = cx.fields
    particles = points.shape[1]
    for region, (member, weight, inverse, fraction) in enumerate(weights):
        mark = cx.mark()
        occupied = fields['occupied'].rows(region, 1)
        axes = cx.select(cx.spread(occupied, 9), fields['frame'].rows(region, 1), 0.)
        target = cx.select(cx.spread(occupied, 9), fields['target'].rows(region, 1), 0.)
        offsets = []
        for axis in range(3):
            values = points.rows(axis, 1)
            minimum = cx.reduce(cx.select(member, values, float('inf')), 'min_cols')
            origin = cx.select(occupied, minimum, 0.)
            local = cx.select(member, cx.binary('sub', values, cx.spread(origin, particles)), 0.)
            mean = cx.binary('mul', cx.dot(weight, local), inverse)
            cx.issue('add', fields['center'].rows(region, 1).cols(axis), origin, mean)
            offsets.append(cx.binary('sub', local, cx.spread(mean, particles)))
        basis = [[cx.spread(axes.cols(3 * world + axis), particles) for world in range(3)] for axis in range(3)]
        coords = [cx.combine([cx.binary('mul', row[world], offsets[world]) for world in range(3)]) for row in basis]
        weighted = [cx.binary('mul', fraction, coord) for coord in coords]
        tensor = fields['tensor'].rows(region, 1)
        for index, (first, second) in enumerate(_PAIRS):
            moment = cx.dot(coords[first], weighted[second])
            if first != second:
                reverse = cx.dot(coords[second], weighted[first])
                moment = cx.binary('scale', cx.binary('add', moment, reverse), 0.5)
                cx.issue('copy', tensor.cols(3 * second + first), moment)
            column = 3 * first + second
            cx.issue('copy', tensor.cols(column), moment)
            row = 6 * region + index
            cx.issue('sub', fields['error'].rows(row, 1), moment, target.cols(column))
            for world in range(3):
                grad = cx.binary('add', cx.binary('mul', basis[first][world], weighted[second]),
                                 cx.binary('mul', basis[second][world], weighted[first]))
                cx.issue('copy', fields['jacobian'].rows(row, 1).cols(world * particles, particles), grad)
        jacobian = fields['jacobian'].rows(6 * region, 6)
        movable = fields['movable'].rows(6 * region, 6)
        cx.issue('mul_rows', movable, jacobian, mobility)
        magnitude = cx.reduce(cx.binary('abs', movable))
        packed = cx.temp(1, 6)
        cx.pack(packed, magnitude)
        total = cx.reduce(packed)
        cx.issue('greater', fields['responsive'].rows(region, 1), total, cx.binary('fill', total, 0.))
        cx.rewind(mark)


def _rotate(cx, augmented):
    """Orthogonalize disjoint row pairs, then advance a round-robin pairing."""
    size = augmented.shape[0]
    half = size // 2
    top, bottom = augmented.rows(0, half), augmented.rows(half, half)
    left, right = top.cols(0, size), bottom.cols(0, size)
    diff = cx.binary('sub', cx.dot(left, left), cx.dot(right, right))
    cross = cx.binary('scale', cx.dot(left, right), 2.)
    norm2 = cx.binary('add', cx.binary('mul', diff, diff), cx.binary('mul', cross, cross))
    live = cx.binary('greater', norm2, cx.binary('fill', norm2, 0.))
    length = cx.binary('mul', norm2, emit_rsqrt(cx, cx.select(live, norm2, 1.)))
    denom = cx.binary('add', cx.binary('abs', diff), length)
    tangent = cx.binary('mul', cross, emit_recip_or(cx, denom, live, 0.))
    tangent = cx.select(cx.binary('lt', diff, 0.), cx.binary('neg', tangent), tangent)
    cosine = emit_rsqrt(cx, cx.binary('offset', cx.binary('mul', tangent, tangent), 1.))
    sine = cx.spread(cx.binary('mul', cosine, tangent), size + 1)
    cosine = cx.spread(cosine, size + 1)
    upper = cx.binary('add', cx.binary('mul', top, cosine), cx.binary('mul', bottom, sine))
    lower = cx.binary('sub', cx.binary('mul', bottom, cosine), cx.binary('mul', top, sine))
    cx.issue('copy', top.rows(0, 1), upper.rows(0, 1))
    cx.issue('copy', top.rows(1, 1), lower.rows(0, 1))
    cx.issue('copy', top.rows(2, half - 2), upper.rows(1, half - 2))
    cx.issue('copy', bottom.rows(0, half - 1), lower.rows(1, half - 1))
    cx.issue('copy', bottom.rows(half - 1, 1), upper.rows(half - 1, 1))


def _assemble(cx, augmented, alpha):
    fields = cx.fields
    size = augmented.shape[0]
    for index in range(size):
        mark = cx.mark()
        column = cx.reduce(cx.binary('mul_rows', fields['movable'], fields['jacobian'].rows(index, 1)))
        cx.issue('copy', augmented.cols(index), column)
        diagonal = augmented.rows(index, 1).cols(index)
        cx.issue('add', diagonal, diagonal, alpha.rows(index, 1))
        cx.rewind(mark)
    residual = cx.binary('add', fields['error'], cx.binary('mul', alpha, fields['multiplier']))
    for region in range(size // 6):
        rhs = augmented.rows(6 * region, 6).cols(size)
        cx.issue('fill', rhs, rhs, 0.)
        mask = cx.temp(6, 1)
        cx.pack(mask, cx.spread(fields['responsive'].rows(region, 1), 6))
        cx.issue('copy_if', rhs, cx.binary('neg', residual.rows(6 * region, 6)), mask)


def _commit(cx, augmented, points):
    fields = cx.fields
    size = augmented.shape[0]
    matrix = augmented.cols(0, size)
    squares = cx.dot(matrix, matrix)
    packed = cx.temp(1, size)
    cx.pack(packed, squares)
    largest = cx.binary('neg', cx.reduce(cx.binary('neg', packed), 'min_cols'))
    cutoff = cx.binary('scale', largest, (size * 2.**-23) ** 2)
    floor = cx.temp(size, 1)
    cx.pack(floor, cx.spread(cutoff, size))
    inverse = emit_recip_or(cx, squares, cx.binary('greater', squares, floor), 0.)
    factors = cx.binary('mul', augmented.cols(size), inverse)
    correction = cx.temp(1, fields['movable'].shape[1])
    cx.issue('fill', correction, correction, 0.)
    for index in range(size):
        mark = cx.mark()
        cx.pack(packed, cx.binary('mul', matrix.cols(index), factors))
        delta = cx.select(fields['responsive'].rows(index // 6, 1), cx.reduce(packed), 0.)
        multiplier = fields['multiplier'].rows(index, 1)
        cx.issue('add', multiplier, multiplier, delta)
        term = cx.binary('mul', fields['movable'].rows(index, 1), cx.spread(delta, correction.shape[1]))
        cx.issue('add', correction, correction, term)
        cx.rewind(mark)
    move = cx.temp(*points.shape)
    cx.pack(move, correction)
    for axis in range(3):
        current = points.rows(axis, 1)
        cx.issue('copy_if', current, cx.binary('add', current, move.rows(axis, 1)), fields['dynamic'])


def emit(cx, model, constants):
    particles, regions, dt, iterations = model
    fields = cx.fields
    valid, dynamic = fields['valid'], fields['dynamic']
    cx.issue('copy', dynamic, valid)
    zero = cx.temp(1, particles, nl.int32)
    cx.issue('fill', zero, zero, 0)
    cx.issue('copy_if', dynamic, zero, fields['fixed'])
    inverse = _inverse(cx, fields['mass'], dynamic)
    mobility = cx.temp(1, 3 * particles)
    points = cx.temp(3, particles)
    predicted = fields['predicted_position']
    speed = cx.binary('add', fields['velocity'], cx.binary('scale', fields['acceleration'], dt))
    advance = cx.binary('add', fields['position'], cx.binary('scale', speed, dt))
    mask = cx.temp(particles, 1)
    cx.pack(mask, valid)
    moving = cx.temp(particles, 1)
    cx.pack(moving, dynamic)
    cx.issue('fill', predicted, predicted, 0.)
    for axis in range(3):
        cx.issue('copy', mobility.cols(axis * particles, particles), inverse)
        cx.issue('copy_if', predicted.cols(axis), fields['position'].cols(axis), mask)
        cx.issue('copy_if', predicted.cols(axis), advance.cols(axis), moving)
        cx.pack(points.rows(axis, 1), predicted.cols(axis))
    weights = []
    alpha = cx.temp(6 * regions, 1)
    for region in range(regions):
        member = cx.select(fields['membership'].rows(region, 1), cx.binary('copy', valid), 0.)
        weight = cx.select(member, fields['mass'], 0.)
        total = cx.reduce(weight)
        occupied = fields['occupied'].rows(region, 1)
        cx.issue('greater', occupied, total, cx.binary('fill', total, 0.))
        reciprocal = _inverse(cx, total, occupied)
        fraction = cx.binary('mul', weight, cx.spread(reciprocal, particles))
        weights.append((member, weight, reciprocal, fraction))
        compliance = cx.select(cx.spread(occupied, 6), fields['compliance'].rows(region, 1), 0.)
        cx.pack(alpha.rows(6 * region, 6), cx.binary('scale', compliance, 1. / float(np.float32(dt) ** 2)))
    cx.issue('fill', fields['multiplier'], fields['multiplier'], 0.)
    size = 6 * regions
    fields['jacobian'] = cx.temp(size, 3 * particles)
    fields['movable'] = cx.temp(size, 3 * particles)
    augmented = cx.temp(size, size + 1)
    start = len(cx.ops)
    initial_counts = cx.instructions.copy()
    _measure(cx, points, weights, mobility)
    measured = len(cx.ops)
    measured_counts = cx.instructions.copy()
    mark = cx.mark()
    _assemble(cx, augmented, alpha)
    cx.rewind(mark)
    assembled = len(cx.ops)
    before_rotation = cx.instructions.copy()
    _rotate(cx, augmented)
    after_rotation = cx.instructions.copy()
    cx.rewind(mark)
    rotated = len(cx.ops)
    _commit(cx, augmented, points)
    cx.rewind(mark)
    committed = len(cx.ops)
    rounds = 8 * (size - 1)
    for engine, count in cx.instructions.items():
        rotation = after_rotation[engine] - before_rotation[engine]
        step = count - initial_counts[engine] + (rounds - 1) * rotation
        cx.instructions[engine] = measured_counts[engine] + iterations * step
    projected = fields['projected_position']
    recovered = fields['recovered_velocity']
    cx.issue('fill', recovered, recovered, 0.)
    for axis in range(3):
        cx.pack(projected.cols(axis), points.rows(axis, 1))
        diff = cx.binary('sub', projected.cols(axis), fields['position'].cols(axis))
        cx.issue('copy_if', recovered.cols(axis), cx.binary('scale', diff, 1. / dt), moving)
        for index in range(size):
            values = fields['jacobian'].rows(index, 1).cols(axis * particles, particles)
            cx.pack(fields['gradient'].rows(index * particles, particles).cols(axis), values)
    return start, measured, assembled, rotated, committed, rounds


def build(nparticle, nregion, timestep, iterations, G=1):
    """Build for static sizes and step. Broadcast shared membership over environments before batching."""
    if min(nparticle, nregion) < 1 or not np.isfinite(timestep) or timestep <= 0:
        raise ValueError('positive particle count, region count and finite positive timestep required')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    cx = _Tiles(G)
    sizes = dict.fromkeys(('mass', 'valid', 'fixed', 'dynamic'), (1, nparticle))
    sizes.update(membership=(nregion, nparticle), frame=(nregion, 9), target=(nregion, 9), compliance=(nregion, 6),
                 center=(nregion, 3), tensor=(nregion, 9), error=(6 * nregion, 1), multiplier=(6 * nregion, 1),
                 gradient=(6 * nregion * nparticle, 3), occupied=(nregion, 1), responsive=(nregion, 1))
    for name in (*BINDING.reads, *BINDING.writes):
        cx.fields[name] = cx.temp(*sizes.get(name, (nparticle, 3)), nl.int32 if name in _BITS else nl.float32)
    model = nparticle, nregion, float(np.float32(timestep)), int(iterations)
    start, measured, assembled, rotated, committed, rounds = emit(cx, model, ())
    shapes, dtypes = tuple(cx.shapes), tuple(cx.dtypes)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)
    before, measure = tuple(cx.ops[:start]), tuple(cx.ops[start:measured])
    assemble, rotate = tuple(cx.ops[measured:assembled]), tuple(cx.ops[assembled:rotated])
    commit, after = tuple(cx.ops[rotated:committed]), tuple(cx.ops[committed:])
    steps = int(iterations)

    @nki.jit
    def inertia_kernel(position, velocity, acceleration, mass, membership, fixed, valid, frame, target, compliance):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (position, velocity, acceleration, mass, membership, fixed, valid, frame, target, compliance)
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        _execute(slots, before)

        def pairing(index):
            _execute(slots, rotate)

        def project(index):
            _execute(slots, measure)
            _execute(slots, assemble)
            nl.fori_loop(0, rounds, pairing, unroll=False)
            _execute(slots, commit)

        if steps > 0:
            nl.fori_loop(0, steps, project, unroll=False)
        _execute(slots, measure)
        _execute(slots, after)
        result = []
        for slot in outputs:
            out = nl.ndarray(shapes[slot], dtype=dtypes[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[slot])
            result.append(out)
        return tuple(result)

    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError(cx.slot_bytes)
    types = tuple(np.int32 if name in _BITS else np.float32 for name in BINDING.reads)
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       inertia_kernel, shapes[:len(types)], types)
