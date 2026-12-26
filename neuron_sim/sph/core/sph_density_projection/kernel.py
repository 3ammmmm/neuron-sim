"""Fixed-round SPH projection with runtime edges and slot-ordered scatter."""

from math import isfinite
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import _release, emit_dot3
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.sph.core.sph_force_accumulate import execute_ops
from neuron_sim.types import Binding

BINDING = Binding('sph_density_projection',
                  ('pos', 'predicted_vel', 'mass', 'density', 'reference_density', 'valid', 'fixed',
                   'pair', 'pair_valid', 'grad_i', 'dt'),
                  ('density_rate', 'predicted_density', 'constraint', 'denominator', 'pressure_delta', 'vel', 'pos'))


def _zero(cx, rows, width=1):
    tile = cx.temp(rows, width)
    cx.issue('fill', tile, tile, 0.)
    return tile


def _edge_op(cx, op, dst, source, operand):
    cx.ops.append((op, dst.ref(), source.ref(), operand.ref()))
    cx.instructions['Vector'] += 1


def _scale(cx, vector, scalar):
    result = cx.temp(*vector.shape)
    for axis in range(3):
        cx.issue('mul', result.cols(axis), vector.cols(axis), scalar)
    return result


class _Graph:
    """Cache both directions of the per-environment incidence masks across rounds."""

    def __init__(self, cx, pair, enabled, active, gradient):
        self.cx = cx
        self.particles = active.shape[0]
        self.slots = pair.shape[0]
        ordinal = cx.temp(self.particles, 1, nl.int32)
        self.matches = [[], []]
        for particle in range(self.particles):
            row = ordinal.rows(particle, 1)
            cx.issue('fill', row, row, particle)
            for end in range(2):
                mask = cx.temp(self.slots, 1, nl.int32)
                _edge_op(cx, 'sph_match', mask, pair.cols(end), row)
                self.matches[end].append(mask)
        first, second = self.gather(active)
        keep = cx.binary('mul', first, second)
        cx.issue('mul', keep, keep, enabled)
        self.grad = _zero(cx, self.slots, 3)
        for axis in range(3):
            cx.issue('copy_if', self.grad.cols(axis), gradient.cols(axis), keep)
        for masks in self.matches:
            for mask in masks:
                cx.issue('mul', mask, mask, keep)
        self.owners = []
        for slot in range(self.slots):
            for end in range(2):
                owner = cx.temp(self.particles, 1, nl.int32)
                _edge_op(cx, 'sph_match', owner, ordinal, pair.rows(slot, 1).cols(end))
                cx.issue('mul_rows', owner, owner, keep.rows(slot, 1))
                self.owners.append((slot, end, owner))
        _release(cx, ordinal, first, second, keep)

    def gather(self, field):
        result = []
        for masks in self.matches:
            values = _zero(self.cx, self.slots, field.shape[1])
            for particle, mask in enumerate(masks):
                _edge_op(self.cx, 'sph_select', values, field.rows(particle, 1), mask)
            result.append(values)
        return result

    def scatter(self, field, weights, signs=('add', 'add')):
        cx = self.cx
        terms = [_scale(cx, field, weight) if field.shape[1] == 3 else cx.binary('mul', field, weight)
                 for weight in reversed(weights)]
        total = _zero(cx, self.particles, field.shape[1])
        contribution = cx.temp(*total.shape)
        for slot, end, owner in self.owners:
            cx.issue('fill', contribution, contribution, 0.)
            _edge_op(cx, 'sph_select', contribution, terms[end].rows(slot, 1), owner)
            cx.issue(signs[end], total, total, contribution)
        _release(cx, contribution, *terms)
        return total

    def release(self):
        self.cx.release(self.grad)
        for masks in self.matches:
            _release(self.cx, *masks)
        for _, _, owner in self.owners:
            self.cx.release(owner)


def _diagonal(cx, graph, mass, mobile, weights, step, minimum):
    summed = graph.scatter(graph.grad, weights, ('add', 'sub'))
    norm = emit_dot3(cx, summed, summed)
    moving_mass = cx.binary('mul', mobile, mass)
    moving_weights = graph.gather(moving_mass)
    length = emit_dot3(cx, graph.grad, graph.grad)
    diagonal = graph.scatter(length, moving_weights)
    cx.issue('mul', diagonal, diagonal, mass)
    cx.issue('add', norm, norm, diagonal)
    squared = cx.binary('mul', step)
    cx.issue('mul_rows', norm, norm, squared)
    _release(cx, summed, moving_mass, *moving_weights, length, diagonal, squared)
    count = _zero(cx, graph.particles)
    for _, _, owner in graph.owners:
        cx.issue('add', count, count, owner)
    enough = cx.binary('ge', count, minimum)
    cx.issue('mul', enough, enough, mobile)
    cx.issue('fill', count, count, 0.)
    positive = cx.binary('greater', norm, count)
    cx.issue('mul', enough, enough, positive)
    _release(cx, count, positive)
    return norm, enough


def _exact(cx, value):
    return cx.binary('recip_exact', value)


def emit(cx, iterations, min_neighbors):
    """Emit the projection from resident input fields, returning resident output tiles."""
    pos, velocity, mass, density, rest, valid, fixed, pair, enabled, grad, step = (
        cx.fields[name] for name in BINDING.reads)
    particles = mass.shape[0]
    zero = _zero(cx, particles)
    active = cx.binary('greater', mass, zero)
    finite = cx.binary('le', mass, float(np.finfo(np.float32).max))
    cx.issue('mul', active, active, finite)
    cx.issue('mul', active, active, valid)
    mobile = cx.binary('lt', fixed, 1)
    cx.issue('mul', mobile, mobile, active)
    clean = cx.select(active, mass, 0.)
    initial = cx.select(active, density, 0.)
    reference = cx.select(active, rest, 0.)
    graph = _Graph(cx, pair, enabled, active, grad)
    weights = graph.gather(clean)
    denominator, solve = _diagonal(cx, graph, clean, mobile, weights, step, min_neighbors)
    _release(cx, finite, active, clean)
    rate, prediction, excess = (cx.temp((iterations + 1) * particles, 1) for _ in range(3))
    pressure = _zero(cx, max(1, iterations) * particles)
    vel = cx.binary('copy', velocity)
    if iterations:
        inverse = emit_recip_or(cx, denominator, solve, 0., seed=_exact, steps=0)
    for iteration in range(iterations + 1):
        offset = iteration * particles
        current, predicted, residual = (tile.rows(offset, particles) for tile in (rate, prediction, excess))
        first, second = graph.gather(vel)
        cx.issue('sub', first, first, second)
        speed = emit_dot3(cx, first, graph.grad)
        total = graph.scatter(speed, weights)
        cx.issue('copy', current, total)
        cx.issue('mul_rows', predicted, current, step)
        cx.issue('add', predicted, initial, predicted)
        cx.issue('sub', residual, predicted, reference)
        negative = cx.binary('lt', residual, 0.)
        cx.issue('copy_if', residual, zero, negative)
        _release(cx, first, second, speed, total, negative)
        if iteration == iterations:
            break
        delta = pressure.rows(offset, particles)
        half = cx.binary('scale', residual, .5)
        cx.issue('mul', half, half, inverse)
        cx.issue('copy_if', delta, half, solve)
        left, right = graph.gather(delta)
        cx.issue('add', left, left, right)
        cx.issue('mul_rows', left, left, step)
        response = _scale(cx, graph.grad, left)
        change = graph.scatter(response, weights, ('sub', 'add'))
        cx.issue('add', change, vel, change)
        for axis in range(3):
            cx.issue('copy_if', vel.cols(axis), change.cols(axis), mobile)
        _release(cx, half, left, right, response, change)
    if iterations:
        cx.release(inverse)
    graph.release()
    moved = cx.binary('mul_rows', mobile, step)
    cx.issue('greater', moved, moved, zero)
    result = cx.binary('copy', pos)
    advance = cx.temp(particles, 1)
    for axis in range(3):
        cx.issue('mul_rows', advance, vel.cols(axis), step)
        cx.issue('add', advance, pos.cols(axis), advance)
        cx.issue('copy_if', result.cols(axis), advance, moved)
    _release(cx, zero, mobile, initial, reference, *weights, solve, moved, advance)
    return rate, prediction, excess, denominator, pressure, vel, result


def build(nparticle, nslot, iterations, *, min_neighbors=1, G=1):
    if any(not isinstance(size, (int, np.integer)) or size < 0
           for size in (nparticle, nslot, iterations, min_neighbors)) or not nparticle:
        raise ValueError('expected positive particle count and nonnegative slots, rounds and minimum')
    cx = _conv.Context(G)
    slots = max(1, nslot)
    dimensions = ((nparticle, 3), (nparticle, 3), *((nparticle, 1),) * 5,
                  (slots, 2), (slots, 1), (slots, 3), (1, 1))
    for name, shape in zip(BINDING.reads, dimensions, strict=True):
        dtype = nl.int32 if name in ('valid', 'fixed', 'pair', 'pair_valid') else nl.float32
        cx.fields[name] = cx.temp(*shape, dtype)
    indices = tuple(tile.slot for tile in emit(cx, int(iterations), int(min_neighbors)))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    inputs = len(BINDING.reads)
    cx.instructions['DMA'] = inputs + len(indices)

    @nki.jit
    def kernel(pos, predicted_vel, mass, density, reference_density, valid, fixed, pair, pair_valid, grad_i, dt):
        buffers = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        for idx, source in enumerate((pos, predicted_vel, mass, density, reference_density, valid, fixed,
                                      pair, pair_valid, grad_i, dt)):
            nisa.dma_copy(dst=buffers[idx], src=source)
        execute_ops(buffers, ops)
        results = []
        for idx in indices:
            target = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=buffers[idx])
            results.append(target)
        return tuple(results)

    types = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:inputs])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:inputs], types)


def run(pos, predicted_vel, mass, density, reference_density, valid, fixed, pair, pair_valid, grad_i, dt,
        iterations, *, min_neighbors=1, G=1):
    """Validate the projection arrays and simulate the physical batches at float32 precision."""
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.shape[2] != 3 or pos.dtype != np.float32:
        raise ValueError('expected float32 pos (env, particle, 3)')
    nenv, particles = pos.shape[:2]
    velocity = np.asarray(predicted_vel, np.float32)
    fields = (np.asarray(mass, np.float32), np.asarray(density, np.float32),
              np.asarray(valid, bool), np.asarray(fixed, bool))
    if velocity.shape != pos.shape or any(field.shape != pos.shape[:2] for field in fields):
        raise ValueError('particle fields must match pos')
    rest = np.broadcast_to(np.asarray(reference_density, np.float32), pos.shape[:2])
    step = np.broadcast_to(np.asarray(dt, np.float32), (nenv,))
    if any(not isfinite(value) or value < 0 for value in step):
        raise ValueError('expected finite nonnegative dt')
    pair = np.asarray(pair)
    enabled = np.asarray(pair_valid, bool)
    grad = np.asarray(grad_i, np.float32)
    if enabled.ndim != 2 or len(enabled) != nenv or pair.shape != (*enabled.shape, 2) or pair.dtype.kind not in 'iu':
        raise ValueError('expected integer pair (env, slot, 2) and pair_valid (env, slot)')
    if grad.shape != (*enabled.shape, 3):
        raise ValueError('expected grad_i (env, slot, 3)')
    for first, second in pair[enabled]:
        if not (0 <= first < particles and 0 <= second < particles and first != second):
            raise ValueError('enabled pairs require distinct local particle IDs')
    kernel = build(max(1, particles), enabled.shape[1], iterations, min_neighbors=min_neighbors, G=G)
    history = (nenv, iterations + 1, particles)
    shapes = (history, history, history, pos.shape[:2], (nenv, iterations, particles), pos.shape, pos.shape)
    outputs = {name: np.empty(shape, np.float32) for name, shape in zip(kernel.writes, shapes, strict=True)}
    if not particles:
        return outputs
    if not enabled.shape[1]:
        pair = np.zeros((nenv, 1, 2), np.int32)
        enabled = np.zeros((nenv, 1), bool)
        grad = np.zeros((nenv, 1, 3), np.float32)
    data = SimpleNamespace(nenv=nenv, pos=pos, predicted_vel=velocity, mass=fields[0], density=fields[1],
                           reference_density=rest, valid=fields[2], fixed=fields[3], pair=pair, pair_valid=enabled,
                           grad_i=grad, dt=step)
    width = 128 * G
    for batch, args in enumerate(kernel.batches(data)):
        for target, actual in zip(outputs.values(), kernel.simulate_batch(*args), strict=True):
            chunk = target[batch * width:(batch + 1) * width]
            if chunk.size:
                chunk[:] = actual.reshape(width, *target.shape[1:])[:len(chunk)]
    return outputs
