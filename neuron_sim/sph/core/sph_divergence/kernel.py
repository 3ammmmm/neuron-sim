"""Velocity projection with resident directed Jacobian blocks and Jacobi histories."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import _release, emit_dot3
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.sph.core.sph_density_projection.kernel import _edge_op, _exact, _Graph, _scale, _zero
from neuron_sim.sph.core.sph_force_accumulate import execute_ops
from neuron_sim.types import Binding

BINDING = Binding('sph_divergence', ('vel', 'mass', 'density', 'valid', 'fixed', 'pair', 'pair_valid', 'grad_i'),
                  ('divergence', 'response', 'no_response', 'pressure_delta', 'velocity_delta', 'vel'))


def _positive(cx, field, zero):
    result = cx.binary('greater', field, zero)
    finite = cx.binary('le', field, float(np.finfo(np.float32).max))
    cx.issue('mul', result, result, finite)
    cx.release(finite)
    return result


def _accumulate(cx, graph, target, terms, operation='add'):
    """Use -0 as the additive identity so nonowners retain signed zero impulses."""
    scratch = cx.temp(*target.shape)
    for slot, end, owner in graph.owners:
        cx.issue('fill', scratch, scratch, 0.)
        if operation == 'add' and target.shape[1] == 3:
            cx.issue('neg', scratch, scratch)
        _edge_op(cx, 'sph_select', scratch, terms[end].rows(slot, 1), owner)
        cx.issue(operation, target, target, scratch)
    cx.release(scratch)


def _jacobian(cx, graph, volume, inverse, mobile):
    volumes = graph.gather(volume)
    blocks = [_scale(cx, graph.grad, weight) for weight in reversed(volumes)]
    cx.issue('neg', blocks[1], blocks[1])
    _release(cx, *volumes)
    center = _zero(cx, graph.particles, 3)
    _accumulate(cx, graph, center, blocks, 'sub')
    diagonal = emit_dot3(cx, center, center)
    cx.issue('mul', diagonal, diagonal, inverse)
    weights = graph.gather(inverse)
    terms = [emit_dot3(cx, block, block) for block in blocks]
    for term, weight in zip(terms, reversed(weights), strict=True):
        cx.issue('mul', term, term, weight)
    _accumulate(cx, graph, diagonal, terms)
    response = cx.select(mobile, diagonal, 0.)
    _release(cx, *weights, *terms, diagonal)
    return blocks, center, response


def _measure(cx, graph, velocity, blocks, current):
    left, right = graph.gather(velocity)
    relative = cx.binary('sub', right, left)
    cx.issue('sub', left, left, right)
    terms = (emit_dot3(cx, blocks[0], relative), emit_dot3(cx, blocks[1], left))
    cx.issue('fill', current, current, 0.)
    _accumulate(cx, graph, current, terms)
    _release(cx, left, right, relative, *terms)


def emit(cx, iterations):
    """Emit all rounds into the caller's context, including a fresh exit measurement."""
    initial, mass, density, valid, fixed, pair, enabled, grad = (cx.fields[name] for name in BINDING.reads)
    particles = mass.shape[0]
    zero = _zero(cx, particles)
    active = _positive(cx, mass, zero)
    dense = _positive(cx, density, zero)
    cx.issue('mul', active, active, dense)
    cx.issue('mul', active, active, valid)
    mobile = cx.binary('lt', fixed, 1)
    cx.issue('mul', mobile, mobile, active)
    volume = emit_recip_or(cx, density, active, 0., seed=_exact, steps=0)
    clean = cx.select(active, mass, 0.)
    cx.issue('mul', volume, volume, clean)
    inverse = emit_recip_or(cx, mass, mobile, 0., seed=_exact, steps=0)
    _release(cx, clean, dense)
    graph = _Graph(cx, pair, enabled, active, grad)
    blocks, center, response = _jacobian(cx, graph, volume, inverse, mobile)
    solve = _positive(cx, response, zero)
    no_response = cx.temp(particles, 1, nl.int32)
    cx.issue('lt', no_response, solve, 1.)
    _release(cx, active, mobile, volume, zero)
    velocity = cx.binary('copy', initial)
    divergence = cx.temp((iterations + 1) * particles, 1)
    pressure = _zero(cx, max(1, iterations) * particles)
    changes = _zero(cx, max(1, iterations) * particles, 3)
    if iterations:
        gain = emit_recip_or(cx, response, solve, 0., seed=_exact, steps=0)
    for step in range(iterations + 1):
        offset = step * particles
        current = divergence.rows(offset, particles)
        _measure(cx, graph, velocity, blocks, current)
        if step == iterations:
            break
        delta = pressure.rows(offset, particles)
        compress = cx.binary('lt', current, 0.)
        cx.issue('mul', compress, compress, solve)
        half = cx.binary('scale', current, -.5)
        cx.issue('mul', half, half, gain)
        cx.issue('copy_if', delta, half, compress)
        _release(cx, compress, half)
        impulse = _scale(cx, center, delta)
        endpoints = graph.gather(delta)
        terms = [_scale(cx, block, weight) for block, weight in zip(blocks, endpoints, strict=True)]
        _accumulate(cx, graph, impulse, terms[::-1])
        _release(cx, *terms, *endpoints)
        change = changes.rows(offset, particles)
        updated = cx.temp(particles, 1)
        for axis in range(3):
            cx.issue('mul', change.cols(axis), impulse.cols(axis), inverse)
            cx.issue('add', updated, velocity.cols(axis), change.cols(axis))
            cx.issue('copy_if', velocity.cols(axis), updated, solve)
        _release(cx, impulse, updated)
    if iterations:
        cx.release(gain)
    graph.release()
    _release(cx, *blocks, center, inverse, solve)
    return divergence, response, no_response, pressure, changes, velocity


def build(nparticle, nslot, iterations, *, G=1):
    if not nparticle or any(not isinstance(size, (int, np.integer)) or size < 0
                            for size in (nparticle, nslot, iterations)):
        raise ValueError('expected positive particle count and nonnegative slots and rounds')
    cx = _conv.Context(G)
    slots = max(1, int(nslot))
    dimensions = ((nparticle, 3), *((nparticle, 1),) * 4, (slots, 2), (slots, 1), (slots, 3))
    for name, shape in zip(BINDING.reads, dimensions, strict=True):
        dtype = nl.int32 if name in ('valid', 'fixed', 'pair', 'pair_valid') else nl.float32
        cx.fields[name] = cx.temp(*shape, dtype)
    indices = tuple(tile.slot for tile in emit(cx, int(iterations)))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    inputs = len(BINDING.reads)
    cx.instructions['DMA'] = inputs + len(indices)

    @nki.jit
    def kernel(vel, mass, density, valid, fixed, pair, pair_valid, grad_i):
        buffers = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        for idx, source in enumerate((vel, mass, density, valid, fixed, pair, pair_valid, grad_i)):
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


def run(vel, mass, density, valid, fixed, pair, pair_valid, grad_i, iterations, *, G=1):
    """Validate and batch the divergence interface for float32 NKI simulation."""
    vel = np.asarray(vel)
    if vel.ndim != 3 or vel.shape[-1] != 3 or vel.dtype != np.float32:
        raise ValueError('expected float32 vel (env, particle, 3)')
    nenv, particles = vel.shape[:2]
    mass, density = np.asarray(mass, np.float32), np.asarray(density, np.float32)
    valid, fixed = np.asarray(valid, bool), np.asarray(fixed, bool)
    if not mass.shape == density.shape == valid.shape == fixed.shape == vel.shape[:2]:
        raise ValueError('particle fields must match vel')
    pair, enabled, grad = np.asarray(pair), np.asarray(pair_valid, bool), np.asarray(grad_i, np.float32)
    if enabled.ndim != 2 or len(enabled) != nenv or pair.shape != (*enabled.shape, 2) or pair.dtype.kind not in 'iu':
        raise ValueError('expected integer pair (env, slot, 2) and pair_valid (env, slot)')
    if grad.shape != (*enabled.shape, 3):
        raise ValueError('expected grad_i (env, slot, 3)')
    for first, second in pair[enabled]:
        if not (0 <= first < particles and 0 <= second < particles and first != second):
            raise ValueError('enabled pairs require distinct local particle IDs')
    kernel = build(max(1, particles), enabled.shape[1], iterations, G=G)
    history = (nenv, int(iterations), particles)
    shapes = ((nenv, int(iterations) + 1, particles), mass.shape, mass.shape, history, (*history, 3), vel.shape)
    outputs = {name: np.empty(shape, bool if name == 'no_response' else np.float32)
               for name, shape in zip(kernel.writes, shapes, strict=True)}
    if not particles:
        return outputs
    if not enabled.shape[1]:
        pair = np.zeros((nenv, 1, 2), np.int32)
        enabled = np.zeros((nenv, 1), bool)
        grad = np.zeros((nenv, 1, 3), np.float32)
    data = SimpleNamespace(nenv=nenv, vel=vel, mass=mass, density=density, valid=valid, fixed=fixed,
                           pair=pair, pair_valid=enabled, grad_i=grad)
    width = 128 * G
    for batch, args in enumerate(kernel.batches(data)):
        for target, actual in zip(outputs.values(), kernel.simulate_batch(*args), strict=True):
            chunk = target[batch * width:(batch + 1) * width]
            if chunk.size:
                chunk[:] = actual.reshape(width, *target.shape[1:])[:len(chunk)]
    return outputs
