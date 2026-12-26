"""Resident moving-mesh SPH heat exchange, with static triangle incidence."""

from collections import Counter
from math import comb, perm
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import (
    CAPACITY,
    CapacityError,
    Context,
    Kernel,
    execute_ops,
    gather_static,
    scatter_add_static,
)
from neuron_sim.primitives.vector_math.kernel import emit_cross, emit_dot3
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.coupling.deformable.sph_cloth_heat.static import BINDING


def _positive(cx, value):
    return cx.binary('greater', value, cx.binary('fill', value, 0.))


def _finite(cx, value):
    exponent = cx.binary('mask_bits', value, 0x7f800000)
    cx.issue('lt', exponent, exponent, float('inf'))
    if value.shape[1] == 1:
        return exponent
    result = cx.temp(value.shape[0], 1)
    cx.issue('min_cols', result, exponent)
    return result


def _validate(cx, pos, temp, capacity, valid, points, node_temp, node_capacity, fixed, resistance, radius, step,
              particle_fixed):
    good = _finite(cx, step)
    cx.issue('mul', good, good, cx.binary('ge', step, 0.))
    for value in (radius, resistance):
        cx.issue('mul', good, good, _finite(cx, value))
        cx.issue('mul', good, good, _positive(cx, value))
    for xyz, degrees, cap, mask, cloth in ((pos, temp, capacity, valid, False),
                                           (points, node_temp, node_capacity, fixed, True)):
        legal = cx.binary('mul', _finite(cx, cap), _positive(cx, cap))
        held = fixed if cloth else particle_fixed
        if held is not None:
            legal = cx.select(held, cx.binary('fill', legal, 1.), legal)
        for field in (xyz, degrees):
            cx.issue('mul', legal, legal, _finite(cx, field))
        if not cloth:
            legal = cx.select(mask, legal, 1.)
        for row in range(legal.shape[0]):
            cx.issue('mul', good, good, legal.rows(row, 1))
    return good


def _clean_xyz(cx, xyz, mask):
    clean = cx.binary('fill', xyz, 0.)
    for axis in range(3):
        cx.issue('copy_if', clean.cols(axis), xyz.cols(axis), mask)
    return clean


def _geometry(cx, points, nodes, bary, shares):
    corners = [gather_static(cx, points, column) for column in nodes.T]
    normal = emit_cross(cx, *(cx.binary('sub', corner, corners[0]) for corner in corners[1:]))
    norm2 = emit_dot3(cx, normal, normal)
    inverse = emit_rsqrt(cx, cx.select(_positive(cx, norm2), norm2, 1.))
    area = cx.binary('mul', norm2, inverse)
    centers = cx.binary('fill', normal, 0.)
    for sample, share in enumerate(shares):
        part = area.rows(sample, 1)
        cx.issue('scale', part, part, .5 / int(share))
        center = centers.rows(sample, 1)
        for corner, fraction in zip(corners, bary[sample], strict=True):
            term = cx.binary('scale', corner.rows(sample, 1), float(fraction))
            cx.issue('add', center, center, term)
            cx.release(term)
    return centers, area


def _duration(cx, rate, step):
    """Stable (1-exp(-x))/rate via the odd/even parts of diagonal Padé [13/13]."""
    argument = cx.binary('mul_rows', rate, step)
    small = cx.binary('lt', argument, 18.)
    bounded = cx.select(small, argument, 0.)
    squared = cx.binary('mul', bounded)
    coeff = [comb(13, power) / perm(26, power) for power in range(14)]

    def polynomial(terms):
        value = cx.binary('fill', rate, terms[-1])
        for term in reversed(terms[:-1]):
            cx.issue('mul', value, value, squared)
            cx.issue('offset', value, value, term)
        return value

    even, odd = polynomial(coeff[::2]), polynomial(coeff[1::2])
    denominator = cx.binary('add', even, cx.binary('mul', bounded, odd))
    ratio = cx.binary('mul', cx.binary('scale', odd, 2.), emit_recip(cx, denominator))
    saturated = emit_recip(cx, cx.select(small, cx.binary('fill', rate, 1.), rate))
    return cx.select(small, cx.binary('mul_rows', ratio, step), saturated)


def _assemble(cx, template, indices, values):
    total = cx.binary('fill', template, 0.)
    scatter_add_static(cx, total, indices, values)
    return total


def _relaxation(cx, step, particle_rate, node_rate, held):
    op = cx.binary
    maximum = op('fill', step, 0.)
    for rates in (particle_rate, node_rate):
        for row in range(rates.shape[0]):
            candidate = rates.rows(row, 1)
            larger = op('greater', candidate, maximum)
            cx.issue('copy_if', maximum, candidate, larger)
            cx.release(larger)
    denominator = op('offset', op('mul', op('scale', step, 2.), maximum), 1.)
    alpha = op('mul_rows', op('fill', held, 1.), emit_recip(cx, denominator))
    return cx.select(held, op('fill', held, 1.), alpha)


def emit(cx, nodes, bary, shares, pos, temp, capacity, valid, points, node_temp, node_capacity, fixed,
         resistance, radius, step, particle_fixed=None, *, iterations=None):
    """Emit both incidence reductions before committing either temperature."""
    op = cx.binary
    valid, fixed = op('copy', valid), op('copy', fixed)
    if iterations is not None:
        particle_fixed = op('copy', particle_fixed)
    good = _validate(cx, pos, temp, capacity, valid, points, node_temp, node_capacity, fixed, resistance, radius,
                     step, particle_fixed)
    bad = cx.temp(1, 1, nl.int32)
    cx.issue('lt', bad, good, .5)
    active = op('mul_rows', valid, good)
    moving = op('mul_rows', op('lt', fixed, .5), good)
    node_ok = op('mul_rows', op('fill', fixed, 1.), good)
    step = cx.select(good, step, 0.)
    radius = cx.select(good, radius, 1.)
    centers, area = _geometry(cx, _clean_xyz(cx, points, node_ok), nodes, bary, shares)
    particles = [particle for particle in range(pos.shape[0]) for _ in nodes]
    samples = list(range(len(nodes))) * pos.shape[0]
    delta = op('sub', gather_static(cx, _clean_xyz(cx, pos, active), particles), gather_static(cx, centers, samples))
    distance2 = emit_dot3(cx, delta, delta)
    radius2 = op('mul', radius)
    scaled = op('mul_rows', distance2, emit_recip(cx, radius2))
    support = op('sub', op('fill', scaled, 1.), scaled)
    limit = op('mul_rows', op('fill', distance2, 1.), radius2)
    inside = op('mul', op('greater', limit, distance2), gather_static(cx, active, particles))
    cx.issue('mul', inside, inside, _positive(cx, support))
    weight = cx.select(inside, op('mul', op('mul', support), gather_static(cx, area, samples)), 0.)
    base = op('mul_rows', weight, emit_recip(cx, cx.select(good, resistance, 1.)))
    pairs = [edge // 3 for edge in range(3 * len(samples))]
    owners = [particles[pair] for pair in pairs]
    vertices = nodes[samples].ravel()
    conductance = cx.temp(len(owners), 1)
    for edge, fraction in enumerate(bary[samples].ravel()):
        cx.issue('scale', conductance.rows(edge, 1), base.rows(edge // 3, 1), float(fraction))

    def node_sum(values):
        per_corner = op('copy', values.rows(0, nodes.size))
        for start in range(nodes.size, len(owners), nodes.size):
            cx.issue('add', per_corner, per_corner, values.rows(start, nodes.size))
        total = _assemble(cx, node_temp, nodes.ravel(), per_corner)
        cx.release(per_corner)
        return total

    free = active if iterations is None else op('mul', active, op('lt', particle_fixed, .5))
    particle_inverse = emit_recip_or(cx, capacity, free, 0.)
    node_inverse = emit_recip_or(cx, node_capacity, moving, 0.)
    particle_rate = op('mul', _assemble(cx, temp, owners, conductance), particle_inverse)
    node_rate = op('mul', node_sum(conductance), node_inverse)
    if iterations is None:
        rate = op('add', gather_static(cx, particle_rate, owners), gather_static(cx, node_rate, vertices))
        transfer = op('mul', conductance, _duration(cx, rate, step))
        sweeps = 1
    else:
        held = op('mul', gather_static(cx, particle_fixed, owners), gather_static(cx, fixed, vertices))
        relax = _relaxation(cx, step, particle_rate, node_rate, held)
        transfer = op('mul_rows', conductance, step)
        sweeps = iterations

    def commit(before, energy, inverse):
        change = op('mul', energy, inverse)
        magnitude = op('abs', change)
        zero = op('fill', energy, 0.)
        changed = op('greater', magnitude, zero)
        candidate = op('add', before, change)
        result = cx.select(changed, candidate, before)
        for scratch in (change, magnitude, zero, changed, candidate):
            cx.release(scratch)
        return result

    exchange = op('fill', conductance, 0.)
    heat, node_heat = op('fill', temp, 0.), op('fill', node_temp, 0.)
    updated, node_updated = op('copy', temp), op('copy', node_temp)
    for _ in range(sweeps):
        clean = cx.select(active, updated, 0.)
        clean_nodes = cx.select(node_ok, node_updated, 0.)
        particle_values = gather_static(cx, clean, owners)
        target = gather_static(cx, clean_nodes, vertices)
        for scratch in (clean, clean_nodes, updated, node_updated, heat, node_heat):
            cx.release(scratch)
        cx.issue('sub', target, target, particle_values)
        cx.release(particle_values)
        cx.issue('mul', target, target, transfer)
        if iterations is not None:
            cx.issue('sub', target, target, exchange)
            cx.issue('mul', target, target, relax)
            cx.issue('add', exchange, exchange, target)
        else:
            cx.issue('copy', exchange, target)
        cx.release(target)
        heat = _assemble(cx, temp, owners, exchange)
        node_heat = node_sum(exchange)
        cx.issue('neg', node_heat, node_heat)
        updated = commit(temp, heat, particle_inverse)
        node_updated = commit(node_temp, node_heat, node_inverse)
    pair_heat = _assemble(cx, weight, pairs, exchange)
    power = op('mul_rows', pair_heat, emit_recip_or(cx, step, _positive(cx, step), 0.))
    fixed_heat = cx.select(fixed, node_heat, 0.)
    external = op('neg', _assemble(cx, step, [0] * points.shape[0], fixed_heat))

    outputs = (centers, area, weight, power, exchange, heat, node_heat, fixed_heat, external,
               updated, node_updated, bad)
    if iterations is None:
        return outputs
    uptake = cx.select(particle_fixed, heat, 0.)
    cx.issue('sub', external, external, _assemble(cx, step, [0] * pos.shape[0], uptake))
    return (*outputs, uptake)


def build(*, count, node_count, triangles, sample_face, barycentric, iterations=None, G=1):
    """Specialize only sizes and material-point topology, not the environment state."""
    if iterations is not None and (not isinstance(iterations, (int, np.integer))
                                   or isinstance(iterations, bool) or iterations < 0):
        raise ValueError('expected nonnegative integer iterations')
    triangles, faces = np.asarray(triangles), np.asarray(sample_face)
    bary = np.asarray(barycentric, np.float32)
    if type(count) is not int or type(node_count) is not int or count < 0 or node_count < 0:
        raise ValueError('expected nonnegative particle and node counts')
    if (triangles.ndim != 2 or triangles.shape[1] != 3 or triangles.dtype.kind not in 'iu'
            or any(not 0 <= index < node_count for index in triangles.flat)):
        raise ValueError('invalid triangles')
    if faces.ndim != 1 or faces.dtype.kind not in 'iu' or any(not 0 <= face < len(triangles) for face in faces):
        raise ValueError('invalid sample_face')
    if (bary.shape != (len(faces), 3) or not all(value >= 0 for value in bary.flat)
            or not all(abs(sum(row) - 1) <= 4 * np.finfo(np.float32).eps for row in bary)):
        raise ValueError('invalid barycentric coordinates')
    nodes = triangles[faces].astype(int)
    counts = Counter(faces)
    shares = [counts[face] for face in faces]
    if not len(faces):
        nodes, bary, shares = np.zeros((1, 3), int), np.zeros((1, 3)), [1]
    cx = Context(G)
    inputs = []
    for size in (max(count, 1), max(node_count, 1)):
        inputs.extend((cx.temp(size, 3), cx.temp(size, 1), cx.temp(size, 1), cx.temp(size, 1, nl.int32)))
    inputs.extend(cx.temp(1, 1) for _ in range(3))
    reads, writes = BINDING.reads, BINDING.writes
    if iterations is None:
        reads, writes = reads[:-1], writes[:-1]
    else:
        inputs.append(cx.temp(max(count, 1), 1, nl.int32))
    ports = len(inputs)
    indices = tuple(tile.slot for tile in emit(cx, nodes, bary, shares, *inputs, iterations=iterations))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(indices)
    if cx.slot_bytes > CAPACITY:
        raise CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {CAPACITY}')

    @nki.jit
    def kernel(pos, temperature, heat_capacity, valid, node_pos, node_temperature, node_heat_capacity, fixed,
               resistance, smoothing_length, dt, particle_fixed=None):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        fields = (pos, temperature, heat_capacity, valid, node_pos, node_temperature, node_heat_capacity, fixed,
                  resistance, smoothing_length, dt, particle_fixed)
        for idx in range(ports):
            nisa.dma_copy(dst=slots[idx], src=fields[idx])
        execute_ops(slots, ops)
        outputs = []
        for idx in indices:
            result = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[idx])
            outputs.append(result)
        return tuple(outputs)

    types = tuple(np.int32 if name in ('valid', 'fixed', 'particle_fixed') else np.float32 for name in reads)
    return Kernel(BINDING.segment, reads, writes, G, cx.instructions, cx.slot_bytes,
                  kernel, shapes[:len(inputs)], types)


def run(pos, temperature, heat_capacity, valid, node_pos, node_temperature, node_heat_capacity, fixed,
        triangles, sample_face, barycentric, resistance, smoothing_length, dt, *, iterations=None,
        particle_fixed=False, G=1):
    """Simulate single-step or fixed-sweep exchange with float32 fields."""
    pos, node_pos = np.asarray(pos), np.asarray(node_pos, np.float32)
    if pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype != np.float32:
        raise ValueError('expected float32 pos (E,N,3)')
    nenv, count = pos.shape[:2]
    if node_pos.ndim != 3 or node_pos.shape[::2] != (nenv, 3):
        raise ValueError('expected node_pos (E,V,3)')
    node_count = node_pos.shape[1]
    kernel = build(count=count, node_count=node_count, triangles=triangles, sample_face=sample_face,
                   barycentric=barycentric, iterations=iterations, G=G)
    data = SimpleNamespace(nenv=nenv)
    fields = (pos, temperature, heat_capacity, valid, node_pos, node_temperature, node_heat_capacity, fixed)
    for index, (name, value) in enumerate(zip(kernel.reads[:8], fields, strict=True)):
        size = count if index < 4 else node_count
        tail = (3,) if index % 4 == 0 else ()
        array = np.asarray(value, bool if index % 4 == 3 else np.float32)
        if array.shape != (nenv, size, *tail):
            raise ValueError(f'invalid {name} shape')
        if not size:
            array = np.full((nenv, 1, *tail), name == 'fixed', array.dtype)
        setattr(data, name, array)
    for name, value in zip(kernel.reads[8:11], (resistance, smoothing_length, dt), strict=True):
        setattr(data, name, np.broadcast_to(np.asarray(value, np.float32), (nenv,)))
    samples = len(sample_face)
    pair = (count, samples)
    shapes = ((samples, 3), (samples,), pair, pair, (*pair, 3), (count,), (node_count,), (node_count,), (),
              (count,), (node_count,), ())
    held = np.broadcast_to(particle_fixed, (nenv, count))
    if held.dtype != np.bool_ or (iterations is None and held.any()):
        raise ValueError('particle_fixed requires a boolean mask and explicit iterations')
    if iterations is not None:
        data.particle_fixed = held if count else np.zeros((nenv, 1), bool)
        shapes += ((count,),)
    result = {name: np.empty((nenv, *shape), bool if name == 'bad_env' else np.float32)
              for name, shape in zip(kernel.writes, shapes, strict=True)}
    width = 128 * G
    for batch, args in enumerate(kernel.batches(data)):
        for target, value in zip(result.values(), kernel.simulate_batch(*args), strict=True):
            if target.size:
                chunk = target[batch * width:(batch + 1) * width]
                chunk[:] = value.reshape(width, *target.shape[1:])[:len(chunk)]
    return result
