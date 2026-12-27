"""Resident SPH/cable exchange with static connectivity and dynamic samples."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import _release, _scale, emit_dot3
from neuron_sim.cable.core.cable_axial_force.kernel import _unit_and_length
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.sph.core.sph_density.kernel import _exact
from neuron_sim.types import Binding, make_data_class


class CableExchange(NamedTuple):
    sample_pos: np.ndarray
    tangent: np.ndarray
    sample_vel: np.ndarray
    fluid_vel: np.ndarray
    axial_force: np.ndarray
    transverse_force: np.ndarray
    particle_force: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray
    vel: np.ndarray
    velocity: np.ndarray


_MASKS = ('valid', 'edge_valid', 'node_valid', 'fixed')
_FLAGS = ('particle_active', 'node_active', 'edge_active', 'supported')
BINDING = Binding('sph_cable_exchange', (
    'pos', 'vel', 'mass', 'density', 'valid', 'position', 'velocity', 'inv_mass', 'smoothing_length',
    'axial_drag', 'transverse_drag', 'dt', 'fraction', 'edge_valid', 'node_valid', 'fixed',
), CableExchange._fields + _FLAGS)
_Data = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))


def _masked(cx, mask, vector):
    result = cx.binary('fill', vector, 0.)
    for axis in range(3):
        cx.issue('copy_if', result.cols(axis), vector.cols(axis), mask)
    return result


def _valid(cx, supplied, *values):
    result = cx.binary('copy', supplied)
    for value in values:
        exponent = cx.binary('mask_bits', value, 0x7f800000)
        cx.issue('le', exponent, exponent, 2.**127)
        for axis in range(value.shape[1]):
            cx.issue('mul', result, result, exponent.cols(axis))
        cx.release(exponent)
    return result


def _sample(cx, values, starts, ends, enabled, fraction):
    left = _conv.gather_static(cx, values, starts)
    right = _conv.gather_static(cx, values, ends)
    origin = _masked(cx, enabled, left)
    delta = _masked(cx, enabled, right)
    _release(cx, left, right)
    cx.issue('sub', delta, delta, origin)
    sample = _scale(cx, fraction, delta)
    cx.issue('add', sample, origin, sample)
    cx.release(origin)
    return sample, delta


def _sum_rows(cx, values):
    total = cx.binary('copy', values.rows(0, 1))
    for row in range(1, values.shape[0]):
        cx.issue('add', total, total, values.rows(row, 1))
    return total


def _neighbor(cx, pos, vel, volume, inverse_h, ones, sample, speed, active):
    offset = cx.binary('mul_rows', ones, sample)
    cx.issue('sub', offset, pos, offset)
    for axis in range(3):
        cx.issue('mul_rows', offset.cols(axis), offset.cols(axis), inverse_h)
    squared = emit_dot3(cx, offset, offset)
    cx.release(offset)
    inside = cx.binary('lt', squared, 1.)
    cx.issue('mul_rows', inside, inside, active)
    cx.issue('sub', squared, ones.cols(0), squared)
    factor = cx.select(inside, squared, 0.)
    _release(cx, squared, inside)
    weights = cx.binary('mul', factor)
    cx.issue('mul', weights, weights, factor)
    cx.issue('mul', weights, weights, volume)
    cx.release(factor)
    total = _sum_rows(cx, weights)
    zero = cx.binary('fill', total, 0.)
    supported = cx.binary('greater', total, zero)
    safe = cx.select(supported, total, 1.)
    inverse = emit_recip(cx, safe, seed=_exact, steps=0)
    cx.issue('mul_rows', weights, weights, inverse)
    _release(cx, total, zero, safe, inverse)
    slip = cx.binary('mul_rows', ones, speed)
    cx.issue('sub', slip, vel, slip)
    terms = _scale(cx, weights, slip)
    relative = _sum_rows(cx, terms)
    _release(cx, terms, slip)
    return weights, relative, supported


def _commit(cx, velocity, force, scale):
    result = cx.binary('copy', velocity)
    absolute = cx.binary('abs', force)
    magnitude = cx.temp(force.shape[0], 1)
    cx.issue('sum_cols', magnitude, absolute)
    moving = cx.select(magnitude, scale, 0.)
    cx.issue('mask_bits', moving, moving, 0x7fffffff)
    change = _scale(cx, scale, force)
    cx.issue('add', change, change, velocity)
    for axis in range(3):
        cx.issue('copy_if', result.cols(axis), change.cols(axis), moving)
    _release(cx, absolute, magnitude, moving, change)
    return result


def emit(cx, starts, ends):
    fields = cx.fields
    (pos, vel, mass, density, valid, position, velocity, inv_mass, radius, axial, transverse, step,
     fraction, edge_valid, node_valid, fixed) = (fields[name] for name in BINDING.reads)
    particles = _valid(cx, valid, pos, vel, mass, density)
    zero = cx.binary('fill', mass, 0.)
    for value in (mass, density):
        positive = cx.binary('greater', value, zero)
        cx.issue('mul', particles, particles, positive)
        cx.release(positive)
    cx.release(zero)
    nodes = _valid(cx, node_valid, position, velocity, inv_mass)
    nonnegative = cx.binary('ge', inv_mass, 0.)
    cx.issue('mul', nodes, nodes, nonnegative)
    cx.release(nonnegative)
    enabled = cx.binary('copy', edge_valid)
    for indices in (starts, ends):
        endpoint = _conv.gather_static(cx, nodes, indices)
        cx.issue('mul', enabled, enabled, endpoint)
        cx.release(endpoint)
    sample, tangent = _sample(cx, position, starts, ends, enabled, fraction)
    speed, change = _sample(cx, velocity, starts, ends, enabled, fraction)
    _release(cx, enabled, change)
    length, active = _unit_and_length(cx, tangent)
    clean_pos = _masked(cx, particles, pos)
    clean_vel = _masked(cx, particles, vel)
    clean_mass = cx.select(particles, mass, 1.)
    clean_density = cx.select(particles, density, 1.)
    inverse_h = emit_recip(cx, radius, seed=_exact, steps=0)
    volume = emit_recip(cx, clean_density, seed=_exact, steps=0)
    cx.issue('mul', volume, volume, clean_mass)
    cx.issue('mul', volume, volume, particles)
    cx.release(clean_density)
    ones = cx.binary('fill', pos, 1.)
    particle_force = cx.binary('fill', pos, 0.)
    node_force = cx.binary('fill', position, 0.)
    fluid, along, across = (cx.temp(*sample.shape) for _ in range(3))
    support = cx.temp(*active.shape)
    left_fraction = cx.binary('fill', fraction, 1.)
    cx.issue('sub', left_fraction, left_fraction, fraction)
    for edge, (start, end) in enumerate(zip(starts, ends, strict=True)):
        direction = tangent.rows(edge, 1)
        local_speed = speed.rows(edge, 1)
        weights, relative, supported = _neighbor(cx, clean_pos, clean_vel, volume, inverse_h, ones,
                                                 sample.rows(edge, 1), local_speed, active.rows(edge, 1))
        cx.issue('copy', support.rows(edge, 1), supported)
        average = cx.binary('add', local_speed, relative)
        masked = _masked(cx, supported, average)
        cx.issue('copy', fluid.rows(edge, 1), masked)
        _release(cx, average, masked, supported)
        projection = emit_dot3(cx, relative, direction)
        parallel = _scale(cx, projection, direction)
        cx.issue('sub', relative, relative, parallel)
        cx.release(projection)
        for drag, component, output in ((axial, parallel, along), (transverse, relative, across)):
            coefficient = cx.binary('mul', length.rows(edge, 1), drag.rows(edge, 1))
            force = _scale(cx, coefficient, component)
            cx.issue('copy', output.rows(edge, 1), force)
            _release(cx, coefficient, component, force)
        load = cx.binary('add', along.rows(edge, 1), across.rows(edge, 1))
        for node, share in ((start, left_fraction), (end, fraction)):
            contribution = _scale(cx, share.rows(edge, 1), load)
            target = node_force.rows(node, 1)
            cx.issue('add', target, target, contribution)
            cx.release(contribution)
        distributed = cx.binary('mul_rows', ones, load)
        returned = _scale(cx, weights, distributed)
        cx.issue('sub', particle_force, particle_force, returned)
        _release(cx, weights, distributed, returned, load)
    _release(cx, clean_pos, clean_vel, volume, inverse_h, length, left_fraction, ones)
    unfixed = cx.binary('lt', fixed, 1.)
    zero = cx.binary('fill', inv_mass, 0.)
    free = cx.binary('greater', inv_mass, zero)
    cx.issue('mul', free, free, unfixed)
    cx.issue('mul', free, free, nodes)
    constrained = cx.binary('sub', nodes, free)
    opposite = cx.binary('neg', node_force)
    reaction = _masked(cx, constrained, opposite)
    node_scale = cx.select(free, inv_mass, 0.)
    cx.issue('mul_rows', node_scale, node_scale, step)
    particle_scale = emit_recip(cx, clean_mass, seed=_exact, steps=0)
    cx.issue('mul_rows', particle_scale, particle_scale, step)
    _release(cx, free, unfixed, zero, constrained, opposite, clean_mass)
    fields.update(sample_pos=sample, tangent=tangent, sample_vel=speed, fluid_vel=fluid, axial_force=along,
                  transverse_force=across, particle_force=particle_force, node_force=node_force, reaction=reaction,
                  vel=_commit(cx, vel, particle_force, particle_scale),
                  velocity=_commit(cx, velocity, node_force, node_scale))
    _release(cx, particle_scale, node_scale)
    for name, mask in zip(_FLAGS, (particles, nodes, active, support), strict=True):
        fields[name] = cx.temp(*mask.shape, nl.int32)
        cx.issue('copy', fields[name], mask)
        cx.release(mask)


def _topology(edges, nnode):
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer edges (S,2)')
    if any(not 0 <= index < nnode for index in edges.flat):
        raise ValueError('node index out of range')
    return edges


def build(nparticle, nnode, edges, G=1):
    edges = _topology(edges, nnode)
    if min(nparticle, nnode, len(edges)) < 1:
        raise ValueError('expected positive physical dimensions')
    starts, ends = edges.T.tolist()
    cx = _conv.Context(G)
    counts = (nparticle,) * 5 + (nnode,) * 3 + (1, len(edges), len(edges), 1, len(edges), len(edges), nnode, nnode)
    for name, count in zip(BINDING.reads, counts, strict=True):
        width = 3 if name in ('pos', 'vel', 'position', 'velocity') else 1
        cx.fields[name] = cx.temp(count, width, nl.int32 if name in _MASKS else nl.float32)
    emit(cx, starts, ends)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(pos, vel, mass, density, valid, position, velocity, inv_mass, smoothing_length,
               axial_drag, transverse_drag, dt, fraction, edge_valid, node_valid, fixed):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (pos, vel, mass, density, valid, position, velocity, inv_mass, smoothing_length,
                  axial_drag, transverse_drag, dt, fraction, edge_valid, node_valid, fixed)
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    types = tuple(np.int32 if name in _MASKS else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.slot_bytes, kernel, shapes[:len(types)], types)


def prepare(pos, vel, mass, density, valid, position, velocity, inv_mass, edges,
            smoothing_length, axial_drag, transverse_drag, dt, *, fraction=0.5,
            edge_valid=True, node_valid=True, fixed=False):
    """Validate and broadcast raw inputs; no frame-dependent physics on the host."""
    pos = np.asarray(pos)
    if pos.dtype != np.float32 or pos.ndim != 3 or pos.shape[-1] != 3:
        raise ValueError('expected float32 pos (E,N,3)')
    vel, position, velocity = (np.asarray(value, np.float32) for value in (vel, position, velocity))
    if position.ndim != 3 or position.shape[::2] != (len(pos), 3):
        raise ValueError('expected position (E,M,3)')
    if vel.shape != pos.shape or velocity.shape != position.shape:
        raise ValueError('velocity must match position on each side')
    particles, nodes, segments = pos.shape[:2], position.shape[:2], (len(pos), len(edges))

    def field(value, shape):
        return np.broadcast_to(np.asarray(value, np.float32), shape)

    def mask(value, shape):
        result = np.broadcast_to(value, shape)
        if result.dtype != np.bool_:
            raise ValueError('expected boolean mask')
        return result

    radius = np.asarray(smoothing_length, np.float32)
    if radius.ndim or not 0 < radius < np.inf:
        raise ValueError('expected positive finite scalar smoothing_length')
    axial, transverse, fraction = (field(value, segments) for value in (axial_drag, transverse_drag, fraction))
    step = field(dt, (len(pos),))
    if any(not 0 <= item < np.inf for value in (axial, transverse, step, fraction) for item in value.flat):
        raise ValueError('expected nonnegative finite drag, step and fraction')
    if any(item > 1 for item in fraction.flat):
        raise ValueError('fraction must not exceed one')
    return _Data(len(pos), pos.dtype, pos, vel, field(mass, particles), field(density, particles),
                 mask(valid, particles), position, velocity, field(inv_mass, nodes), field(radius, (len(pos),)),
                 axial, transverse, step, fraction, mask(edge_valid, segments), mask(node_valid, nodes),
                 mask(fixed, nodes), *(np.empty((*segments, 3), np.float32) for _ in range(6)),
                 np.empty_like(pos), np.empty_like(position), np.empty_like(position),
                 *(np.empty(shape, bool) for shape in (particles, nodes, segments, segments)))


def sph_cable_exchange(pos, vel, mass, density, valid, position, velocity, inv_mass, edges,
                       smoothing_length, axial_drag, transverse_drag, dt, **options):
    """Run the SPH/cable exchange in float32, using one disabled physical row for any empty logical axis."""
    data = prepare(pos, vel, mass, density, valid, position, velocity, inv_mass, edges,
                   smoothing_length, axial_drag, transverse_drag, dt, **options)
    edges = _topology(edges, data.position.shape[1])
    physical = data
    if not len(edges) or not data.pos.shape[1]:
        padding = {}
        for name in dict.fromkeys(BINDING.reads + BINDING.writes):
            value = getattr(data, name)
            if value.ndim > 1 and not value.shape[1]:
                padding[name] = np.zeros((data.nenv, 1, *value.shape[2:]), value.dtype)
        physical = data.replace(**padding)
        if not len(edges):
            edges = np.zeros((1, 2), np.int32)
    result = build(physical.pos.shape[1], physical.position.shape[1], edges).simulate(physical)
    return CableExchange(*(getattr(result, name)[:, :getattr(data, name).shape[1]] for name in CableExchange._fields))


run = sph_cable_exchange
