"""Simultaneous particle and deforming triangle heat exchange on resident tiles."""

from collections import namedtuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.mpm.thermal.mpm_heat_capacity_curve import kernel as curve
from neuron_sim.primitives.vector_math.kernel import emit_cross, emit_dot3
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.coupling.deformable.mpm_fem_surface_heat.static import BINDING
from neuron_sim.types import make_data_class

SurfaceHeat = namedtuple('SurfaceHeat', BINDING.writes)
_Data = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))
_MASKS = ('valid', 'env_active', 'sample_active', 'node_fixed', 'particle_fixed')
_INTEGER = (*_MASKS, 'material', 'faces', 'samples')


def _execute(slots, ops):
    for op, dest, left, right in ops:
        if op == 'sample_copy':
            dst = _conv._view(slots, dest)
            src = _conv._view(slots, left).broadcast(2, dst.shape[2])
            nisa.tensor_copy_predicated(dst=dst, src=src, predicate=_conv._view(slots, right).view(nl.uint32))
        else:
            curve._execute(slots, ((op, dest, left, right),))


def _matches(cx, ids, count):
    return [curve._op(cx, 'equal_scalar', ids, index) for index in range(count)]


def _gather(cx, masks, items, dtype=nl.float32):
    result = cx.temp(*masks[0].shape, dtype)
    cx.issue('fill', result, result, 0)
    for mask, item in zip(masks, items, strict=True):
        cx.ops.append(('sample_copy', result.ref(), item.ref(), mask.ref()))
        cx.instructions['Vector'] += 1
    return result


def _scatter(cx, dest, contributions):
    """Accumulate in sample-major, then corner-major order, including repeated owners."""
    scratch = cx.temp(1, 1)
    for sample in range(contributions[0][1].shape[0]):
        for masks, values in contributions:
            for index, mask in enumerate(masks):
                target = dest.cols(index)
                cx.issue('add', scratch, target, values.rows(sample, 1))
                cx.issue('copy_if', target, scratch, mask.rows(sample, 1))
    cx.release(scratch)


def _area(cx, triangle, fraction):
    first, second, third = triangle
    normal = emit_cross(cx, cx.binary('sub', second, first), cx.binary('sub', third, first))
    squared = emit_dot3(cx, normal, normal)
    positive = cx.binary('greater', squared, cx.binary('fill', squared, 0.))
    safe = cx.select(positive, squared, 1.)
    inverse = emit_rsqrt(cx, safe, seed=lambda ctx, value: ctx.binary('rsqrt_exact', value), steps=0)
    length = cx.binary('mul', squared, inverse)
    return cx.binary('mul', cx.binary('scale', length, .5), fraction)


def emit(cx):
    fields = cx.fields
    op = cx.binary
    samples, faces = fields['samples'], fields['faces']
    count = samples.shape[0]
    nodes = fields['position'].shape[0]
    particles = fields['mass'].shape[1]
    zero = op('fill', samples.cols(0), 0.)
    one = op('fill', zero, 1.)
    owners = _matches(cx, samples.cols(0), particles)
    face_masks = _matches(cx, samples.cols(1), faces.shape[0])
    source = _gather(cx, owners, map(fields['particle_temperature'].cols, range(particles)))
    mass = op('greater', fields['mass'], op('fill', fields['mass'], 0.))
    eligible = cx.select(fields['valid'], mass, 0.)
    active = _gather(cx, owners, map(eligible.cols, range(particles)))
    active = cx.select(fields['sample_active'], active, 0.)
    active = op('mul_rows', active, op('copy', fields['env_active']))
    rate = op('mul_rows', fields['conductance'], fields['dt'])
    active = op('mul', active, op('greater', rate, zero))
    usable = op('greater', fields['capacity'], op('fill', fields['capacity'], 0.))
    cx.issue('copy_if', usable, op('fill', usable, 1.), fields['node_fixed'])
    triangle, corners = [], []
    location = cx.temp(count, 3)
    cx.issue('fill', location, location, 0.)
    surface, gap = op('copy', zero), op('copy', zero)
    for corner in range(3):
        ids = _gather(cx, face_masks, (faces.rows(row, 1).cols(corner) for row in range(faces.shape[0])), nl.int32)
        masks = _matches(cx, ids, nodes)
        basis = fields['barycentric'].cols(corner)
        corners.append((masks, basis))
        allowed = _gather(cx, masks, map(usable.cols, range(nodes)))
        cx.issue('copy_if', allowed, one, curve._op(cx, 'equal_scalar', basis, 0.))
        cx.issue('mul', active, active, allowed)
        temperature = _gather(cx, masks, map(fields['node_temperature'].cols, range(nodes)))
        cx.issue('add', surface, surface, op('mul', basis, temperature))
        cx.issue('add', gap, gap, op('mul', basis, op('sub', temperature, source)))
        vertex = cx.temp(count, 3)
        for axis in range(3):
            coords = fields['position'].cols(axis)
            component = _gather(cx, masks, (coords.rows(row, 1) for row in range(nodes)))
            cx.issue('copy', vertex.cols(axis), component)
            target = location.cols(axis)
            cx.issue('add', target, target, op('mul', basis, component))
        triangle.append(vertex)
    area = _area(cx, triangle, fields['area_fraction'])
    cx.issue('mul', active, active, op('greater', area, zero))
    flags = cx.temp(count, 1, nl.int32)
    cx.issue('copy', flags, active)
    for axis in range(3):
        cx.issue('copy', location.cols(axis), cx.select(active, location.cols(axis), 0.))
    exchange = cx.select(active, op('mul', op('mul', rate, area), gap), 0.)
    particle = op('fill', fields['mass'], 0.)
    node = op('fill', fields['capacity'], 0.)
    _scatter(cx, particle, [(owners, exchange)])
    _scatter(cx, node, [(masks, op('mul', op('neg', basis), exchange)) for masks, basis in corners])
    external = cx.select(fields['particle_fixed'], op('neg', particle), 0.)
    support = cx.select(fields['node_fixed'], op('neg', node), 0.)
    load = op('add', node, support)
    idle = curve._op(cx, 'equal_scalar', load, 0.)
    capacity = cx.select(idle, op('fill', load, 1.), fields['capacity'])
    previous = fields['node_temperature']
    updated = cx.select(idle, previous, op('add', previous, curve._divide(cx, load, capacity)))
    fields.update(temperature=fields['particle_temperature'], heat=op('add', particle, external))
    curve.emit(cx)
    fields.update(active=flags, sample_area=cx.select(active, area, 0.), sample_position=location,
                  surface_temperature=cx.select(active, surface, 0.),
                  sample_particle_temperature=cx.select(active, source, 0.), sample_heat=exchange,
                  particle_heat=particle, node_heat=node, particle_external_heat=external,
                  node_external_heat=support, node_temperature=updated)


def build(m=None, G=1, *, nparticle, nnode, nface, nsample, nmaterial, nknot):
    sizes = dict(nparticle=nparticle, nnode=nnode, nface=nface, nsample=nsample, nmaterial=nmaterial, nknot=nknot)
    if any(type(size) is not int or size < 1 for size in sizes.values()) or nknot < 2:
        raise ValueError('expected positive physical dimensions and at least two knots')
    if m is not None:
        return m.cache((__name__, G, *sizes.values()), lambda: build(G=G, **sizes))
    cx = _conv.Context(G)
    particle, node, sample = (1, nparticle), (1, nnode), (nsample, 1)
    tails = (particle,) * 4 + ((nmaterial, nknot),) * 2 + ((nmaterial, 1),) * 2 + (
        (nnode, 3), node, node, (nface, 3), (nsample, 2), (nsample, 3), sample, sample,
        (1, 1), (1, 1), sample, node, particle)
    for name, tail in zip(BINDING.reads, tails, strict=True):
        cx.fields[name] = cx.temp(*tail, nl.int32 if name in _INTEGER else nl.float32)
    emit(cx)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(tails) + len(outputs)

    @nki.jit
    def kernel(mass, particle_temp, material, valid, knots, specific, ref_temp, ref_h, position, node_temp,
               capacity, faces, samples, basis, fraction, conductance, dt, enabled, contacts, fixed, held):
        inputs = (mass, particle_temp, material, valid, knots, specific, ref_temp, ref_h, position, node_temp,
                  capacity, faces, samples, basis, fraction, conductance, dt, enabled, contacts, fixed, held)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _execute(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    dtypes = tuple(np.int32 if name in _INTEGER else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(tails)], dtypes)


def run(mass, particle_temperature, material, valid, knot_temperature, specific_heat,
        reference_temperature, reference_enthalpy, position, node_temperature, capacity,
        faces, samples, barycentric, area_fraction, conductance, dt, env_active=True,
        sample_active=True, node_fixed=False, particle_fixed=False):
    """Validate and pack shared tables, padding an empty mapping with one disabled slot."""
    tables = knot_temperature, specific_heat, reference_temperature, reference_enthalpy
    if any(value.dtype != np.float32 for value in (mass, particle_temperature, position, node_temperature,
                                                    barycentric, *tables)):
        raise TypeError('expected float32 fields')
    if material.dtype.kind not in 'iu' or any(np.asarray(mask).dtype != np.bool_ for mask in (
            valid, env_active, sample_active, node_fixed, particle_fixed)):
        raise TypeError('expected integer material and boolean masks')
    if (mass.ndim != 2 or any(value.shape != mass.shape for value in (particle_temperature, material, valid))
            or node_temperature.ndim != 2 or len(node_temperature) != len(mass)
            or position.shape != (*node_temperature.shape, 3) or not len(mass)):
        raise ValueError('inconsistent environment, particle or node state')
    envs, particles = mass.shape
    nodes = node_temperature.shape[1]
    materials, knots = knot_temperature.shape
    if (specific_heat.shape != knot_temperature.shape or any(value.shape != (materials,) for value in tables[2:])
            or not all(np.isfinite(value).all() for value in tables) or (specific_heat <= 0).any()
            or (knot_temperature[:, 1:] <= knot_temperature[:, :-1]).any()):
        raise ValueError('invalid heat capacity curves')
    live = valid & (mass > 0)
    if (not np.isfinite(mass[valid]).all() or not np.isfinite(particle_temperature[live]).all()
            or (material[live] < 0).any() or (material[live] >= materials).any()):
        raise ValueError('invalid particle state or material')
    faces, samples = np.asarray(faces), np.asarray(samples)
    if (faces.ndim != 2 or faces.shape[1] != 3 or samples.ndim != 2 or samples.shape[1] != 2
            or faces.dtype.kind not in 'iu' or samples.dtype.kind not in 'iu' or (faces < 0).any()
            or (faces >= nodes).any() or (samples < 0).any() or (samples[:, 0] >= particles).any()
            or (samples[:, 1] >= len(faces)).any()):
        raise ValueError('invalid triangle or particle-face indices')
    count = len(samples)
    if (barycentric.shape != (count, 3) or not np.isfinite(barycentric).all() or (barycentric < 0).any()
            or (abs(barycentric.sum(axis=1) - 1) > 16 * np.finfo(np.float32).eps).any()):
        raise ValueError('invalid material coordinates')

    def shared(value):
        return np.broadcast_to(value, (envs, *value.shape))

    def parameter(value, shape):
        array = np.broadcast_to(np.asarray(value, np.float32), shape)
        if not np.isfinite(array).all() or (array < 0).any():
            raise ValueError('expected finite nonnegative thermal parameters')
        return array

    fraction = parameter(area_fraction, (envs, count))
    rate = parameter(conductance, (envs, count))
    if (fraction > 1).any():
        raise ValueError('area fraction exceeds one')
    enabled = np.broadcast_to(sample_active, (envs, count))
    if not count:
        samples = np.zeros((1, 2), np.int32)
        barycentric = np.array([[1, 0, 0]], np.float32)
        if not len(faces):
            faces = np.zeros((1, 3), np.int32)
        enabled = np.zeros((envs, 1), bool)
        fraction = rate = np.zeros((envs, 1), np.float32)
    kernel = build(nparticle=particles, nnode=nodes, nface=len(faces), nsample=len(samples),
                   nmaterial=materials, nknot=knots)
    inputs = (mass, particle_temperature, material, valid, *map(shared, tables), position, node_temperature,
              parameter(capacity, node_temperature.shape), shared(faces), shared(samples), shared(barycentric),
              fraction, rate, parameter(dt, (envs,)), np.broadcast_to(env_active, (envs,)), enabled,
              np.broadcast_to(node_fixed, node_temperature.shape), np.broadcast_to(particle_fixed, mass.shape))
    outputs = (np.empty_like(enabled), np.empty_like(fraction), np.empty((envs, len(samples), 3), np.float32),
               *(np.empty_like(fraction) for _ in range(3)), np.empty_like(mass), np.empty_like(node_temperature),
               np.empty_like(mass), np.empty_like(node_temperature), np.empty_like(mass), np.empty_like(mass))
    result = kernel.simulate(_Data(envs, np.float32, *inputs, *outputs))
    return SurfaceHeat(*(getattr(result, name)[:, :count] for name in BINDING.writes[:6]),
                       *(getattr(result, name) for name in BINDING.writes[6:]))
