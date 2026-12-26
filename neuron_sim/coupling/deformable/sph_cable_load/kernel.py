"""Distributed cable quadrature and two-way SPH loads on resident tiles."""

from collections import namedtuple
from math import isfinite, pi

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import _release, _scale, emit_dot3
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.coupling.deformable.sph_cable_exchange.kernel import _masked, _sample, _sum_rows
from neuron_sim.sph.core.sph_density.kernel import _exact
from neuron_sim.coupling.deformable.sph_cable_load.static import BINDING, Samples
from neuron_sim.types import make_data_class

CableLoad = namedtuple('CableLoad', BINDING.writes)
_Data = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))
_MASKS = {'valid', 'node_valid', 'edge_valid', 'sample_valid', 'fixed', 'active'}
_VECTORS = {'pos', 'vel', 'position', 'velocity', 'sample_pos', 'sample_vel', 'tangent', 'pressure_force',
            'viscosity_force', 'particle_force', 'sample_force', 'node_force', 'reaction'}


def _column(cx, values):
    tile = cx.temp(len(values), 1)
    for index, value in enumerate(values):
        row = tile.rows(index, 1)
        cx.issue('fill', row, row, float(value))
    return tile


def _root(cx, squared):
    zero = cx.binary('le', squared, 0.)
    one = cx.binary('fill', squared, 1.)
    safe = cx.select(zero, one, squared)
    inverse = emit_rsqrt(cx, safe, seed=lambda ctx, value: ctx.binary('rsqrt_exact', value), steps=0)
    length = cx.binary('mul', squared, inverse)
    _release(cx, zero, one, safe)
    return length, inverse


def _geometry(cx, samples, rho0, fraction):
    fields = cx.fields
    segments, cuts = samples.weight.shape
    edges = [index for index in range(segments) for _ in range(cuts)]
    starts, ends = ([int(column[index]) for index in edges] for column in samples.edges.T)
    enabled = _conv.gather_static(cx, fields['edge_valid'], edges)
    cx.issue('mul', enabled, enabled, fields['sample_valid'])
    for indices in (starts, ends):
        nodes = _conv.gather_static(cx, fields['node_valid'], indices)
        cx.issue('mul', enabled, enabled, nodes)
        cx.release(nodes)
    center, delta = _sample(cx, fields['position'], starts, ends, enabled, fraction)
    squared = emit_dot3(cx, delta, delta)
    length, inverse = _root(cx, squared)
    zero = cx.binary('fill', length, 0.)
    active = cx.binary('greater', length, zero)
    cx.release(zero)
    fields['active'] = cx.temp(len(edges), 1, nl.int32)
    cx.issue('copy', fields['active'], active)
    fields['sample_pos'] = _masked(cx, active, center)
    unit = _scale(cx, inverse, delta)
    fields['tangent'] = _masked(cx, active, unit)
    cx.release(unit)
    speed, difference = _sample(cx, fields['velocity'], starts, ends, active, fraction)
    fields['sample_vel'] = speed
    _release(cx, enabled, center, delta, squared, inverse, difference)
    weight = _column(cx, samples.weight.flat)
    cx.issue('mul', length, length, weight)
    fields['length_weight'] = length
    radius = _column(cx, samples.radius.flat)
    cx.issue('mul', radius, radius, radius)
    cx.issue('scale', radius, radius, float(rho0 * np.float32(pi)))
    fields['boundary_mass'] = cx.binary('mul', radius, length)
    _release(cx, radius, weight)
    return active


def _sum_samples(cx, values, count):
    result = cx.binary('copy', values.rows(0, count))
    for start in range(count, values.shape[0], count):
        cx.issue('add', result, result, values.rows(start, count))
    return result


def _exchange(cx, active, radius, rho0, coefficient, viscosity):
    fields = cx.fields
    count = fields['pos'].shape[0]
    slots = active.shape[0]
    particles = list(range(count)) * slots
    samples = [slot for slot in range(slots) for _ in range(count)]
    valid = _conv.gather_static(cx, fields['valid'], particles)
    enabled = _conv.gather_static(cx, active, samples)
    cx.issue('mul', enabled, enabled, valid)
    _release(cx, active, valid)

    def difference(particle, sample):
        left = _conv.gather_static(cx, fields[particle], particles)
        right = _conv.gather_static(cx, fields[sample], samples)
        cx.issue('sub', left, left, right)
        result = _masked(cx, enabled, left)
        _release(cx, left, right)
        return result

    delta = difference('pos', 'sample_pos')
    squared = emit_dot3(cx, delta, delta)
    radius2 = radius * radius
    scale = np.float32(315 / (64 * pi)) / (radius2 * radius)
    inside = cx.binary('lt', squared, float(radius2))
    cx.issue('mul', enabled, enabled, inside)
    factor = cx.binary('scale', squared, float(-1 / radius2))
    cx.issue('offset', factor, factor, 1.)
    ratio = cx.select(enabled, factor, 0.)
    boundary = _conv.gather_static(cx, fields['boundary_mass'], samples)
    square = cx.binary('mul', ratio)
    weight = cx.binary('mul', square, ratio)
    cx.issue('scale', weight, weight, float(scale))
    cx.issue('mul', weight, weight, boundary)
    increment = _sum_samples(cx, weight, count)
    fields['density_increment'] = increment
    density = cx.select(fields['valid'], fields['fluid_density'], 0.)
    cx.issue('add', density, density, increment)
    fields['density'] = density
    pressure = cx.binary('offset', density, -float(rho0))
    stiffness = _column(cx, coefficient)
    cx.issue('mul', pressure, pressure, stiffness)
    fields['pressure'] = cx.select(fields['valid'], pressure, 0.)
    _release(cx, inside, factor, weight, pressure, stiffness, square)

    rho = _conv.gather_static(cx, density, particles)
    safe = cx.select(enabled, rho, 1.)
    inverse = emit_recip(cx, safe, seed=_exact, steps=0)
    cx.issue('mul', safe, safe, safe)
    inverse2 = emit_recip(cx, safe, seed=_exact, steps=0)
    mass = _conv.gather_static(cx, fields['mass'], particles)
    strength = _conv.gather_static(cx, fields['pressure'], particles)
    cx.issue('scale', strength, strength, 2.)
    cx.issue('mul', strength, strength, inverse2)
    product = cx.binary('mul', mass, boundary)
    cx.issue('mul', strength, strength, product)
    gradient = cx.binary('scale', ratio, float(6 * scale / radius2))
    cx.issue('mul', gradient, gradient, ratio)
    cx.issue('mul', strength, strength, gradient)
    normal_raw = _scale(cx, strength, delta)
    normal = _masked(cx, enabled, normal_raw)
    fields['pressure_force'] = _sum_samples(cx, normal, count)
    _release(cx, product, strength, ratio, gradient, normal_raw, delta, inverse2, safe, rho)

    distance, inv_distance = _root(cx, squared)
    cx.issue('offset', distance, distance, -float(radius))
    cx.issue('scale', distance, distance, float(np.float32(45 / pi) / radius**6))
    cx.issue('mul', mass, mass, inverse)
    cx.issue('mul', boundary, boundary, inverse)
    cx.issue('mul', mass, mass, boundary)
    cx.issue('scale', mass, mass, float(viscosity))
    cx.issue('mul', mass, mass, distance)
    slip = difference('vel', 'sample_vel')
    raw = _scale(cx, mass, slip)
    drag = _masked(cx, enabled, raw)
    _release(cx, distance, inv_distance, squared, mass, boundary, inverse, slip, raw, enabled)
    fields['viscosity_force'] = _sum_samples(cx, drag, count)
    fields['particle_force'] = cx.binary('add', fields['pressure_force'], fields['viscosity_force'])
    cx.issue('add', normal, normal, drag)
    load = cx.temp(slots, 3)
    cx.issue('fill', load, load, 0.)
    for slot in range(slots):
        total = _sum_rows(cx, normal.rows(slot * count, count))
        target = load.rows(slot, 1)
        cx.issue('sub', target, target, total)
        cx.release(total)
    fields['sample_force'] = load
    _release(cx, normal, drag)


def emit(cx, samples, constants):
    radius, rho0, coefficient, viscosity = constants
    fraction = _column(cx, samples.fraction.flat)
    active = _geometry(cx, samples, rho0, fraction)
    _exchange(cx, active, radius, rho0, coefficient, viscosity)
    fields = cx.fields
    force = cx.binary('fill', fields['position'], 0.)
    complement = cx.binary('fill', fraction, 1.)
    cx.issue('sub', complement, complement, fraction)
    loads = [_scale(cx, share, fields['sample_force']) for share in (complement, fraction)]
    cuts = samples.weight.shape[1]
    for edge, endpoints in enumerate(samples.edges):
        for node, load in zip(endpoints, loads, strict=True):
            total = _sum_rows(cx, load.rows(edge * cuts, cuts))
            target = force.rows(int(node), 1)
            cx.issue('add', target, target, total)
            cx.release(total)
    _release(cx, fraction, complement, *loads)
    absolute = cx.binary('abs', fields['inv_mass'])
    constrained = cx.binary('le', absolute, 0.)
    cx.issue('add', constrained, constrained, fields['fixed'])
    cx.issue('mul', constrained, constrained, fields['node_valid'])
    opposite = cx.binary('neg', force)
    fields['node_force'] = force
    fields['reaction'] = _masked(cx, constrained, opposite)
    _release(cx, absolute, constrained, opposite)


def build(samples: Samples, nparticle, nnode, G=1, *, smoothing_length, reference_density,
          pressure_coefficient, viscosity):
    segments, cuts = samples.weight.shape
    if min(nparticle, nnode, segments) < 1 or any(index >= nnode for index in samples.edges.flat):
        raise ValueError('expected positive physical dimensions and in-range endpoints')
    scalars = (smoothing_length, reference_density, viscosity)
    if any(np.asarray(value).ndim for value in scalars):
        raise ValueError('expected scalar smoothing length, reference density and viscosity')
    radius, rho0, mu = (np.float32(value) for value in scalars)
    if not all(isfinite(value) for value in (radius, rho0, mu)) or min(radius, rho0) <= 0 or mu < 0:
        raise ValueError('invalid smoothing length, reference density or viscosity')
    coefficient = np.broadcast_to(np.asarray(pressure_coefficient, np.float32), (nparticle,))
    cx = _conv.Context(G)
    rows = (nparticle,) * 5 + (nnode,) * 4 + (segments, segments * cuts, nnode)
    for name, count in zip(BINDING.reads, rows, strict=True):
        cx.fields[name] = cx.temp(count, 3 if name in _VECTORS else 1, nl.int32 if name in _MASKS else nl.float32)
    emit(cx, samples, (radius, rho0, coefficient, mu))
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(rows) + len(outputs)

    @nki.jit
    def kernel(pos, vel, mass, fluid_density, valid, position, velocity, inv_mass,
               node_valid, edge_valid, sample_valid, fixed):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (pos, vel, mass, fluid_density, valid, position, velocity, inv_mass,
                  node_valid, edge_valid, sample_valid, fixed)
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
                        cx.slot_bytes, kernel, shapes[:len(rows)], types)


def prepare(samples, pos, vel, mass, fluid_density, valid, position, velocity, inv_mass,
            node_valid=True, edge_valid=True, sample_valid=True, fixed=False):
    pos = np.asarray(pos)
    position = np.asarray(position, np.float32)
    if pos.dtype != np.float32 or pos.ndim != 3 or pos.shape[-1] != 3:
        raise ValueError('expected float32 pos (E,N,3)')
    if position.ndim != 3 or position.shape[::2] != (len(pos), 3):
        raise ValueError('expected position (E,M,3)')
    particles, nodes = pos.shape[:2], position.shape[:2]
    shape = (len(pos), *samples.weight.shape)
    axes = [particles] * 5 + [nodes] * 4 + [shape[:2], shape, nodes] + [shape] * 6 + [particles] * 6
    axes += [shape, nodes, nodes]
    inputs = (pos, vel, mass, fluid_density, valid, position, velocity, inv_mass,
              node_valid, edge_valid, sample_valid, fixed)
    arrays = []
    for index, name in enumerate(BINDING.reads + BINDING.writes):
        dims = axes[index] + ((3,) if name in _VECTORS else ())
        dtype = np.bool_ if name in _MASKS else np.float32
        if index >= len(inputs):
            arrays.append(np.empty(dims, dtype))
        else:
            value = np.asarray(inputs[index], None if name in _MASKS else dtype)
            if value.dtype != dtype:
                raise ValueError('expected boolean mask')
            arrays.append(np.broadcast_to(value, dims))
    return _Data(len(pos), pos.dtype, *arrays)


def run(samples, *args, smoothing_length, reference_density, pressure_coefficient, viscosity, **kwargs):
    data = prepare(samples, *args, **kwargs)
    if any(index >= data.position.shape[1] for index in samples.edges.flat):
        raise ValueError('node index out of range')
    padding = {}
    for name in BINDING.reads + BINDING.writes:
        value = getattr(data, name)
        if not value.shape[1]:
            padding[name] = np.zeros((data.nenv, 1, *value.shape[2:]), value.dtype)
    physical = data.replace(**padding)
    if not len(samples.edges):
        cuts = samples.weight.shape[1]
        samples = Samples([[0, 0]], [index / cuts for index in range(cuts + 1)], 1.)
    kernel = build(samples, physical.pos.shape[1], physical.position.shape[1], smoothing_length=smoothing_length,
                   reference_density=reference_density, pressure_coefficient=pressure_coefficient, viscosity=viscosity)
    result = kernel.simulate(physical)
    return CableLoad(*(getattr(result, name)[:, :getattr(data, name).shape[1]] for name in BINDING.writes))
