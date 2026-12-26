"""Moving SPH samples: complete density before resolving fluid and wall loads."""

from math import isfinite, pi
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import _release, _scale, emit_cross, emit_dot3
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.sph.boundary.sph_wall_heat.kernel import _gather, _reduce, _vector, execute_ops
from neuron_sim.types import Binding

BINDING = Binding('sph_boundary', (
    'pos', 'vel', 'mass', 'fluid_density', 'valid', 'boundary_pos', 'boundary_mass', 'boundary_valid',
    'wall_id', 'wall_center', 'wall_vel', 'wall_omega', 'pair', 'pair_valid', 'smoothing_length',
    'reference_density', 'pressure_coefficient', 'viscosity'), (
    'increment', 'density', 'pressure', 'pressure_force', 'viscosity_force', 'reaction', 'torque', 'active'))
_INT = {'valid', 'boundary_valid', 'wall_id', 'pair', 'pair_valid', 'active'}
_VECTORS = {'pos', 'vel', 'boundary_pos', 'wall_center', 'wall_vel', 'wall_omega',
            'pressure_force', 'viscosity_force', 'reaction', 'torque'}


def _rows(particles, samples, walls, slots):
    return ([particles] * 5 + [samples] * 4 + [walls] * 3 + [slots] * 2 + [1, particles, particles, 1]
            + [particles] * 5 + [walls, walls, slots])


def _exact(cx, value):
    return cx.binary('recip_exact', value)


def _divide(cx, numerator, denominator):
    return emit_div(cx, numerator, denominator, seed=_exact, steps=0)


def _accumulate(cx, ids, active, destinations, vectors):
    """Share one destination predicate across both three-component sums."""
    rows = destinations[0].shape[0]
    ordinal = cx.temp(rows, 1, nl.int32)
    for index in range(rows):
        row = ordinal.rows(index, 1)
        cx.issue('fill', row, row, index)
    match = cx.temp(rows, 1)
    term = cx.temp(rows, 3)
    for dst in destinations:
        cx.issue('fill', dst, dst, 0.)
    for slot in range(ids.shape[0]):
        _vector(cx, 'match_rows', match, ordinal, ids.rows(slot, 1))
        cx.issue('mul_rows', match, match, active.rows(slot, 1))
        for dst, vector in zip(destinations, vectors, strict=True):
            cx.issue('fill', term, term, 0.)
            _vector(cx, 'route', term, vector.rows(slot, 1), match)
            cx.issue('add', dst, dst, term)
    _release(cx, ordinal, match, term)


def _density(cx, particle, active, squared, radius2, boundary_mass):
    """With t=(1-r²/h²)/h, Poly6 is C*t³ and its gradient is -6*C*t²*delta/h³."""
    fields = cx.fields
    radius = fields['smoothing_length']
    cube = cx.binary('mul', radius2, radius)
    constant = cx.binary('fill', cube, 315 / (64 * pi))
    scale = _divide(cx, constant, cube)
    cx.issue('mul', cube, cube, cube)
    cx.issue('fill', constant, constant, 45 / pi)
    laplace = _divide(cx, constant, cube)
    _release(cx, cube, constant)
    one = cx.binary('fill', squared, 1.)
    limit = cx.binary('mul_rows', one, radius2)
    inside = cx.binary('greater', limit, squared)
    cx.issue('mul', active, active, inside)
    inverse2 = emit_recip(cx, radius2, seed=_exact, steps=0)
    inverse = emit_recip(cx, radius, seed=_exact, steps=0)
    ratio = cx.binary('mul_rows', squared, inverse2)
    cx.issue('sub', ratio, one, ratio)
    cx.issue('mul_rows', ratio, ratio, inverse)
    factor = cx.select(active, ratio, 0.)
    _release(cx, one, limit, inside, ratio, inverse2, inverse)
    square = cx.binary('mul', factor, factor)
    weight = cx.binary('mul', square, factor)
    cx.issue('scale', weight, weight, 315 / (64 * pi))
    cx.issue('mul', weight, weight, boundary_mass)
    contribution = cx.select(active, weight, 0.)
    _reduce(cx, fields['increment'], particle, contribution)
    _release(cx, weight, contribution)
    density, pressure = fields['density'], fields['pressure']
    cx.issue('fill', density, density, 0.)
    cx.issue('copy_if', density, fields['fluid_density'], fields['valid'])
    cx.issue('add', density, density, fields['increment'])
    delta = cx.binary('sub', density, fields['reference_density'])
    cx.issue('mul', delta, delta, fields['pressure_coefficient'])
    cx.issue('fill', pressure, pressure, 0.)
    cx.issue('copy_if', pressure, delta, fields['valid'])
    cx.issue('scale', scale, scale, -6.)
    gradient = cx.binary('mul_rows', square, scale)
    _release(cx, delta, scale, square, factor)
    return gradient, laplace


def emit(cx, model, constants):
    fields = cx.fields
    particle, sample = fields['pair'].cols(0), fields['pair'].cols(1)
    pos, vel, mass, valid = _gather(cx, particle, fields['pos'], fields['vel'], fields['mass'], fields['valid'])
    boundary, raw_size, enabled, owner = _gather(cx, sample, fields['boundary_pos'], fields['boundary_mass'],
                                                fields['boundary_valid'], fields['wall_id'])
    active = fields['active']
    cx.issue('mul', active, valid, enabled)
    cx.issue('mul', active, active, fields['pair_valid'])
    size = cx.select(active, raw_size, 0.)
    _release(cx, valid, enabled, raw_size)
    cx.issue('sub', pos, pos, boundary)
    squared = emit_dot3(cx, pos, pos)
    radius = fields['smoothing_length']
    radius2 = cx.binary('mul', radius, radius)
    gradient, laplace = _density(cx, particle, active, squared, radius2, size)
    cx.release(radius2)
    density, pressure = _gather(cx, particle, fields['density'], fields['pressure'])
    rho = cx.select(active, density, 1.)
    rho2 = cx.binary('mul', rho, rho)
    cx.issue('scale', pressure, pressure, 2.)
    strength = _divide(cx, pressure, rho2)
    product = cx.binary('mul', mass, size)
    cx.issue('neg', product, product)
    cx.issue('mul', strength, strength, product)
    grad = _scale(cx, gradient, pos)
    normal = _scale(cx, strength, grad)
    _release(cx, density, pressure, rho2, strength, product, gradient, grad, pos)

    positive = cx.binary('ge', squared, 2.**-149)
    safe = cx.select(positive, squared, 1.)
    inverse = emit_rsqrt(cx, safe)
    cx.issue('mul', squared, squared, inverse)
    gap = cx.binary('fill', squared, 1.)
    cx.issue('mul_rows', gap, gap, radius)
    cx.issue('sub', gap, gap, squared)
    cx.issue('mul_rows', gap, gap, laplace)
    drag, volume = _divide(cx, mass, rho), _divide(cx, size, rho)
    cx.issue('mul', drag, drag, volume)
    cx.issue('mul_rows', drag, drag, fields['viscosity'])
    cx.issue('mul', drag, drag, gap)
    _release(cx, positive, safe, inverse, squared, gap, laplace, volume, mass, size, rho)
    center, translation, omega = _gather(cx, owner, fields['wall_center'], fields['wall_vel'], fields['wall_omega'])
    arm = cx.binary('sub', boundary, center)
    relative = emit_cross(cx, omega, arm)
    cx.issue('add', relative, translation, relative)
    cx.issue('sub', relative, relative, vel)
    viscous = _scale(cx, drag, relative)
    _release(cx, center, translation, omega, boundary, relative, vel, drag)
    _accumulate(cx, particle, active, (fields['pressure_force'], fields['viscosity_force']), (normal, viscous))
    opposite = cx.binary('add', normal, viscous)
    cx.issue('neg', opposite, opposite)
    moment = emit_cross(cx, arm, opposite)
    _accumulate(cx, owner, active, (fields['reaction'], fields['torque']), (opposite, moment))
    _release(cx, normal, viscous, arm, owner, opposite, moment)


def build(nparticle, nsample, nwall, nslot, G=1):
    sizes = nparticle, nsample, nwall, nslot
    if any(type(size) is not int or size < 1 for size in sizes):
        raise ValueError('expected positive physical capacities')
    cx = _conv.Context(G)
    for name, rows in zip(BINDING.reads + BINDING.writes, _rows(*sizes), strict=True):
        width = 3 if name in _VECTORS else 2 if name == 'pair' else 1
        cx.fields[name] = cx.temp(rows, width, nl.int32 if name in _INT else nl.float32)
    emit(cx, None, ())
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(pos, vel, mass, fluid_density, valid, boundary_pos, boundary_mass, boundary_valid, wall_id,
               wall_center, wall_vel, wall_omega, pair, pair_valid, smoothing_length, reference_density,
               pressure_coefficient, viscosity):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, source in enumerate((pos, vel, mass, fluid_density, valid, boundary_pos, boundary_mass,
                                        boundary_valid, wall_id, wall_center, wall_vel, wall_omega, pair, pair_valid,
                                        smoothing_length, reference_density, pressure_coefficient, viscosity)):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    types = tuple(np.int32 if name in _INT else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(types)], types)


def bind(pos, vel, mass, fluid_density, valid, boundary_pos, boundary_mass, boundary_valid, wall_id, wall_center,
         wall_vel, wall_omega, pair, pair_valid, smoothing_length, reference_density, pressure_coefficient, viscosity):
    values = locals().copy()
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.dtype != np.float32 or pos.shape[-1] != 3:
        raise ValueError('expected float32 pos (E,N,3)')
    sizes = []
    for name in ('pos', 'boundary_pos', 'wall_center', 'pair'):
        array = np.asarray(values[name])
        if array.ndim != 3 or len(array) != len(pos) or array.shape[2] != (2 if name == 'pair' else 3):
            raise ValueError(f'invalid {name} shape')
        sizes.append(array.shape[1])
    particles, samples, walls, _ = sizes
    data = SimpleNamespace(nenv=len(pos), sizes=tuple(sizes))
    for name, rows in zip(BINDING.reads, _rows(*sizes)[:len(BINDING.reads)], strict=True):
        dtype = bool if name.endswith('valid') else None if name in _INT else np.float32
        array = np.asarray(values[name], dtype=dtype)
        if name in ('smoothing_length', 'viscosity'):
            if array.ndim or not isfinite(array) or array < 0 or (name == 'smoothing_length' and array == 0):
                raise ValueError(f'invalid {name}')
            array = np.broadcast_to(array, (data.nenv,))
        else:
            shape = (data.nenv, rows)
            if name in _VECTORS or name == 'pair':
                shape += (2 if name == 'pair' else 3,)
            if name in ('reference_density', 'pressure_coefficient'):
                array = np.broadcast_to(array, shape)
            if array.shape != shape or (name in ('wall_id', 'pair') and array.dtype.kind not in 'iu'):
                raise ValueError(f'invalid {name}, expected {shape}')
            if not rows:
                array = np.zeros((data.nenv, 1, *shape[2:]), array.dtype)
        setattr(data, name, array)
    for env, slot in zip(*np.nonzero(data.pair_valid), strict=True):
        particle, sample = data.pair[env, slot]
        if not (0 <= particle < particles and 0 <= sample < samples):
            raise ValueError('pair endpoint out of range')
        enabled = data.valid[env, particle] and data.boundary_valid[env, sample]
        if enabled and not 0 <= data.wall_id[env, sample] < walls:
            raise ValueError('wall_id out of range')
    return data


def run(*args, G=1, **kwargs):
    """Return the reference's seven fields; the physical active mask also guards density validation."""
    data = bind(*args, **kwargs)
    leaf = build(*(max(1, size) for size in data.sizes), G=G)
    results = []
    for name, rows in zip(leaf.writes, _rows(*data.sizes)[-len(leaf.writes):], strict=True):
        shape = (data.nenv, rows, 3) if name in _VECTORS else (data.nenv, rows)
        results.append(np.empty(shape, np.int32 if name == 'active' else np.float32))
    width = 128 * G
    for batch, inputs in enumerate(leaf.batches(data)):
        for target, tile in zip(results, leaf.simulate_batch(*inputs), strict=True):
            chunk = target[batch * width:(batch + 1) * width]
            chunk[:] = tile.reshape(width, -1, *target.shape[2:])[:len(chunk), :target.shape[1]]
    env, slot = np.nonzero(results.pop())
    for value in results[1][env, data.pair[env, slot, 0]]:
        if not isfinite(value) or value <= 0:
            raise ValueError('interacting particles require positive finite total density')
    return tuple(results)


sph_boundary = run
