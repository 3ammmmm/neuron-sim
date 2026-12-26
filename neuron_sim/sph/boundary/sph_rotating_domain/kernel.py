"""Fused local Poly6 pressure and moving-frame transport on resident tiles."""

from math import pi
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.sph.core.sph_density import kernel as sph_density
from neuron_sim.sph.core.sph_pressure import kernel as sph_pressure
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.types import Binding

BINDING = Binding('sph_rotating_domain', (
    'pos', 'vel', 'mass', 'valid', 'frame_pos', 'frame_quat', 'frame_vel', 'frame_acc', 'omega', 'alpha',
    'smoothing_length', 'reference_density', 'pressure_coefficient', 'external_force', 'dt'), (
    'neighbor_valid', 'density', 'pressure', 'pair', 'pair_valid', 'grad_i', 'pair_force', 'force', 'count',
    'total_force', 'pos', 'vel', 'bad_mass', 'translation', 'centrifugal', 'coriolis', 'euler', 'relative_acc',
    'frame_pos', 'frame_vel', 'frame_quat', 'omega', 'world_pos', 'world_vel'))
_FRAME = ('frame_pos', 'frame_vel', 'frame_acc', 'omega', 'alpha')


def _repeat(cx, value, rows):
    ones = cx.temp(rows, value.shape[1])
    cx.issue('fill', ones, ones, 1.)
    result = cx.binary('mul_rows', ones, value)
    cx.release(ones)
    return result


def _masked(cx, mask, vector, fallback=None):
    result = cx.binary('fill', vector, 0.) if fallback is None else cx.binary('copy', fallback)
    for axis in range(vector.shape[1]):
        cx.issue('copy_if', result.cols(axis), vector.cols(axis), mask)
    return result


def _integer(cx, value):
    result = cx.temp(*value.shape, nl.int32)
    cx.issue('copy', result, value)
    return result


def _pressure(cx, offset, mass, active):
    fields, op = cx.fields, cx.binary
    count = mass.shape[0]
    radius = fields['smoothing_length']
    ids, neighbors, density = sph_density.emit(cx, offset, mass, active, radius)
    cx.release(ids)
    fields.update(neighbor_valid=neighbors, density=density, pressure=cx.temp(count, 1))
    valid = fields['valid']
    fields['valid'] = active
    sph_pressure.emit(cx, None, None)
    fields['valid'] = valid

    pairs = [(left, right) for left in range(count) for right in range(left + 1, count)] or [(0, 0)]
    slots = len(pairs)
    pair = fields['pair'] = cx.temp(slots, 2, nl.int32)
    enabled = fields['pair_valid'] = cx.temp(slots, 1, nl.int32)
    for slot, endpoints in enumerate(pairs):
        left, right = endpoints
        for side, index in enumerate(endpoints):
            cell = pair.rows(slot, 1).cols(side)
            cx.issue('fill', cell, cell, index)
        cx.issue('copy', enabled.rows(slot, 1), neighbors.rows(left, 1).cols(right))
    if count == 1:
        cx.issue('fill', enabled, enabled, 0)

    def combine(operation, tile):
        first, second = (conv.gather_static(cx, tile, indices) for indices in zip(*pairs, strict=True))
        result = op(operation, first, second)
        _math._release(cx, first, second)
        return result

    delta = combine('sub', offset)
    radius2 = op('mul', radius)
    inverse = emit_recip(cx, radius2, seed=sph_density._exact, steps=0)
    scale = emit_div(cx, op('fill', radius, 315 / (64 * pi)), op('mul', radius2, radius),
                     seed=sph_density._exact, steps=0)
    distance2 = _math.emit_dot3(cx, delta, delta)
    radial = op('sub', op('fill', distance2, 1.), op('mul_rows', distance2, inverse))
    factor = cx.select(enabled, radial, 0.)
    slope = op('mul_rows', op('mul', factor), op('mul', op('scale', scale, -6.), inverse))
    fields['grad_i'] = _math._scale(cx, slope, delta)

    bounded = cx.select(op('lt', density, 2.**64), density, 0.)
    squared = op('mul', bounded)
    usable = op('greater', squared, op('fill', squared, 0.))
    terms = emit_div(cx, fields['pressure'], cx.select(usable, squared, 1.), seed=sph_density._exact, steps=0)
    strength = op('mul', op('neg', combine('mul', mass)), combine('add', terms))
    gradient = fields['grad_i']
    zero = op('mul', op('ge', gradient, 0.), op('le', gradient, 0.))
    all_zero = cx.temp(slots, 1)
    cx.issue('min_cols', all_zero, zero)
    mask = op('mul', combine('mul', usable), cx.select(enabled, op('lt', all_zero, 1.), 0.))
    force_i = _masked(cx, mask, _math._scale(cx, strength, fields['grad_i']))
    fields['pair_force'] = _math._join(cx, force_i, op('neg', force_i))
    force = fields['force'] = op('fill', offset, 0.)
    degree = op('fill', mass, 0.)
    flags = op('copy', enabled)
    for slot, endpoints in enumerate(pairs):
        for side, index in enumerate(endpoints):
            row = force.rows(index, 1)
            cx.issue('sub' if side else 'add', row, row, force_i.rows(slot, 1))
            row = degree.rows(index, 1)
            cx.issue('add', row, row, flags.rows(slot, 1))
    fields['count'] = _integer(cx, degree)


def emit(cx, model=None, constants=None):
    fields, op = cx.fields, cx.binary
    mass, step = fields['mass'], fields['dt']
    count = mass.shape[0]
    valid = op('copy', fields['valid'])
    positive = op('greater', mass, op('fill', mass, 0.))
    active = op('mul', valid, op('mul', positive, op('lt', mass, float('inf'))))
    fields['bad_mass'] = _integer(cx, op('sub', valid, active))
    offset = _masked(cx, active, fields['pos'])
    relative = _masked(cx, active, fields['vel'])
    safe_mass = cx.select(active, mass, 1.)
    _pressure(cx, offset, safe_mass, active)

    def expand(value):
        return _repeat(cx, value, count)

    def advance(base, rate, interval=step):
        return _math.emit_scale_add(cx, base, interval, rate)

    def cross(left, right):
        return _math.emit_cross(cx, left, right)

    half = op('scale', step, .5)
    speed, acc = fields['frame_vel'], fields['frame_acc']
    spin, alpha = fields['omega'], fields['alpha']
    quat = _math._normalize_quat(cx, fields['frame_quat'])
    inverse = _math.emit_quat_inv(cx, quat)
    identity = op('fill', quat, 0.)
    cx.issue('fill', identity.cols(0), identity.cols(0), 1.)
    delta = _math.emit_quat_integrate(cx, identity, advance(spin, alpha, half), step)
    fields['frame_quat'] = _math._normalize_quat(cx, _math.emit_quat_mul(cx, quat, delta))
    fields['frame_pos'] = advance(fields['frame_pos'], advance(speed, acc, half))
    fields['frame_vel'] = advance(speed, acc)
    fields['omega'] = advance(spin, alpha)

    applied = _math.emit_rotate(cx, _masked(cx, active, fields['external_force']), expand(inverse))
    fields['total_force'] = op('add', fields['force'], applied)
    real = _math._scale(cx, emit_recip(cx, safe_mass, seed=sph_density._exact, steps=0), fields['total_force'])
    angular = expand(spin)
    rotation = cross(angular, offset)
    translation = _masked(cx, active, expand(op('neg', _math.emit_rotate(cx, acc, inverse))))
    fields['translation'] = translation
    fields['centrifugal'] = op('neg', cross(angular, rotation))
    fields['coriolis'] = op('scale', cross(angular, relative), -2.)
    fields['euler'] = op('neg', cross(expand(alpha), offset))
    drift_acc = op('add', real, translation)
    relative_acc = drift_acc
    for name in ('centrifugal', 'coriolis', 'euler'):
        relative_acc = op('add', relative_acc, fields[name])
    fields['relative_acc'] = relative_acc

    interval = expand(step)
    drift = advance(op('add', relative, rotation), drift_acc, interval)
    endpoint = advance(offset, op('sub', drift, _math._scale(cx, expand(half), translation)), interval)
    to_next = expand(_math.emit_quat_inv(cx, delta))
    next_spin = expand(fields['omega'])
    position = _math.emit_rotate(cx, endpoint, to_next)
    velocity = op('sub', _math.emit_rotate(cx, drift, to_next), cross(next_spin, position))
    moving = op('mul', active, op('greater', op('abs', interval), op('fill', interval, 0.)))
    fields['pos'] = _masked(cx, moving, position, fields['pos'])
    fields['vel'] = _masked(cx, moving, velocity, fields['vel'])
    basis = expand(fields['frame_quat'])
    local = _masked(cx, active, fields['pos'])
    transport = op('add', _masked(cx, active, fields['vel']), cross(next_spin, local))
    for name, origin, vector in [('world_pos', 'frame_pos', local), ('world_vel', 'frame_vel', transport)]:
        fields[name] = _masked(cx, active, op('add', expand(fields[origin]), _math.emit_rotate(cx, vector, basis)))


def build(count, G=1):
    if type(count) is not int or count < 1:
        raise ValueError('expected a positive particle capacity')
    cx = conv.Context(G)
    sizes = {name: (1, 3) for name in _FRAME}
    sizes.update(frame_quat=(1, 4), dt=(1, 1), smoothing_length=(1, 1))
    for name in ('pos', 'vel', 'external_force'):
        sizes[name] = (count, 3)
    for name in BINDING.reads:
        cx.fields[name] = cx.temp(*sizes.get(name, (count, 1)), nl.int32 if name == 'valid' else nl.float32)
    emit(cx)
    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    inputs = len(BINDING.reads)
    cx.instructions['DMA'] = inputs + len(outputs)

    @nki.jit
    def kernel(pos, vel, mass, valid, frame_pos, frame_quat, frame_vel, frame_acc, omega, alpha,
               smoothing_length, reference_density, pressure_coefficient, external_force, dt):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, source in enumerate((pos, vel, mass, valid, frame_pos, frame_quat, frame_vel, frame_acc,
                                        omega, alpha, smoothing_length, reference_density, pressure_coefficient,
                                        external_force, dt)):
            nisa.dma_copy(dst=slots[index], src=source)
        conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            dest = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=dest, src=slots[index])
            results.append(dest)
        return tuple(results)

    types = tuple(np.int32 if name == 'valid' else np.float32 for name in BINDING.reads)
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       kernel, shapes[:inputs], types)


def pack(pos, vel, mass, valid, frame_pos, frame_quat, frame_vel, frame_acc, omega, alpha,
         smoothing_length, reference_density, pressure_coefficient, external_force, dt, *, eos):
    if eos != 'linear':
        raise ValueError(f'Unsupported SPH equation of state: {eos!r}')
    pos = np.asarray(pos)
    if pos.dtype != np.float32 or pos.ndim != 3 or pos.shape[-1] != 3:
        raise ValueError('expected float32 pos (env, particle, 3)')
    nenv, count = pos.shape[:2]
    data = SimpleNamespace(nenv=nenv, count=count, pos=pos, vel=np.asarray(vel, np.float32),
                           mass=np.asarray(mass, np.float32), valid=np.asarray(valid, bool))
    if data.vel.shape != pos.shape or data.mass.shape != pos.shape[:2] or data.valid.shape != data.mass.shape:
        raise ValueError('vel, mass and valid must match particle layout')

    def broadcast(value, *tail):
        return np.broadcast_to(np.asarray(value, np.float32), (nenv, *tail))

    for name, value in zip(_FRAME, (frame_pos, frame_vel, frame_acc, omega, alpha), strict=True):
        setattr(data, name, broadcast(value, 3))
    data.frame_quat = broadcast(frame_quat, 4)
    if not np.isfinite(data.frame_quat).all() or not data.frame_quat.any(axis=-1).all():
        raise ValueError('expected finite nonzero frame_quat')
    radius = np.asarray(smoothing_length, np.float32)
    if radius.ndim or not np.isfinite(radius) or radius <= 0:
        raise ValueError('h must be a positive finite scalar')
    data.smoothing_length = broadcast(radius)
    data.dt = broadcast(dt)
    data.reference_density = broadcast(reference_density, count)
    data.pressure_coefficient = broadcast(pressure_coefficient, count)
    data.external_force = broadcast(external_force, count, 3)
    if not count:
        for name in ('pos', 'vel', 'mass', 'valid', 'reference_density', 'pressure_coefficient', 'external_force'):
            array = getattr(data, name)
            setattr(data, name, np.zeros((nenv, 1, *array.shape[2:]), array.dtype))
    return data


def _run(data, leaf, launch):
    count = data.count
    pairs = count * (count - 1) // 2
    tails = dict(neighbor_valid=(count, count), pair=(pairs, 2), pair_valid=(pairs,), grad_i=(pairs, 3),
                 pair_force=(pairs, 2, 3), frame_quat=(4,))
    tails.update({name: (3,) for name in _FRAME})
    tails.update({name: (count,) for name in ('density', 'pressure', 'count', 'bad_mass')})
    result = {}
    for name in leaf.writes:
        dtype = bool if name in ('neighbor_valid', 'pair_valid', 'bad_mass') else (
            np.int32 if name in ('pair', 'count') else np.float32)
        result[name] = np.empty((data.nenv, *tails.get(name, (count, 3))), dtype)
    batch = 128 * leaf.G
    for start, args in zip(range(0, data.nenv, batch), leaf.batches(data), strict=True):
        for target, output in zip(result.values(), launch(*args), strict=True):
            chunk = target[start:start + batch]
            if chunk.size:
                chunk[:] = output.reshape(batch, *chunk.shape[1:])[:len(chunk)]
    return result


def sph_rotating_domain(pos, vel, mass, valid, frame_pos, frame_quat, frame_vel, frame_acc, omega, alpha,
                        smoothing_length, reference_density, pressure_coefficient, external_force, dt, *, eos, G=1):
    """Advance float32 particles and their reference frame in physical NKI batches."""
    data = pack(pos, vel, mass, valid, frame_pos, frame_quat, frame_vel, frame_acc, omega, alpha,
                smoothing_length, reference_density, pressure_coefficient, external_force, dt, eos=eos)
    leaf = build(max(1, data.count), G)
    return _run(data, leaf, leaf.simulate_batch)
