"""Resident rotating-frame SPH step with stable upper-triangle compaction."""

from itertools import combinations
from math import pi
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math.kernel import (
    _normalize_quat,
    _release,
    _scale,
    emit_cross,
    emit_dot3,
    emit_quat_integrate,
    emit_rotate,
    emit_scale_add,
)
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.sph.core.sph_cell_neighbors.kernel import _indices, _match
from neuron_sim.sph.core.sph_density.kernel import _exact
from neuron_sim.sph.core.sph_pressure_step.kernel import _masked_xyz, _positive
from neuron_sim.sph.transport.sph_thermal_buoyancy.kernel import _finite
from neuron_sim.sph.boundary.sph_rotating_equilibrium.static import BINDING


def _expand(cx, value, count):
    result = cx.temp(count, value.shape[1])
    cx.issue('fill', result, result, 1.)
    cx.issue('mul_rows', result, result, value)
    return result


def _integer(cx, value):
    result = cx.temp(*value.shape, nl.int32)
    cx.issue('copy', result, value)
    return result


def _background(cx, fields, out, active, pos, vel, spin, density):
    count = pos.shape[0]
    surface = fields['free_surface']
    gravity = _expand(cx, fields['gravity'], count)
    offset = _expand(cx, surface, count)
    cx.issue('sub', offset, offset, pos)
    head = emit_dot3(cx, offset, gravity)
    reference = emit_cross(cx, fields['omega'], surface)
    squared = emit_dot3(cx, reference, reference)
    difference = _expand(cx, squared, count)
    rotation = emit_cross(cx, spin, pos)
    radial = emit_dot3(cx, rotation, rotation)
    cx.issue('sub', difference, difference, radial)
    cx.issue('scale', difference, difference, .5)
    cx.issue('add', head, head, difference)
    potential = out['effective_potential'] = cx.select(active, head, 0.)
    _release(cx, offset, head, reference, squared, difference, radial)
    rho0 = _expand(cx, fields['reference_density'], count)
    pressure = out['background_pressure'] = cx.binary('neg', rho0)
    cx.issue('mul', pressure, pressure, potential)
    residual = cx.binary('sub', fields['pressure'], pressure)
    out['perturbation_pressure'] = cx.select(active, residual, 0.)
    centrifugal = out['centrifugal'] = emit_cross(cx, spin, rotation)
    cx.issue('neg', centrifugal, centrifugal)
    cx.issue('add', gravity, centrifugal, gravity)
    effective = out['effective_gravity'] = _masked_xyz(cx, active, gravity)
    cx.issue('sub', rho0, density, rho0)
    fraction = emit_div(cx, rho0, density, seed=_exact, steps=0)
    out['buoyancy_acc'] = _scale(cx, fraction, effective)
    coriolis = out['coriolis'] = emit_cross(cx, spin, vel)
    cx.issue('scale', coriolis, coriolis, -2.)
    _release(cx, gravity, rotation, residual, rho0, fraction)


def _pack(cx, out, edges, hit, force, degree):
    slots = _indices(cx, len(edges))
    ones = cx.binary('fill', slots, 1.)
    rank = cx.temp(1, 1)
    cx.issue('fill', rank, rank, 0.)
    pair = out['pair'] = cx.temp(len(edges), 2, nl.int32)
    cx.issue('fill', pair, pair, -1)
    packed = out['pair_force'] = cx.temp(len(edges), 6)
    cx.issue('fill', packed, packed, 0.)
    value = cx.temp(len(edges), 1, nl.int32)
    total = out['perturbation_force']
    for index, edge in enumerate(edges):
        enabled = hit.rows(index, 1)
        write = _match(cx, slots, ones, rank)
        cx.issue('mul_rows', write, write, enabled)
        cx.issue('add', rank, rank, enabled)
        contribution = force.rows(index, 1)
        for side, particle in enumerate(edge):
            cx.issue('fill', value, value, particle)
            cx.issue('copy_if', pair.cols(side), value, write)
            target = total.rows(particle, 1)
            cx.issue('sub' if side else 'add', target, target, contribution)
            tally = degree.rows(particle, 1)
            cx.issue('add', tally, tally, enabled)
        for axis in range(3):
            component = cx.binary('mul_rows', ones, contribution.cols(axis))
            cx.issue('copy_if', packed.cols(axis), component, write)
            cx.release(component)
        cx.release(write)
    cx.issue('neg', packed.cols(3, 3), packed.cols(0, 3))
    valid = cx.binary('mul_rows', ones, rank)
    cx.issue('greater', valid, valid, slots)
    out['pair_valid'] = _integer(cx, valid)
    _release(cx, slots, ones, rank, value, valid)


def _pairs(cx, out, active, pos, mass, density, radius, degree):
    edges = tuple(combinations(range(pos.shape[0]), 2))
    left, right = zip(*edges, strict=True)

    def combine(tile, op):
        first = conv.gather_static(cx, tile, left)
        second = conv.gather_static(cx, tile, right)
        cx.issue(op, first, first, second)
        cx.release(second)
        return first

    delta = combine(pos, 'sub')
    distance = emit_dot3(cx, delta, delta)
    squared = cx.binary('mul', radius)
    limit = _expand(cx, squared, len(edges))
    hit = cx.binary('greater', limit, distance)
    enabled = combine(active, 'mul')
    cx.issue('mul', hit, hit, enabled)
    radial = emit_div(cx, distance, limit, seed=_exact, steps=0)
    _release(cx, limit, enabled, distance)
    cx.issue('offset', radial, radial, -1.)
    cx.issue('mul', radial, radial)
    power = cx.binary('mul', squared)
    cx.issue('mul', power, power, radius)
    factor = cx.binary('fill', power, -945 / (32 * pi))
    slope = emit_div(cx, factor, power, seed=_exact, steps=0)
    cx.issue('mul_rows', radial, radial, slope)
    gradient = _scale(cx, radial, delta)
    _release(cx, squared, power, factor, slope, radial, delta)
    rho2 = cx.binary('mul', density)
    good = _positive(cx, rho2)
    safe = cx.select(good, rho2, 1.)
    term = emit_div(cx, out['perturbation_pressure'], safe, seed=_exact, steps=0)
    weight = combine(term, 'add')
    product = combine(mass, 'mul')
    cx.issue('neg', product, product)
    cx.issue('mul', weight, product, weight)
    usable = combine(good, 'mul')
    cx.issue('mul', usable, usable, hit)
    raw = _scale(cx, weight, gradient)
    force = _masked_xyz(cx, usable, raw)
    _release(cx, rho2, good, safe, term, weight, product, usable, raw, gradient)
    _pack(cx, out, edges, hit, force, degree)
    _release(cx, hit, force)


def _commit(cx, fields, out, active, spin):
    count = active.shape[0]
    step = fields['dt']
    dt = _expand(cx, step, count)
    moving = cx.binary('le', dt, 0.)
    cx.issue('lt', moving, moving, 1.)
    cx.issue('mul', moving, moving, active)
    for name, derivative in (('vel', 'acceleration'), ('pos', 'vel')):
        update = emit_scale_add(cx, fields[name], dt, out[derivative])
        out[name] = _masked_xyz(cx, moving, update, fields[name])
        cx.release(update)
    _release(cx, moving, dt)
    origin = out['frame_pos'] = emit_scale_add(cx, fields['frame_pos'], step, fields['frame_vel'])
    integrated = emit_quat_integrate(cx, fields['frame_quat'], fields['omega'], step)
    out['frame_quat'] = _normalize_quat(cx, integrated)
    quat = _expand(cx, out['frame_quat'], count)
    position = _masked_xyz(cx, active, out['pos'])
    velocity = _masked_xyz(cx, active, out['vel'])
    transport = emit_cross(cx, spin, position)
    cx.issue('add', transport, velocity, transport)
    for name, local, base in (('world_pos', position, origin), ('world_vel', transport, fields['frame_vel'])):
        rotated = emit_rotate(cx, local, quat)
        world = _expand(cx, base, count)
        cx.issue('add', world, world, rotated)
        out[name] = _masked_xyz(cx, active, world)
        _release(cx, rotated, world)
    _release(cx, integrated, quat, position, velocity, transport)


def emit(cx, fields):
    count = fields['mass'].shape[0]
    valid = cx.binary('copy', fields['valid'])
    active = _positive(cx, fields['mass'])
    cx.issue('mul', active, active, valid)
    cx.issue('sub', valid, valid, active)
    out = {'bad_mass': _integer(cx, valid)}
    cx.release(valid)
    for name in ('density', 'pressure', 'pos', 'vel'):
        good = (_positive if name == 'density' else _finite)(cx, fields[name])
        cx.issue('mul', active, active, good)
        cx.release(good)
    out['active'] = _integer(cx, active)
    mass = cx.select(active, fields['mass'], 1.)
    density = cx.select(active, fields['density'], 1.)
    pos = _masked_xyz(cx, active, fields['pos'])
    vel = _masked_xyz(cx, active, fields['vel'])
    spin = _expand(cx, fields['omega'], count)
    _background(cx, fields, out, active, pos, vel, spin, density)
    force = out['perturbation_force'] = cx.binary('fill', pos, 0.)
    degree = cx.binary('fill', mass, 0.)
    if count > 1:
        _pairs(cx, out, active, pos, mass, density, fields['smoothing_length'], degree)
    out['degree'] = _integer(cx, degree)
    inverse = emit_recip(cx, mass, seed=_exact, steps=0)
    acc = out['acceleration'] = emit_scale_add(cx, out['buoyancy_acc'], inverse, force)
    cx.issue('add', acc, acc, out['coriolis'])
    _release(cx, inverse, mass, density, degree, pos, vel)
    _commit(cx, fields, out, active, spin)
    _release(cx, active, spin)
    return out


def build(nparticle, G=1):
    if type(nparticle) is not int or nparticle < 1:
        raise ValueError('expected a positive particle count')
    cx = conv.Context(G)
    vector, scalar = (nparticle, 3), (nparticle, 1)
    specs = (vector, vector, scalar, scalar, scalar, scalar, (1, 1), (1, 3), (1, 3), (1, 1), (1, 1),
             (1, 3), (1, 3), (1, 4), (1, 3))
    fields = {name: cx.temp(*shape, nl.int32 if name == 'valid' else nl.float32)
              for name, shape in zip(BINDING.reads, specs, strict=True)}
    result = emit(cx, fields)
    names = tuple(name for name in BINDING.writes if name in result)
    indices = tuple(result[name].slot for name in names)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {conv.CAPACITY}')
    cx.instructions['DMA'] = len(fields) + len(indices)

    @nki.jit
    def kernel(pos, vel, mass, valid, density, pressure, reference_density, gravity, free_surface, smoothing_length,
               dt, omega, frame_pos, frame_quat, frame_vel):
        slots = [nl.ndarray(shapes[idx], dtype=types[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        for idx, source in enumerate((pos, vel, mass, valid, density, pressure, reference_density, gravity,
                                      free_surface, smoothing_length, dt, omega, frame_pos, frame_quat, frame_vel)):
            nisa.dma_copy(dst=slots[idx], src=source)
        conv.execute_ops(slots, ops)
        outputs = []
        for idx in indices:
            output = nl.ndarray(shapes[idx], dtype=types[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[idx])
            outputs.append(output)
        return tuple(outputs)

    dtypes = tuple(np.int32 if name == 'valid' else np.float32 for name in fields)
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       kernel, shapes[:len(fields)], dtypes, output_names=names)


def prepare(pos, vel, mass, valid, density, pressure, reference_density, gravity, free_surface, smoothing_length,
            dt, omega, frame_pos, frame_quat, frame_vel):
    pos = np.asarray(pos)
    if pos.dtype != np.float32 or pos.ndim != 3 or pos.shape[-1] != 3:
        raise ValueError('expected float32 pos (env, particle, 3)')
    nenv = len(pos)
    data = SimpleNamespace(nenv=nenv, pos=pos, vel=np.asarray(vel, np.float32), mass=np.asarray(mass, np.float32),
                           valid=np.asarray(valid, bool), density=np.asarray(density, np.float32),
                           pressure=np.asarray(pressure, np.float32))
    scalars = (data.mass, data.valid, data.density, data.pressure)
    if data.vel.shape != pos.shape or any(field.shape != pos.shape[:2] for field in scalars):
        raise ValueError('particle fields must match pos')
    for name, value in (('gravity', gravity), ('free_surface', free_surface), ('omega', omega),
                        ('frame_pos', frame_pos), ('frame_quat', frame_quat), ('frame_vel', frame_vel)):
        width = 4 if name == 'frame_quat' else 3
        vector = np.asarray(value, np.float32)
        if vector.shape not in ((width,), (nenv, width)) or not np.isfinite(vector).all():
            raise ValueError('expected finite shared or per-environment vectors')
        setattr(data, name, np.broadcast_to(vector, (nenv, width)))
    if any(not any(quat) for quat in data.frame_quat):
        raise ValueError('expected nonzero frame_quat')
    for name, value in (('reference_density', reference_density), ('smoothing_length', smoothing_length), ('dt', dt)):
        scalar = np.asarray(value, np.float32)
        if (name == 'smoothing_length' and scalar.ndim) or not all(
                np.isfinite(item) and (item >= 0 if name == 'dt' else item > 0) for item in scalar.flat):
            raise ValueError(f'invalid {name}')
        setattr(data, name, np.broadcast_to(scalar, (nenv,)))
    return data


def unpack(leaf, data, batches):
    nenv, count = data.mass.shape
    slots = count * (count - 1) // 2
    tails = {'frame_pos': (3,), 'frame_quat': (4,), 'pair': (slots, 2), 'pair_valid': (slots,),
             'pair_force': (slots, 2, 3)}
    scalars = ('effective_potential', 'background_pressure', 'perturbation_pressure', 'active', 'bad_mass', 'degree')
    chunks = dict(zip(leaf.output_names, zip(*batches, strict=True), strict=True)) if nenv else {}
    outputs = {}
    for name in leaf.writes:
        tail = tails.get(name, (count,) if name in scalars else (count, 3))
        dtype = bool if name in ('active', 'bad_mass', 'pair_valid') else (
            np.int32 if name in ('degree', 'pair') else np.float32)
        if name in chunks:
            outputs[name] = np.concatenate(chunks[name]).reshape(-1, *tail)[:nenv].astype(dtype, copy=False)
        else:
            outputs[name] = np.empty((nenv, *tail), dtype)
    return outputs


def sph_rotating_equilibrium(pos, vel, mass, valid, density, pressure, reference_density, gravity, free_surface,
                             smoothing_length, dt, omega, frame_pos, frame_quat, frame_vel, *, G=1):
    data = prepare(pos, vel, mass, valid, density, pressure, reference_density, gravity, free_surface,
                   smoothing_length, dt, omega, frame_pos, frame_quat, frame_vel)
    leaf = build(data.mass.shape[1], G)
    return unpack(leaf, data, (leaf.simulate_batch(*args) for args in leaf.batches(data)))
