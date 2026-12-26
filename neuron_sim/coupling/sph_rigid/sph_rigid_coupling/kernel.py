"""Resident SPH sample exchange and semi-implicit fluid and rigid motion."""

from math import prod
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.constraint.maximal.maximal_free_motion import kernel as maximal_free_motion
from neuron_sim.sph.boundary.sph_boundary import kernel as sph_boundary
from neuron_sim.primitives.vector_math.kernel import _release
from neuron_sim.sph.core.sph_pressure_step.kernel import _masked_xyz, _positive
from neuron_sim.sph.boundary.sph_wall_heat.kernel import _gather, execute_ops
from neuron_sim.types import Binding

BINDING = Binding('sph_rigid_coupling', (
    'pos', 'vel', 'mass', 'fluid_density', 'valid', 'boundary_local', 'boundary_mass', 'boundary_valid',
    'body_id', 'xpos', 'xquat', 'velocity', 'omega', 'body_mass', 'inertia', 'pair', 'pair_valid',
    'smoothing_length', 'reference_density', 'pressure_coefficient', 'viscosity', 'dt', 'fixed', 'kinematic'), (
    'boundary_pos', 'boundary_vel', 'boundary_density', 'density', 'pressure', 'pressure_force', 'viscosity_force',
    'force', 'reaction', 'body_force', 'body_torque', 'pos', 'vel', 'bad_mass', 'xpos', 'xquat', 'velocity', 'omega'))
_MASKS = {'valid', 'boundary_valid', 'pair_valid', 'fixed', 'kinematic', 'bad_mass'}
_INT = _MASKS | {'pair', 'body_id'}
_BROADCAST = {'body_mass', 'inertia', 'fixed', 'kinematic', 'dt', 'reference_density', 'pressure_coefficient'}


def _shapes(particles, samples, bodies, slots):
    groups = {
        'pos vel pressure_force viscosity_force force': (particles, 3),
        'mass fluid_density valid reference_density pressure_coefficient boundary_density density pressure bad_mass':
            (particles,),
        'boundary_local boundary_pos boundary_vel reaction': (samples, 3),
        'boundary_mass boundary_valid body_id': (samples,),
        'xpos velocity omega body_force body_torque': (bodies, 3),
        'xquat': (bodies, 4), 'inertia': (bodies, 3, 3), 'body_mass fixed kinematic': (bodies,),
        'pair': (slots, 2), 'pair_valid': (slots,), 'smoothing_length viscosity dt': (),
    }
    return {name: shape for names, shape in groups.items() for name in names.split()}


def _samples(cx, fields):
    center, quat, linear, spin = _gather(cx, fields['body_id'], fields['xpos'], fields['xquat'],
                                         fields['velocity'], fields['omega'])
    rotation = _math.emit_quat_to_mat(cx, quat)
    arm = _math.emit_mat_vec(cx, rotation, fields['boundary_local'])
    _release(cx, rotation, quat)
    tangent = _math.emit_cross(cx, spin, arm)
    cx.issue('add', center, center, arm)
    cx.issue('add', linear, linear, tangent)
    fields['boundary_pos'] = _masked_xyz(cx, fields['boundary_valid'], center)
    fields['boundary_vel'] = _masked_xyz(cx, fields['boundary_valid'], linear)
    _release(cx, center, linear, spin, tangent)
    return arm


def _exchange(cx, fields, valid, mass):
    arm = _samples(cx, fields)
    samples = arm.shape[0]
    ordinal = cx.temp(samples, 1, nl.int32)
    for index in range(samples):
        row = ordinal.rows(index, 1)
        cx.issue('fill', row, row, index)
    zero = cx.binary('fill', arm, 0.)
    torque = cx.temp(samples, 3)
    active = cx.temp(*fields['pair_valid'].shape, nl.int32)
    cx.fields = dict(fields, valid=valid, mass=mass, wall_id=ordinal, wall_center=fields['boundary_pos'],
                     wall_vel=fields['boundary_vel'], wall_omega=zero, increment=fields['boundary_density'],
                     torque=torque, active=active)
    sph_boundary.emit(cx, None, ())
    cx.fields = fields
    _release(cx, ordinal, zero, torque, active)
    moment = _math.emit_cross(cx, arm, fields['reaction'])
    sph_boundary._accumulate(cx, fields['body_id'], fields['boundary_valid'],
                             (fields['body_force'], fields['body_torque']), (fields['reaction'], moment))
    _release(cx, arm, moment)


def emit(cx, model, constants):
    fields = cx.fields
    positive = _positive(cx, fields['mass'])
    valid = cx.temp(*positive.shape, nl.int32)
    cx.issue('mul', valid, positive, fields['valid'])
    cx.issue('sub', fields['bad_mass'], fields['valid'], valid)
    cx.release(positive)
    mass = cx.select(valid, fields['mass'], 1.)
    _exchange(cx, fields, valid, mass)
    fields['force'] = cx.binary('add', fields['pressure_force'], fields['viscosity_force'])
    step = cx.binary('fill', mass, 1.)
    cx.issue('mul_rows', step, step, fields['dt'])
    factor = sph_boundary._divide(cx, step, mass)
    linear = _math.emit_scale_add(cx, fields['vel'], factor, fields['force'])
    position = _math.emit_scale_add(cx, fields['pos'], step, linear)
    fields['vel'] = _masked_xyz(cx, valid, linear, fields['vel'])
    fields['pos'] = _masked_xyz(cx, valid, position, fields['pos'])
    _release(cx, mass, step, factor, linear, position, valid)
    gravity = cx.temp(1, 3)
    cx.issue('fill', gravity, gravity, 0.)
    bodies = fields['body_mass'].shape[0]
    cx.fields = dict(fields, gravity=gravity, mass=fields['body_mass'], body_inertia=fields['inertia'],
                     force=fields['body_force'], torque=fields['body_torque'], inv_inertia=cx.temp(bodies, 9),
                     inv_mass=cx.temp(bodies, 1))
    maximal_free_motion.emit(cx, model, constants)
    _release(cx, gravity, cx.fields['inv_mass'], cx.fields['inv_inertia'], cx.fields['inertia'])
    cx.fields = fields


def build(nparticle, nsample, nbody, nslot, G=1):
    sizes = nparticle, nsample, nbody, nslot
    if any(type(size) is not int or size < 1 for size in sizes):
        raise ValueError('expected positive physical capacities')
    spec = _shapes(*sizes)
    cx = _conv.Context(G)
    for name in (*BINDING.reads, 'boundary_density', 'density', 'pressure', 'pressure_force', 'viscosity_force',
                 'reaction', 'body_force', 'body_torque', 'bad_mass'):
        rows, *tail = spec[name] or (1,)
        cx.fields[name] = cx.temp(rows, prod(tail), nl.int32 if name in _INT else nl.float32)
    emit(cx, None, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(pos, vel, mass, fluid_density, valid, boundary_local, boundary_mass, boundary_valid, body_id,
               xpos, xquat, velocity, omega, body_mass, inertia, pair, pair_valid, smoothing_length,
               reference_density, pressure_coefficient, viscosity, dt, fixed, kinematic):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (pos, vel, mass, fluid_density, valid, boundary_local, boundary_mass, boundary_valid, body_id,
                  xpos, xquat, velocity, omega, body_mass, inertia, pair, pair_valid, smoothing_length,
                  reference_density, pressure_coefficient, viscosity, dt, fixed, kinematic)
        for index, source in enumerate(inputs):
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


def bind(pos, vel, mass, fluid_density, valid, boundary_local, boundary_mass, boundary_valid, body_id,
         xpos, xquat, velocity, omega, body_mass, inertia, pair, pair_valid, smoothing_length,
         reference_density, pressure_coefficient, viscosity, dt, *, fixed=False, kinematic=False):
    values = locals().copy()
    if np.asarray(pos).dtype != np.float32:
        raise ValueError('expected float32 pos')
    sizes = []
    for name in ('pos', 'boundary_local', 'xpos', 'pair'):
        array = np.asarray(values[name])
        if array.ndim != 3:
            raise ValueError(f'invalid {name} shape')
        sizes.append(array.shape[1])
    data = SimpleNamespace(nenv=len(pos), sizes=tuple(sizes))
    spec = _shapes(*sizes)
    for name in BINDING.reads:
        if name in ('fixed', 'kinematic') and np.asarray(values[name]).dtype != np.bool_:
            raise ValueError('expected boolean body masks')
        dtype = bool if name in _MASKS else None if name in _INT else np.float32
        array = np.asarray(values[name], dtype=dtype)
        shape = (data.nenv, *spec[name])
        if name in ('smoothing_length', 'viscosity'):
            if array.ndim or not np.isfinite(array) or array < 0 or (name == 'smoothing_length' and array == 0):
                raise ValueError(f'invalid {name}')
            array = np.broadcast_to(array, shape)
        elif name in _BROADCAST:
            array = np.broadcast_to(array, shape)
        if array.shape != shape or (name in ('body_id', 'pair') and array.dtype.kind not in 'iu'):
            raise ValueError(f'invalid {name}, expected {shape}')
        if len(shape) > 1 and not shape[1]:
            array = np.zeros((data.nenv, 1, *shape[2:]), array.dtype)
        setattr(data, name, array)
    if any(not step > 0 for step in data.dt) or any(not value >= 0 for value in data.body_mass.flat):
        raise ValueError('expected nonnegative mass and positive dt')
    owners = data.body_id[data.boundary_valid]
    if any(not 0 <= owner < sizes[2] for owner in owners):
        raise ValueError('body_id out of range')
    endpoints = data.pair[data.pair_valid]
    if any(not (0 <= particle < sizes[0] and 0 <= sample < sizes[1]) for particle, sample in endpoints):
        raise ValueError('pair endpoint out of range')
    return data


def execute(leaf, data, launch):
    spec = _shapes(*data.sizes)
    results = {name: np.empty((data.nenv, *spec[name]), bool if name in _MASKS else np.float32)
               for name in leaf.writes}
    width = 128 * leaf.G
    for batch, inputs in enumerate(leaf.batches(data)):
        for target, tile in zip(results.values(), launch(leaf, *inputs), strict=True):
            chunk = target[batch * width:(batch + 1) * width]
            chunk[:] = tile.reshape(width, -1, *target.shape[2:])[:len(chunk), :target.shape[1]]
    return results


def run(*args, G=1, **kwargs):
    data = bind(*args, **kwargs)
    leaf = build(*(max(1, size) for size in data.sizes), G=G)
    return execute(leaf, data, _conv.Kernel.simulate_batch)


sph_rigid_coupling = run
