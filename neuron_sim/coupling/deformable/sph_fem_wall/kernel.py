"""Resident SPH/FEM exchange with runtime triangle connectivity and material coordinates."""

from collections import namedtuple
from dataclasses import dataclass, field
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.sph.boundary.sph_boundary import kernel as sph_boundary
from neuron_sim.sph.core.sph_density import kernel as sph_density
from neuron_sim.primitives.vector_math.kernel import _release, _scale, emit_cross, emit_dot3, emit_scale_add
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.sph.boundary.sph_wall_heat.kernel import _gather, execute_ops
from neuron_sim.coupling.deformable.sph_fem_wall.static import BINDING

WallStep = namedtuple('WallStep', BINDING.writes)
_MASKS = {'fixed', 'valid', 'bad_mass', 'boundary_valid'}
_TRIPLES = {'pos', 'vel', 'position', 'velocity', 'faces', 'weights', 'origin', 'boundary_pos', 'boundary_vel',
            'normal', 'pressure_force', 'viscosity_force', 'reaction', 'torque', 'node_force', 'support_reaction'}


@dataclass(frozen=True)
class Model:
    particles: int
    nodes: int
    samples: int
    kernels: dict = field(default_factory=dict, compare=False, repr=False)

    def rows(self, name):
        if name in ('origin', 'smoothing_length', 'viscosity', 'dt'):
            return 1
        if name in ('position', 'velocity', 'inv_mass', 'fixed', 'node_force', 'support_reaction'):
            return self.nodes
        if name.startswith('boundary_') or name in ('faces', 'weights', 'surface_density', 'area', 'normal',
                                                   'reaction', 'torque'):
            return self.samples
        return self.particles


class State(SimpleNamespace):
    def replace(self, **changes):
        return State(**(vars(self) | changes))


def _choose(cx, mask, vector, default=0.):
    result = cx.temp(*vector.shape)
    if isinstance(default, _conv.Tile):
        cx.issue('copy', result, default)
    else:
        cx.issue('fill', result, result, default)
    for axis in range(3):
        cx.issue('copy_if', result.cols(axis), vector.cols(axis), mask)
    return result


def _sample(cx):
    fields = cx.fields
    corners = [_gather(cx, fields['faces'].cols(index), fields['position'], fields['velocity'])
               for index in range(3)]
    edges = [cx.binary('sub', corner[0], corners[0][0]) for corner in corners[1:]]
    cross = emit_cross(cx, *edges)
    squared = emit_dot3(cx, cross, cross)
    enabled = fields['boundary_valid']
    zero = cx.binary('fill', squared, 0.)
    cx.issue('greater', enabled, squared, zero)
    safe = cx.select(enabled, squared, 1.)
    inverse = emit_rsqrt(cx, safe)
    length = cx.binary('mul', squared, inverse)
    cx.issue('scale', fields['area'], length, .5)
    cx.issue('mul', inverse, inverse, enabled)
    fields['normal'] = _scale(cx, inverse, cross)
    cx.issue('mul', fields['boundary_mass'], fields['area'], fields['surface_density'])
    _release(cx, *edges, cross, squared, zero, safe, inverse, length)
    for name, values in zip(('boundary_pos', 'boundary_vel'), zip(*corners, strict=True), strict=True):
        total = _scale(cx, fields['weights'].cols(0), values[0])
        for index in (1, 2):
            term = _scale(cx, fields['weights'].cols(index), values[index])
            cx.issue('add', total, total, term)
            cx.release(term)
        fields[name] = _choose(cx, enabled, total)
        _release(cx, total, *values)


def _exchange(cx, active):
    fields = cx.fields
    particles, samples = active.shape[0], fields['faces'].shape[0]
    ids, flags, base = sph_density.emit(cx, fields['pos'], fields['mass'], active, fields['smoothing_length'])
    _release(cx, ids, flags)
    pair = cx.temp(particles * samples, 2, nl.int32)
    owners = cx.temp(samples, 1, nl.int32)
    for index in range(samples):
        row = owners.rows(index, 1)
        cx.issue('fill', row, row, index)
    for index in range(particles):
        block = pair.rows(index * samples, samples)
        cx.issue('fill', block.cols(0), block.cols(0), index)
        cx.issue('copy', block.cols(1), owners)
    center = _conv.gather_static(cx, fields['origin'], [0] * samples)
    omega = cx.binary('fill', center, 0.)
    pairs = cx.temp(particles * samples, 1, nl.int32)
    cx.issue('fill', pairs, pairs, 1)
    inside = cx.temp(particles * samples, 1, nl.int32)
    clean_mass = cx.select(active, fields['mass'], 0.)
    cx.fields = dict(fields, valid=active, mass=clean_mass, fluid_density=base, pair=pair, pair_valid=pairs,
                     active=inside, wall_id=owners, wall_center=center, wall_vel=fields['boundary_vel'],
                     wall_omega=omega)
    sph_boundary.emit(cx, None, ())
    cx.fields = fields
    _release(cx, pair, owners, center, omega, pairs, inside, base, clean_mass)


def _assemble(cx):
    fields = cx.fields
    samples = fields['faces'].shape[0]
    ids = cx.temp(3 * samples, 1, nl.int32)
    forces = cx.temp(3 * samples, 3)
    for sample in range(samples):
        for corner in range(3):
            index = 3 * sample + corner
            cx.issue('copy', ids.rows(index, 1), fields['faces'].rows(sample, 1).cols(corner))
            weight = fields['weights'].rows(sample, 1).cols(corner)
            term = _scale(cx, weight, fields['reaction'].rows(sample, 1))
            cx.issue('copy', forces.rows(index, 1), term)
            cx.release(term)
    enabled = cx.binary('fill', ids, 1.)
    sph_boundary._accumulate(cx, ids, enabled, (fields['node_force'],), (forces,))
    _release(cx, ids, forces, enabled)


def _advance(cx, pos, vel, mask, inverse, force):
    fields = cx.fields
    step = cx.binary('fill', inverse, 1.)
    cx.issue('mul_rows', step, step, fields['dt'])
    zero = cx.binary('fill', step, 0.)
    moving = cx.binary('greater', step, zero)
    cx.release(zero)
    cx.issue('mul', moving, moving, mask)
    acceleration = _scale(cx, inverse, force)
    speed = emit_scale_add(cx, fields[vel], step, acceleration)
    point = emit_scale_add(cx, fields[pos], step, speed)
    fields[vel] = _choose(cx, moving, speed, fields[vel])
    fields[pos] = _choose(cx, moving, point, fields[pos])
    _release(cx, step, moving, acceleration, speed, point)


def emit(cx, model, constants):
    fields = cx.fields
    _sample(cx)
    mass = fields['mass']
    zero = cx.binary('fill', mass, 0.)
    positive = cx.binary('greater', mass, zero)
    exponent = cx.binary('mask_bits', mass, 0x7f800000)
    finite = cx.binary('lt', exponent, float('inf'))
    cx.issue('mul', positive, positive, finite)
    active = cx.select(fields['valid'], positive, 0.)
    valid = cx.binary('copy', fields['valid'])
    cx.issue('sub', fields['bad_mass'], valid, active)
    _release(cx, zero, positive, exponent, finite, valid)
    _exchange(cx, active)
    _assemble(cx)
    force = cx.binary('add', fields['pressure_force'], fields['viscosity_force'])
    inverse = emit_recip_or(cx, mass, active, 0., seed=sph_boundary._exact, steps=0)
    _advance(cx, 'pos', 'vel', active, inverse, force)
    _release(cx, inverse, active, force)
    load = fields['node_force']
    opposite = cx.binary('neg', load)
    fields['support_reaction'] = _choose(cx, fields['fixed'], opposite)
    cx.release(opposite)
    free = cx.binary('lt', fields['fixed'], 1)
    inverse = cx.select(free, fields['inv_mass'], 0.)
    _advance(cx, 'position', 'velocity', free, inverse, load)
    _release(cx, free, inverse)


def build(m, G=1):
    if G in m.kernels:
        return m.kernels[G]
    cx = _conv.Context(G)
    for name in dict.fromkeys(BINDING.reads + BINDING.writes):
        if name not in ('boundary_pos', 'boundary_vel', 'normal', 'support_reaction'):
            dtype = nl.int32 if name in _MASKS or name == 'faces' else nl.float32
            cx.fields[name] = cx.temp(max(1, m.rows(name)), 3 if name in _TRIPLES else 1, dtype)
    emit(cx, m, ())
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(pos, vel, mass, valid, position, velocity, inv_mass, fixed, faces, weights, surface_density,
               smoothing_length, reference_density, pressure_coefficient, viscosity, dt, origin):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, source in enumerate((pos, vel, mass, valid, position, velocity, inv_mass, fixed, faces, weights,
                                        surface_density, smoothing_length, reference_density, pressure_coefficient,
                                        viscosity, dt, origin)):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    types = tuple(np.int32 if name in _MASKS or name == 'faces' else np.float32 for name in BINDING.reads)
    leaf = _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(types)], types)
    m.kernels[G] = leaf
    return leaf


def bind(pos, vel, mass, valid, position, velocity, inv_mass, fixed, faces, weights, surface_density,
         smoothing_length, reference_density, pressure_coefficient, viscosity, dt, origin=(0, 0, 0)):
    values = locals().copy()
    pos, position, faces = map(np.asarray, (pos, position, faces))
    if any(array.ndim != 3 or array.dtype != np.float32 or array.shape[2] != 3 for array in (pos, position)):
        raise ValueError('expected float32 particle and node positions')
    if np.asarray(velocity).dtype != np.float32 or np.asarray(fixed).dtype != np.bool_:
        raise ValueError('expected float32 node velocity and boolean fixed mask')
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer faces (sample,3)')
    model = Model(pos.shape[1], position.shape[1], len(faces))
    if (faces < 0).any() or (faces >= model.nodes).any():
        raise IndexError('wall node out of bounds')
    weights = np.asarray(weights, np.float32)
    if (weights.shape != faces.shape or not np.isfinite(weights).all() or (weights < 0).any()
            or any(abs(sum(row) - 1) > 8 * np.finfo(np.float32).eps for row in weights)):
        raise ValueError('expected nonnegative barycentric weights summing to one')
    data = State(nenv=len(pos), dtype=np.float32)
    for name in dict.fromkeys(BINDING.reads + BINDING.writes):
        rows = model.rows(name)
        shape = (len(pos), rows) + ((3,) if name in _TRIPLES else ())
        dtype = np.bool_ if name in _MASKS else np.int32 if name == 'faces' else np.float32
        if name not in values:
            array = np.empty(shape, dtype)
        else:
            array = np.asarray(values[name], dtype=dtype)
            if name == 'origin':
                array = np.broadcast_to(array, (len(pos), 3))[:, None]
            elif name in ('smoothing_length', 'viscosity', 'dt'):
                if name != 'dt' and array.ndim:
                    raise ValueError(f'expected scalar {name}')
                array = np.broadcast_to(array, (len(pos),))[:, None]
            elif name in ('pos', 'vel', 'position', 'velocity', 'valid', 'mass') and array.shape != shape:
                raise ValueError(f'expected {name} shape {shape}')
            array = np.broadcast_to(array, shape)
            if name in ('surface_density', 'smoothing_length', 'viscosity', 'dt'):
                if (not np.isfinite(array).all() or (array < 0).any()
                        or (name == 'smoothing_length' and (array == 0).any())):
                    raise ValueError(f'invalid {name}')
        if not rows:
            array = np.zeros((len(pos), 1, *shape[2:]), dtype)
        setattr(data, name, array)
    if model.nodes and not (data.fixed | (np.isfinite(data.inv_mass) & (data.inv_mass > 0))).all():
        raise ValueError('expected positive finite free inverse masses')
    return model, data


def run(*args, G=1, **kwargs):
    model, data = bind(*args, **kwargs)
    result = build(model, G).simulate(data)
    return WallStep(*(getattr(result, name)[:, :model.rows(name)] for name in BINDING.writes))


sph_fem_wall = run
