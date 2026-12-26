"""Fused elastic PIC step. Particle state is both input and committed output."""

from dataclasses import dataclass, field
from itertools import product
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.mpm.core.mpm_deformation_update import kernel as mpm_deformation_update
from neuron_sim.mpm.domain.mpm_grid_boundary import kernel as mpm_grid_boundary
from neuron_sim.mpm.core.mpm_grid_to_particle import kernel as mpm_grid_to_particle
from neuron_sim.mpm.core.mpm_grid_update import kernel as mpm_grid_update
from neuron_sim.mpm.core.mpm_particle_advection import kernel as mpm_particle_advection
from neuron_sim.mpm.core import mpm_particle_to_grid
from neuron_sim.mpm.material.mpm_stress_scatter import kernel as mpm_stress_scatter
from neuron_sim.types import Binding, make_data_class

STATE = ('particle_position', 'particle_velocity', 'deformation_gradient')
PLANES = mpm_grid_boundary.BINDING.reads[3:]
BINDING = Binding('mpm_elastic_step',
                  STATE + ('particle_mass', 'particle_valid', 'reference_volume', 'lame_lambda', 'shear_modulus',
                           'gravity', 'dt', 'external_force') + PLANES,
                  STATE + ('volume_ratio', 'volume', 'velocity_gradient', 'material_valid', 'flipped',
                           'grid_mass', 'grid_momentum', 'grid_force', 'free_velocity',
                           'grid_velocity', 'impulse', 'reaction'))
StepData = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))


@dataclass(frozen=True)
class Grid(mpm_particle_to_grid.Grid):
    nplane: int = 0
    _cache: dict = field(default_factory=dict, init=False, compare=False)

    def cache(self, key, factory):
        if key not in self._cache:
            self._cache[key] = factory()
        return self._cache[key]


def _tails(model):
    particles, nodes, planes = model.nparticle, prod(model.grid_shape), model.nplane
    scalar, vector, matrix = (particles, 1), (particles, 3), (particles, 9)
    inputs = (vector, vector, matrix, scalar, scalar, scalar, scalar, scalar, (1, 3), (1, 1), (nodes, 3))
    inputs += ((planes, 3),) * 3 + ((planes, 1),) * 3
    outputs = (scalar, scalar, matrix, scalar, scalar, (nodes, 1)) + ((nodes, 3),) * 5 + ((planes, 3),)
    return dict(zip(BINDING.reads + BINDING.writes[3:], inputs + outputs, strict=True))


def bind(state, mass, valid, reference_volume, lame_lambda, shear_modulus, origin, spacing, grid_shape,
         gravity, dt, external_force=0, boundary=None):
    """Pack the standalone elastic-step inputs without computing any dynamic geometry."""
    nenv, count = mass.shape
    if any(array.dtype != np.float32 for array in (*state, mass)) or valid.dtype != np.bool_:
        raise TypeError('expected float32 state and mass, boolean valid')
    if valid.shape != mass.shape or tuple(array.shape for array in state) != (
            (*mass.shape, 3), (*mass.shape, 3), (*mass.shape, 3, 3)):
        raise ValueError('inconsistent particle shapes')
    planes = 0 if boundary is None else boundary['normal'].shape[-2]
    model = Grid(count, tuple(origin), spacing, tuple(grid_shape), planes)
    arrays = dict(zip(STATE, state, strict=True), particle_mass=mass, particle_valid=valid)
    shared = dict(reference_volume=reference_volume, lame_lambda=lame_lambda, shear_modulus=shear_modulus,
                  gravity=gravity, dt=dt, external_force=external_force, **(boundary or {}))
    for name, (rows, width) in _tails(model).items():
        if name in arrays:
            continue
        shape = (nenv, rows) if width == 1 else (nenv, rows, width)
        if width == 9:
            shape = (nenv, rows, 3, 3)
        dtype = bool if name in ('enabled', 'material_valid', 'flipped') else np.float32
        if name in BINDING.reads and rows:
            arrays[name] = np.broadcast_to(np.asarray(shared[name], dtype=dtype), shape)
        else:
            arrays[name] = np.empty(shape, dtype=dtype)
    return model, StepData(nenv, np.float32, **arrays)


def _stencil(cx, axes):
    fields = cx.fields
    valid = fields['particle_valid']
    count = valid.shape[0]
    active = fields['particle_valid'] = cx.temp(count, 1, nl.int32)
    cx.issue('copy', active, valid)
    for axis, (_, start, _, upper) in enumerate(axes):
        for op, bound in (('ge', start), ('le', upper)):
            inside = cx.binary(op, fields['particle_position'].cols(axis), bound)
            cx.issue('mul', active, active, inside)
            cx.release(inside)

    base = cx.binary('fill', active, 0.)
    factors = []
    for axis, (size, start, step, upper) in enumerate(axes):
        position = fields['particle_position'].cols(axis)
        fraction = cx.select(active, position, start)
        cx.issue('offset', fraction, fraction, -start)
        cx.issue('scale', fraction, fraction, 1. / step)
        cell = cx.binary('fill', fraction, 0.)
        for split in range(1, size - 1):
            crossed = cx.binary('ge', fraction, float(split))
            cx.issue('add', cell, cell, crossed)
            cx.release(crossed)
        cx.issue('scale', base, base, float(size))
        cx.issue('add', base, base, cell)
        cx.issue('sub', fraction, fraction, cell)
        cx.release(cell)
        end = cx.binary('ge', position, upper)
        one = cx.binary('fill', fraction, 1.)
        cx.issue('copy_if', fraction, one, end)
        cx.release(end)
        cx.issue('sub', one, one, fraction)
        factors.append((one, fraction))

    indices = fields['node_index'] = cx.temp(count, 8, nl.int32)
    neighbors = fields['neighbor_valid'] = cx.temp(count, 8, nl.int32)
    weights = fields['weight'] = cx.temp(count, 8)
    gradients = fields['weight_gradient'] = cx.temp(count, 24)
    for slot, corner in enumerate(product(range(2), repeat=3)):
        offset = (corner[0] * axes[1][0] + corner[1]) * axes[2][0] + corner[2]
        cx.issue('offset', indices.cols(slot), base, float(offset))
        cx.issue('copy', neighbors.cols(slot), active)
        terms = [factors[axis][bit] for axis, bit in enumerate(corner)]
        weight = weights.cols(slot)
        cx.issue('mul', weight, terms[0], terms[1])
        cx.issue('mul', weight, weight, terms[2])
        for axis, bit in enumerate(corner):
            grad = gradients.cols(3 * slot + axis)
            cx.issue('scale', grad, terms[(axis + 1) % 3], (2 * bit - 1) / axes[axis][2])
            cx.issue('mul', grad, grad, terms[(axis + 2) % 3])
    cx.release(base)
    for pair in factors:
        for tile in pair:
            cx.release(tile)


def _deposit(cx, *, roll=False):
    """Reduce the same eight corner slots as stress, without scatter races.

    ``roll`` runs the per-node reduction as one runtime loop (``mpm_stress_scatter.node_sums``): the same
    instructions in the same node order, so grid mass and momentum are the same bits.
    """
    fields = cx.fields
    index, active = fields['node_index'], fields['particle_valid']
    mass = cx.select(active, fields['particle_mass'], 0.)
    velocity = [cx.select(active, fields['particle_velocity'].cols(axis), 0.) for axis in range(3)]
    amounts = [cx.temp(*index.shape) for _ in range(4)]
    for slot in range(8):
        amount = amounts[0].cols(slot)
        cx.issue('mul', amount, fields['weight'].cols(slot), mass)
        for axis, speed in enumerate(velocity):
            cx.issue('mul', amounts[axis + 1].cols(slot), amount, speed)
    for tile in (mass, *velocity):
        cx.release(tile)
    targets = [fields['grid_mass']] + [fields['grid_momentum'].cols(axis) for axis in range(3)]
    mpm_stress_scatter.node_sums(cx, index, tuple(zip(amounts, targets, strict=True)), 'sum_particles', roll=roll)
    for tile in amounts:
        cx.release(tile)


def emit(cx, model, axes, *, roll=False):
    fields = cx.fields
    count, nodes = model.nparticle, prod(model.grid_shape)
    valid = fields['particle_valid']
    _stencil(cx, axes)
    _deposit(cx, roll=roll)
    for name, width in (('piola', 9), ('tau', 9), ('slot_force', 24)):
        fields[name] = cx.temp(count, width)
    mpm_stress_scatter.emit(cx, roll=roll)
    for name in ('piola', 'tau', 'slot_force'):
        cx.release(fields.pop(name))
    force = cx.binary('add', fields['grid_force'], fields['external_force'])
    cx.fields = dict(fields, mass=fields['grid_mass'], momentum=fields['grid_momentum'],
                     force=force, velocity=fields['free_velocity'])
    mpm_grid_update.emit(cx)
    cx.release(force)
    if model.nplane:
        positions, momentum = cx.temp(nodes, 3), cx.temp(nodes, 3)
        for axis, (_, start, step, _) in enumerate(axes):
            for node, coords in enumerate(product(*(range(size) for size in model.grid_shape))):
                dest = positions.rows(node, 1).cols(axis)
                value = np.float32(start) + np.float32(coords[axis]) * np.float32(step)
                cx.issue('fill', dest, dest, float(value))
            cx.issue('mul', momentum.cols(axis), fields['grid_mass'], fields['free_velocity'].cols(axis))
        cx.fields = dict(fields, position=positions, mass=fields['grid_mass'], momentum=momentum,
                         velocity=fields['grid_velocity'])
        mpm_grid_boundary.emit(cx)
        cx.release(positions)
        cx.release(momentum)
    else:
        cx.issue('copy', fields['grid_velocity'], fields['free_velocity'])
        cx.issue('fill', fields['impulse'], fields['impulse'], 0.)
    recovered = cx.temp(count, 3)
    cx.fields = dict(fields, particle_velocity=recovered, position=fields['particle_position'],
                     velocity_new=recovered, position_next=cx.temp(count, 3))
    mpm_grid_to_particle.emit(cx)
    mpm_particle_advection.emit(cx)
    fields['particle_position'] = cx.fields['position_next']
    for axis in range(3):
        cx.issue('copy_if', fields['particle_velocity'].cols(axis), recovered.cols(axis), fields['particle_valid'])
    cx.release(recovered)
    fields['deformation_gradient_new'] = cx.temp(count, 9)
    cx.fields = dict(fields, valid=cx.temp(count, 1, nl.int32))
    mpm_deformation_update.emit(cx)
    cx.release(cx.fields['valid'])
    cx.fields = fields
    fields['deformation_gradient'] = fields['deformation_gradient_new']
    cx.issue('mul', fields['volume'], fields['reference_volume'], fields['volume_ratio'])
    for name in ('particle_valid', 'neighbor_valid', 'node_index', 'weight', 'weight_gradient'):
        cx.release(fields.pop(name))
    fields['particle_valid'] = valid


def execute_ops(slots, ops):
    for instruction in ops:
        if instruction[0] == 'gather':
            mpm_grid_to_particle.execute_ops(slots, (instruction,))
        elif instruction[0] == 'sum_particles':
            mpm_particle_to_grid.execute_ops(slots, (instruction,))
        else:
            mpm_stress_scatter.execute_ops(slots, (instruction,))


def build(m, G=1, *, roll=False):
    """``roll`` runs the deposit and force node reductions as runtime loops; the outputs are the same bits."""
    axes = m.axes()
    if m.nparticle < 1 or m.nplane < 0:
        raise ValueError('expected positive particle capacity and nonnegative plane count')
    cx = _conv.Context(G)
    for name, tail in _tails(m).items():
        if tail[0]:
            integer = name in ('particle_valid', 'enabled', 'material_valid', 'flipped')
            cx.fields[name] = cx.temp(*tail, nl.int32 if integer else nl.float32)
    reads = tuple(name for name in BINDING.reads if name in cx.fields)
    writes = tuple(name for name in BINDING.writes if name in cx.fields)
    emit(cx, m, axes, roll=roll)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in writes)
    ninput = len(reads)
    cx.instructions['DMA'] += ninput + len(outputs)

    @nki.jit
    def kernel(position, velocity, deformation, mass, valid, volume, lame, shear, gravity, dt, external,
               point=None, normal=None, wall=None, distance=None, friction=None, enabled=None):
        inputs = (position, velocity, deformation, mass, valid, volume, lame, shear, gravity, dt, external,
                  point, normal, wall, distance, friction, enabled)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(ninput):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        execute_ops(slots, ops)
        results = [nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm) for index in outputs]
        for number, index in enumerate(outputs):
            nisa.dma_copy(dst=results[number], src=slots[index])
        return tuple(results)

    dtypes = tuple(np.int32 if name in ('particle_valid', 'enabled') else np.float32 for name in reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:ninput], dtypes, reads, writes)
