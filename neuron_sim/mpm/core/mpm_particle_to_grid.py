"""Node-owned trilinear MPM transfer for the standalone particle-to-grid array interface."""

from dataclasses import dataclass
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding, make_data_class

OPERATOR = Operator(
    name="mpm_particle_to_grid",
    summary="Node-owned trilinear MPM particle-to-grid transfer on raw float32 particle arrays.",
    reference=(),
    kernel=("build", "BINDING", "ParticleData", "Grid", "emit", "execute_ops", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="chip",
    internal=False,
)

BINDING = Binding('mpm_particle_to_grid', ('position', 'mass', 'velocity', 'valid'), ('grid_mass', 'grid_momentum'))
ParticleData = make_data_class(BINDING.reads + BINDING.writes)


@dataclass(frozen=True)
class Grid:
    nparticle: int
    origin: tuple
    spacing: float | tuple
    grid_shape: tuple

    def axes(self):
        shape = np.asarray(self.grid_shape)
        origin = np.asarray(self.origin, dtype=np.float32)
        spacing = np.asarray(self.spacing, dtype=np.float32)
        if shape.shape != (3,) or shape.dtype.kind not in 'iu' or min(shape) < 2:
            raise ValueError('grid_shape must specify at least two nodes per axis')
        if origin.shape != (3,) or not np.isfinite(origin).all():
            raise ValueError('origin must be a finite 3-vector')
        if spacing.shape not in ((), (3,)) or not np.isfinite(spacing).all() or (spacing <= 0).any():
            raise ValueError('spacing must be positive and finite')
        return tuple((int(count), float(start), float(step), float(start + np.float32(count - 1) * step))
                     for count, start, step in zip(shape, origin, np.broadcast_to(spacing, (3,)), strict=True))


def _axis_weights(cx, position, active, axis):
    count, start, step, upper = axis
    coord = cx.select(active, position, start)
    cx.issue('offset', coord, coord, -start)
    cx.issue('scale', coord, coord, 1.0 / step)
    endpoint = cx.binary('ge', position, upper)
    last = cx.temp(*coord.shape)
    cx.issue('fill', last, last, float(count - 1))
    cx.issue('copy_if', coord, last, endpoint)
    cx.release(last)
    cx.release(endpoint)
    weights = []
    for node in range(count):
        distance = cx.binary('offset', coord, -float(node))
        absolute = cx.binary('abs', distance)
        cx.release(distance)
        cx.issue('scale', absolute, absolute, -1.0)
        cx.issue('offset', absolute, absolute, 1.0)
        support = cx.binary('ge', absolute, 0.0)
        cx.issue('mul', absolute, absolute, support)
        cx.release(support)
        weights.append(absolute)
    cx.release(coord)
    return weights


def _sum_particles(cx, target, source):
    cx.ops.append(('sum_particles', target.ref(), source.ref(), None))
    cx.instructions['Vector'] += 1


def emit(cx, model, constants):
    """Form separable hats once, then reduce all particles for each owned node."""
    position = cx.fields['position']
    active = cx.binary('copy', cx.fields['valid'])
    for axis, (_, start, _, upper) in enumerate(constants):
        for op, bound in (('ge', start), ('le', upper)):
            inside = cx.binary(op, position.cols(axis), bound)
            cx.issue('mul', active, active, inside)
            cx.release(inside)
    mass = cx.select(active, cx.fields['mass'], 0)
    velocity = [cx.select(active, cx.fields['velocity'].cols(axis), 0) for axis in range(3)]
    hats = [_axis_weights(cx, position.cols(axis), active, spec) for axis, spec in enumerate(constants)]
    cx.release(active)
    node = 0
    for x_weight in hats[0]:
        for y_weight in hats[1]:
            plane = cx.binary('mul', x_weight, y_weight)
            for z_weight in hats[2]:
                deposited = cx.binary('mul', plane, z_weight)
                cx.issue('mul', deposited, deposited, mass)
                _sum_particles(cx, cx.fields['grid_mass'].rows(node, 1), deposited)
                momentum = cx.fields['grid_momentum'].rows(node, 1)
                for axis, speed in enumerate(velocity):
                    component = cx.binary('mul', deposited, speed)
                    _sum_particles(cx, momentum.cols(axis), component)
                    cx.release(component)
                cx.release(deposited)
                node += 1
            cx.release(plane)
    for tile in (mass, *velocity, *hats[0], *hats[1], *hats[2]):
        cx.release(tile)


def execute_ops(slots, ops):
    for instruction in ops:
        op, dst, src, _ = instruction
        if op == 'sum_particles':
            nisa.tensor_reduce(dst=_conv._view(slots, dst), data=_conv._view(slots, src), axis=(2, 3),
                               op=nl.add, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def build(m, G=1):
    axes = m.axes()
    nodes = prod(axis[0] for axis in axes)
    cx = _conv.Context(G)
    for name, width in zip(BINDING.reads, (3, 1, 3, 1), strict=True):
        cx.fields[name] = cx.temp(m.nparticle, width, nl.int32 if name == 'valid' else nl.float32)
    cx.fields['grid_mass'] = cx.temp(nodes, 1)
    cx.fields['grid_momentum'] = cx.temp(nodes, 3)
    emit(cx, m, axes)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += 6

    @nki.jit
    def kernel(position, mass, velocity, valid):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((position, mass, velocity, valid)):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        grid_mass = nl.ndarray(shapes[4], nl.float32, buffer=nl.shared_hbm)
        grid_momentum = nl.ndarray(shapes[5], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=grid_mass, src=slots[4])
        nisa.dma_copy(dst=grid_momentum, src=slots[5])
        return grid_mass, grid_momentum

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:4], (np.float32, np.float32, np.float32, np.int32))


def run(position, mass, velocity, valid, origin, spacing, grid_shape):
    """Simulate the particle-to-grid transfer from raw float32 particles, including empty sets."""
    if any(field.dtype != np.float32 for field in (position, mass, velocity)) or valid.dtype != np.bool_:
        raise TypeError('expected float32 particles and boolean valid')
    if (mass.ndim != 2 or valid.shape != mass.shape or position.shape != (*mass.shape, 3)
            or velocity.shape != position.shape):
        raise ValueError('inconsistent particle shapes')
    nenv, count = mass.shape
    if not count:
        mass = np.zeros((nenv, 1), np.float32)
        position = velocity = np.zeros((nenv, 1, 3), np.float32)
        valid = np.zeros((nenv, 1), bool)
    program = build(Grid(mass.shape[1], origin, spacing, grid_shape))
    shape = (nenv, *grid_shape)
    data = ParticleData(nenv, np.float32, position, mass, velocity, valid,
                        np.empty(shape, np.float32), np.empty((*shape, 3), np.float32))
    result = program.simulate(data)
    return result.grid_mass, result.grid_momentum
