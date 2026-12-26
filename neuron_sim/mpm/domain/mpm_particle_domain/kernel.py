"""Finite particle boxes: cell integration, dense transfers and stable device compaction."""

from itertools import product
from math import prod
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives import prim_recip
from neuron_sim.mpm.core.mpm_particle_to_grid import Grid
from neuron_sim.types import Binding


class Transfer(NamedTuple):
    node_index: np.ndarray
    neighbor_valid: np.ndarray
    weight: np.ndarray
    weight_gradient: np.ndarray
    grid_mass: np.ndarray
    grid_momentum: np.ndarray
    grid_force: np.ndarray
    particle_velocity_new: np.ndarray
    velocity_gradient: np.ndarray


BINDING = Binding('mpm_particle_domain', ('position', 'half_width', 'mass', 'velocity', 'volume', 'stress',
                                          'valid', 'grid_velocity'), Transfer._fields)


def _release(cx, *tiles):
    for tile in tiles:
        cx.release(tile)


def _axis(cx, axis, spec, active):
    count, start, step, _ = spec
    center = cx.select(active, cx.fields['position'].cols(axis), start)
    radius = cx.select(active, cx.fields['half_width'].cols(axis), 0.)
    cx.issue('offset', center, center, -start)
    cx.issue('scale', center, center, -1. / step)
    cx.issue('scale', radius, radius, 1. / step)
    negative = cx.binary('neg', radius)
    point = cx.binary('le', radius, 0.)
    total = cx.binary('fill', radius, 0.)
    cells = []
    for cell in range(count - 1):
        left = cx.binary('offset', center, float(cell))
        right = cx.binary('offset', center, float(cell + 1))
        above = cx.binary('greater', left, negative)
        below = cx.binary('greater', radius, right)
        lower = cx.select(above, left, negative)
        upper = cx.select(below, right, radius)
        midpoint = cx.binary('add', lower, upper)
        cx.issue('scale', midpoint, midpoint, .5)
        length = cx.binary('sub', upper, lower)
        positive = cx.binary('ge', length, 0.)
        cx.issue('mul', length, length, positive)
        before = cx.binary('le', left, 0.)
        after = cx.binary('ge', right, 0.)
        cx.issue('mul', before, before, after)
        cx.issue('copy_if', length, before, point)
        cx.issue('add', total, total, length)
        cx.issue('sub', right, right, midpoint)
        cx.issue('sub', left, midpoint, left)
        cells.append((length, right, left))
        _release(cx, above, below, lower, upper, midpoint, positive, before, after)
    zero = cx.binary('fill', total, 0.)
    support = cx.binary('greater', total, zero)
    cx.issue('mul', support, support, active)
    inverse = prim_recip.emit_recip_or(cx, total, support, 0., seed=lambda ctx, tile: ctx.binary('recip_exact', tile),
                                      steps=0)
    _release(cx, center, radius, negative, point, total, zero, support)
    weights = []
    slopes = []
    for length, low, high in cells:
        cx.issue('mul', length, length, inverse)
        cx.issue('mul', low, low, length)
        cx.issue('mul', high, high, length)
        if weights:
            cx.issue('add', weights[-1], weights[-1], low)
            cx.issue('sub', slopes[-1], slopes[-1], length)
            cx.release(low)
        else:
            weights.append(low)
            slopes.append(cx.binary('neg', length))
        weights.append(high)
        slopes.append(length)
    for slope in slopes:
        cx.issue('scale', slope, slope, 1. / step)
    cx.release(inverse)
    return weights, slopes


def _vector(cx, op, dst, source, operand=None):
    cx.ops.append((op, dst.ref(), source.ref(), operand.ref() if operand else None))
    cx.instructions['Vector'] += 1


def _transfer(cx, weight, gradients, live):
    fields = cx.fields
    amount = cx.temp(*weight.shape)
    scratch = cx.temp(*weight.shape)
    traction = cx.temp(*weight.shape)
    mass = cx.select(live, fields['mass'], 0.)
    volume = cx.select(live, fields['volume'], 0.)
    cx.issue('neg', volume, volume)
    _vector(cx, 'particle', amount, weight, mass)
    _vector(cx, 'scatter', fields['grid_mass'], amount)
    for component in range(3):
        speed = cx.select(live, fields['velocity'].cols(component), 0.)
        _vector(cx, 'particle', scratch, amount, speed)
        _vector(cx, 'scatter', fields['grid_momentum'].cols(component), scratch)
        cx.release(speed)
        for axis, gradient in enumerate(gradients):
            stress = cx.select(live, fields['stress'].cols(3 * component + axis), 0.)
            _vector(cx, 'particle', scratch if axis else traction, gradient, stress)
            if axis:
                cx.issue('add', traction, traction, scratch)
            cx.release(stress)
        _vector(cx, 'particle', scratch, traction, volume)
        _vector(cx, 'scatter', fields['grid_force'].cols(component), scratch)
        for index, coefficient in enumerate((weight, *gradients)):
            _vector(cx, 'sample', scratch, coefficient, fields['grid_velocity'].cols(component))
            target = (fields['velocity_gradient'].cols(3 * component + index - 1) if index else
                      fields['particle_velocity_new'].cols(component))
            cx.issue('sum_cols', target, scratch)
    _release(cx, amount, scratch, traction, mass, volume)


def _compact(cx, weight, gradients, indices):
    fields = cx.fields
    particles, nodes = weight.shape
    strength = cx.binary('abs', weight)
    for gradient in gradients:
        magnitude = cx.binary('abs', gradient)
        cx.issue('add', strength, strength, magnitude)
        cx.release(magnitude)
    missing = cx.binary('le', strength, 0.)
    keep = cx.binary('fill', strength, 1.)
    cx.issue('sub', keep, keep, missing)
    _release(cx, strength, missing)
    rank = cx.temp(particles, nodes)
    cx.issue('copy', rank.cols(0), keep.cols(0))
    for node in range(1, nodes):
        cx.issue('add', rank.cols(node), rank.cols(node - 1), keep.cols(node))
    live = cx.binary('ge', rank.cols(nodes - 1), 1.)
    cx.issue('mul', rank, rank, keep)
    cx.release(keep)
    scratch = cx.temp(particles, nodes)
    number = cx.temp(particles, 1)
    for slot in range(nodes):
        match = cx.binary('offset', rank, -float(slot + 1))
        cx.issue('abs', match, match)
        cx.issue('le', match, match, 0.)
        cx.issue('sum_cols', number, match)
        cx.issue('copy', fields['neighbor_valid'].cols(slot), number)
        for index, source in enumerate((indices, weight, *gradients)):
            cx.issue('mul', scratch, source, match)
            if index == 0:
                cx.issue('sum_cols', number, scratch)
                cx.issue('offset', number, number, -1.)
                cx.issue('copy', fields['node_index'].cols(slot), number)
            elif index == 1:
                cx.issue('sum_cols', fields['weight'].cols(slot), scratch)
            else:
                cx.issue('sum_cols', fields['weight_gradient'].cols(3 * slot + index - 2), scratch)
        cx.release(match)
    _release(cx, rank, scratch, number)
    return live


def emit(cx, model, constants):
    active = cx.binary('copy', cx.fields['valid'])
    zero = cx.binary('fill', active, 0.)
    positive = cx.binary('greater', cx.fields['mass'], zero)
    cx.issue('mul', active, active, positive)
    _release(cx, zero, positive)
    axes = [_axis(cx, axis, spec, active) for axis, spec in enumerate(constants)]
    cx.release(active)
    shape = (int(model.nparticle), prod(spec[0] for spec in constants))
    weight, *gradients = [cx.temp(*shape) for _ in range(4)]
    indices = cx.temp(*shape)
    for node, coords in enumerate(product(*(range(spec[0]) for spec in constants))):
        cx.issue('fill', indices.cols(node), indices.cols(node), float(node + 1))
        for derivative, target in enumerate((weight, *gradients), -1):
            factors = [axes[axis][int(axis == derivative)][coord] for axis, coord in enumerate(coords)]
            column = target.cols(node)
            cx.issue('mul', column, factors[0], factors[1])
            cx.issue('mul', column, column, factors[2])
    for weights, slopes in axes:
        _release(cx, *weights, *slopes)
    live = _compact(cx, weight, gradients, indices)
    cx.release(indices)
    _transfer(cx, weight, gradients, live)
    _release(cx, live, weight, *gradients)


def execute_ops(slots, ops):
    for instruction in ops:
        op, dest, source, operand = instruction
        if op == 'scatter':
            nisa.tensor_reduce(dst=_conv._view(slots, dest), data=_conv._view(slots, source).permute((0, 1, 3, 2)),
                               op=nl.add, axis=(3,), engine=nisa.vector_engine)
        elif op == 'particle' or op == 'sample':
            data = _conv._view(slots, source)
            factor = _conv._view(slots, operand)
            if op == 'sample':
                expanded = factor.permute((0, 1, 3, 2)).broadcast(2, data.shape[2])
            else:
                expanded = factor.broadcast(3, data.shape[3])
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=data, data2=expanded, op=nl.multiply,
                               engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def build(m, G=1):
    axes = m.axes()
    particles, nodes = int(m.nparticle), prod(spec[0] for spec in axes)
    if particles < 1 or nodes > np.iinfo(np.int32).max:
        raise ValueError('expected positive particle capacity and int32 grid indices')
    cx = _conv.Context(G)
    sizes = [(particles, width) for width in (3, 3, 1, 3, 1, 9, 1)] + [(nodes, 3)]
    sizes += [(particles, nodes)] * 3 + [(particles, 3 * nodes), (nodes, 1), (nodes, 3), (nodes, 3),
                                         (particles, 3), (particles, 9)]
    for name, size in zip(BINDING.reads + BINDING.writes, sizes, strict=True):
        dtype = nl.int32 if name in ('valid', 'node_index', 'neighbor_valid') else nl.float32
        cx.fields[name] = cx.temp(*size, dtype)
    emit(cx, m, axes)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(sizes)

    @nki.jit
    def kernel(position, half_width, mass, velocity, volume, stress, valid, grid_velocity):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((position, half_width, mass, velocity, volume, stress, valid, grid_velocity)):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        outputs = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm) for index in range(8, 17)]
        for index, target in enumerate(outputs):
            nisa.dma_copy(dst=target, src=slots[index + 8])
        return tuple(outputs)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes, kernel,
                        shapes[:8], (np.float32,) * 6 + (np.int32, np.float32))


def unpack(batches, nenv, particles, nodes):
    """Remove environment padding and the common unused suffix of device-packed slots."""
    shapes = [(particles, nodes)] * 3 + [(particles, nodes, 3), (nodes,), (nodes, 3), (nodes, 3),
                                        (particles, 3), (particles, 3, 3)]
    fields = [np.concatenate(parts).reshape(-1, *shape)[:nenv]
              for parts, shape in zip(zip(*batches, strict=True), shapes, strict=True)]
    fields[1] = fields[1].astype(bool)
    width = fields[1].sum(axis=2).max(initial=0)
    return Transfer(*(field[:, :, :width] for field in fields[:4]), *fields[4:])


def run(position, half_width, mass, velocity, volume, stress, valid, origin, spacing, grid_shape, grid_velocity):
    inputs = (position, half_width, mass, velocity, volume, stress, valid, grid_velocity)
    if valid.dtype != np.bool_ or any(field.dtype != np.float32 for field in (*inputs[:6], grid_velocity)):
        raise TypeError('expected float32 fields and boolean valid')
    if valid.ndim != 2 or mass.shape != valid.shape or volume.shape != valid.shape:
        raise ValueError('expected particle scalars on (env, particle)')
    if any(field.shape != (*valid.shape, 3) for field in (position, half_width, velocity)) or stress.shape != (
            *valid.shape, 3, 3):
        raise ValueError('inconsistent particle vectors or stresses')
    nenv, particles = valid.shape
    model = Grid(max(particles, 1), origin, spacing, grid_shape)
    nodes = prod(axis[0] for axis in model.axes())
    if grid_velocity.shape != (nenv, nodes, 3):
        raise ValueError('inconsistent grid velocity')
    active = valid & (mass > 0)
    widths = half_width[active]
    if not np.isfinite(position[active]).all() or not np.isfinite(widths).all() or (widths < 0).any():
        raise ValueError('expected finite centers and finite nonnegative half widths')
    if not nenv:
        slots = (0, particles, 0)
        return Transfer(np.empty(slots, np.int32), np.empty(slots, bool), np.empty(slots, np.float32),
                        np.empty((*slots, 3), np.float32), np.empty((0, nodes), np.float32), grid_velocity.copy(),
                        grid_velocity.copy(), velocity.copy(), stress.copy())
    if not particles:
        inputs = tuple(np.zeros((nenv, 1, *field.shape[2:]), field.dtype) for field in inputs[:-1]) + (grid_velocity,)
    program = build(model)
    data = SimpleNamespace(nenv=nenv, **dict(zip(program.reads, inputs, strict=True)))
    batches = [program.simulate_batch(*args) for args in program.batches(data)]
    result = unpack(batches, nenv, model.nparticle, nodes)
    return Transfer(*(field if 4 <= index <= 6 else field[:, :particles] for index, field in enumerate(result)))
