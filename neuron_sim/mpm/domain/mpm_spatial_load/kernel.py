"""Moving affine body fields and conservative MPM grid deposition."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

BINDING = Binding('mpm_spatial_load', (
    'position', 'mass', 'material', 'particle_valid', 'node_index', 'weight', 'neighbor_valid', 'momentum',
    'center', 'half_extent', 'region_velocity', 'acceleration', 'gradient', 'region_material', 'enabled', 'time', 'dt',
), ('particle_force', 'grid_force', 'impulse', 'updated', 'reaction'))
_INTEGER = {'material', 'particle_valid', 'node_index', 'neighbor_valid', 'region_material', 'enabled'}


def _issue(cx, op, dst, left, right=None):
    cx.ops.append((op, dst.ref(), left.ref(), right.ref() if isinstance(right, _conv.Tile) else right))
    cx.instructions['Vector'] += 1


def _positive(cx, source):
    mask = cx.temp(*source.shape)
    _issue(cx, 'positive', mask, source)
    return mask


def _support(cx):
    fields = cx.fields
    weight = fields['weight']
    valid = _positive(cx, weight)
    cx.issue('mul', valid, valid, fields['neighbor_valid'])
    particles = _positive(cx, fields['mass'])
    cx.issue('mul', particles, particles, fields['particle_valid'])
    _issue(cx, 'product', valid, valid, particles)
    effective = cx.select(valid, weight, 0.)
    cx.release(valid)
    cx.issue('sum_cols', particles, effective)
    return effective, particles


def _sample(cx, region, supported):
    fields = cx.fields
    target = fields['region_material'].rows(region, 1)
    different = cx.temp(*supported.shape, nl.int32)
    _issue(cx, 'xor', different, fields['material'], target)
    specific = cx.temp(1, 1, nl.int32)
    _issue(cx, 'xor_value', specific, target, -1)
    match = cx.temp(*supported.shape)
    cx.issue('fill', match, match, 1.)
    zero = cx.temp(*supported.shape)
    cx.issue('fill', zero, zero, 0.)
    cx.issue('copy_if', match, zero, different)
    cx.release(different)
    cx.release(zero)
    active = cx.binary('copy', supported)
    cx.issue('mul', match, match, supported)
    _issue(cx, 'choose', active, match, specific)
    cx.release(specific)
    cx.release(match)
    _issue(cx, 'product', active, active, fields['enabled'].rows(region, 1))

    center = cx.temp(1, 3)
    _issue(cx, 'product', center, fields['region_velocity'].rows(region, 1), fields['time'])
    cx.issue('add', center, fields['center'].rows(region, 1), center)
    offset = cx.temp(*fields['position'].shape)
    _issue(cx, 'difference', offset, fields['position'], center)
    cx.release(center)
    inside = cx.binary('abs', offset)
    _issue(cx, 'within', inside, inside, fields['half_extent'].rows(region, 1))
    for axis in range(3):
        cx.issue('mul', active, active, inside.cols(axis))
    cx.release(inside)
    return active, offset


def _loads(cx, support):
    fields = cx.fields
    force = fields['particle_force']
    cx.issue('fill', force, force, 0.)
    supported = _positive(cx, support)
    factor = cx.temp(*support.shape)
    _issue(cx, 'product', factor, support, fields['dt'])
    cx.issue('neg', factor, factor)
    for region in range(fields['center'].shape[0]):
        active, offset = _sample(cx, region, supported)
        products = cx.temp(*offset.shape)
        value = cx.temp(*support.shape)
        for axis in range(3):
            row = fields['gradient'].rows(region, 1).cols(3 * axis, 3)
            _issue(cx, 'product', products, offset, row)
            cx.issue('sum_cols', value, products)
            _issue(cx, 'plus', value, value, fields['acceleration'].rows(region, 1).cols(axis))
            cx.issue('mul', value, value, fields['mass'])
            load = cx.select(active, value, 0.)
            cx.issue('add', force.cols(axis), force.cols(axis), load)
            cx.issue('mul', load, load, factor)
            _issue(cx, 'total', fields['reaction'].rows(region, 1).cols(axis), load)
            cx.release(load)
        for tile in (active, offset, products, value):
            cx.release(tile)
    cx.release(factor)
    cx.release(supported)


def emit(cx, model=None, constants=()):
    fields = cx.fields
    weights, support = _support(cx)
    _loads(cx, support)
    cx.release(support)
    grid = fields['grid_force']
    different = cx.temp(*weights.shape, nl.int32)
    deposited = cx.temp(*weights.shape)
    for node in range(grid.shape[0]):
        _issue(cx, 'xor_value', different, fields['node_index'], node)
        cx.issue('fill', deposited, deposited, 0.)
        selected = cx.select(different, deposited, weights)
        for axis in range(3):
            _issue(cx, 'product', deposited, selected, fields['particle_force'].cols(axis))
            _issue(cx, 'total', grid.rows(node, 1).cols(axis), deposited)
        cx.release(selected)
    for tile in (weights, different, deposited):
        cx.release(tile)
    impulse = fields['impulse']
    _issue(cx, 'product', impulse, grid, fields['dt'])
    updated = fields['updated']
    candidate = cx.binary('add', fields['momentum'], impulse)
    nonzero = cx.binary('mask_bits', impulse, 0x7fffffff)
    cx.issue('copy', updated, fields['momentum'])
    cx.issue('copy_if', updated, candidate, nonzero)
    cx.release(candidate)
    cx.release(nonzero)


def execute_ops(slots, ops):
    for instruction in ops:
        op, dest, left, right = instruction
        dst = _conv._view(slots, dest)
        src = _conv._view(slots, left)
        if op == 'total':
            nisa.tensor_reduce(dst=dst, data=src, axis=(2, 3), op=nl.add, engine=nisa.vector_engine)
        elif op == 'positive':
            nisa.tensor_scalar(dst=dst, data=src, op0=nl.greater, operand0=0., engine=nisa.vector_engine)
        elif op == 'xor_value':
            nisa.tensor_scalar(dst=dst, data=src, op0=nl.bitwise_xor, operand0=right, engine=nisa.vector_engine)
        elif op in ('product', 'plus', 'difference', 'within', 'xor', 'choose'):
            rhs = _conv._view(slots, right)
            if rhs.shape[2] != dst.shape[2]:
                rhs = rhs.broadcast(2, dst.shape[2])
            if rhs.shape[3] != dst.shape[3]:
                rhs = rhs.broadcast(3, dst.shape[3])
            if op == 'choose':
                nisa.tensor_copy_predicated(dst=dst, src=src, predicate=rhs.view(nl.uint32))
            else:
                func = (nl.multiply if op == 'product' else nl.add if op == 'plus' else nl.subtract
                        if op == 'difference' else nl.less_equal if op == 'within' else nl.bitwise_xor)
                nisa.tensor_tensor(dst=dst, data1=src, data2=rhs, op=func, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def build(m=None, G=1, *, nparticle, nneighbor, nnode, nregion):
    """Specialize dimensions only; active node and material IDs must be valid int32."""
    sizes = (nparticle, nneighbor, nnode, nregion)
    if any(type(size) is not int or size < 1 for size in sizes):
        raise ValueError('expected positive particle, neighbor, node and region counts')
    if m is not None:
        return m.cache((__name__, G, *sizes), lambda: build(G=G, nparticle=nparticle, nneighbor=nneighbor,
                                                            nnode=nnode, nregion=nregion))
    cx = _conv.Context(G)
    particle, stencil, grid, region = (nparticle, 1), (nparticle, nneighbor), (nnode, 3), (nregion, 3)
    specs = ((nparticle, 3), particle, particle, particle, stencil, stencil, stencil, grid,
             region, region, region, region, (nregion, 9), (nregion, 1), (nregion, 1), (1, 1), (1, 1),
             (nparticle, 3), grid, grid, grid, region)
    for name, shape in zip(BINDING.reads + BINDING.writes, specs, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if name in _INTEGER else nl.float32)
    emit(cx)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    start = len(BINDING.reads)
    cx.instructions['DMA'] += len(specs)

    @nki.jit
    def kernel(position, mass, material, particle_valid, node_index, weight, neighbor_valid, momentum,
               center, half_extent, region_velocity, acceleration, gradient, region_material, enabled, time, dt):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((position, mass, material, particle_valid, node_index, weight, neighbor_valid,
                                        momentum, center, half_extent, region_velocity, acceleration, gradient,
                                        region_material, enabled, time, dt)):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        outputs = []
        for index in range(start, start + 5):
            result = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            outputs.append(result)
        return tuple(outputs)

    dtypes = tuple(np.int32 if name in _INTEGER else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:start], dtypes)
