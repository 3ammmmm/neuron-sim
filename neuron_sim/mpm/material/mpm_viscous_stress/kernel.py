"""Runtime Newtonian MPM stencil with node-owned force reductions."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.mpm.core.mpm_grid_to_particle import kernel as mpm_grid_to_particle
from neuron_sim.types import Binding

BINDING = Binding('mpm_viscous_stress',
                  ('grid_velocity', 'node_index', 'weight_gradient', 'volume', 'shear_viscosity',
                   'bulk_viscosity', 'particle_valid', 'neighbor_valid'),
                  ('velocity_gradient', 'deviatoric_rate', 'divergence', 'stress', 'dissipation', 'grid_force'))


def _vector(cx, op, dest, source, operand):
    cx.ops.append((op, dest.ref(), source.ref(), operand.ref() if isinstance(operand, _conv.Tile) else operand))
    cx.instructions['Vector'] += 1


def _stencil(cx, nodes):
    index, gradient, particles, neighbors = (cx.fields[name] for name in
                                             ('node_index', 'weight_gradient', 'particle_valid', 'neighbor_valid'))
    valid = cx.temp(*index.shape, nl.int32)
    cx.issue('fill', valid, valid, 0)
    _vector(cx, 'particle_mask', valid, neighbors, particles)
    safe = cx.temp(*index.shape, nl.int32)
    cx.issue('fill', safe, safe, nodes)
    slopes = []
    for axis in range(3):
        raw = cx.temp(*index.shape)
        _vector(cx, 'component', raw, gradient, axis)
        slope = cx.select(valid, raw, 0.)
        cx.release(raw)
        magnitude = cx.binary('mask_bits', slope, 0x7fffffff)
        cx.issue('copy_if', safe, index, magnitude)
        cx.release(magnitude)
        slopes.append(slope)
    cx.release(valid)
    active = cx.binary('lt', safe, nodes)
    support = cx.temp(*particles.shape)
    cx.issue('sum_cols', support, active)
    cx.release(active)
    return safe, slopes, support


def _gather(cx, grid, safe, slopes, flow):
    nodes = grid.shape[0]
    table = cx.temp(nodes + 1, 1)
    cx.issue('fill', table.rows(nodes, 1), table.rows(nodes, 1), 0.)
    velocity = cx.temp(*safe.shape)
    cx.issue('fill', flow, flow, 0.)
    for row in range(3):
        cx.issue('copy', table.rows(0, nodes), grid.cols(row))
        cx.ops.append(('gather', velocity.ref(), table.ref(), safe.ref()))
        cx.instructions['GpSimd'] += cx.G
        for col, slope in enumerate(slopes):
            terms = cx.binary('mul', velocity, slope)
            entry = flow.cols(3 * row + col)
            for slot in range(safe.shape[1]):
                cx.issue('add', entry, entry, terms.cols(slot))
            cx.release(terms)
    cx.release(velocity)
    cx.release(table)


def _constitutive(cx, support):
    flow, rate, trace, stress, power = (cx.fields[name] for name in BINDING.writes[:5])
    volume, shear, bulk = (cx.select(support, cx.fields[name], 0.) for name in BINDING.reads[3:6])
    cx.release(support)
    cx.issue('add', trace, flow.cols(0), flow.cols(4))
    cx.issue('add', trace, trace, flow.cols(8))
    mean = cx.binary('scale', trace, 1. / 3.)
    cx.issue('scale', shear, shear, 2.)
    pressure = cx.binary('mul', bulk, trace)
    for row in range(3):
        for col in range(row, 3):
            pos, transposed = 3 * row + col, 3 * col + row
            strain, sigma = rate.cols(pos), stress.cols(pos)
            if row == col:
                cx.issue('sub', strain, flow.cols(pos), mean)
            else:
                cx.issue('add', strain, flow.cols(pos), flow.cols(transposed))
                cx.issue('scale', strain, strain, .5)
                cx.issue('copy', rate.cols(transposed), strain)
            cx.issue('mul', sigma, strain, shear)
            if row == col:
                cx.issue('add', sigma, sigma, pressure)
            else:
                cx.issue('copy', stress.cols(transposed), sigma)
    squares = cx.binary('mul', rate, rate)
    cx.issue('sum_cols', power, squares)
    cx.issue('mul', power, power, shear)
    cx.issue('mul', pressure, trace, trace)
    cx.issue('mul', pressure, pressure, bulk)
    cx.issue('add', power, power, pressure)
    cx.issue('mul', power, power, volume)
    for tile in (squares, mean, shear, bulk, pressure):
        cx.release(tile)
    return volume


def emit(cx):
    grid, stress, force = (cx.fields[name] for name in ('grid_velocity', 'stress', 'grid_force'))
    nodes = grid.shape[0]
    safe, slopes, support = _stencil(cx, nodes)
    _gather(cx, grid, safe, slopes, cx.fields['velocity_gradient'])
    volume = _constitutive(cx, support)
    cx.issue('scale', volume, volume, -1.)
    contributions = []
    for row in range(3):
        traction = cx.temp(*safe.shape)
        _vector(cx, 'product', traction, slopes[0], stress.cols(3 * row))
        for col in (1, 2):
            term = cx.temp(*safe.shape)
            _vector(cx, 'product', term, slopes[col], stress.cols(3 * row + col))
            cx.issue('add', traction, traction, term)
            cx.release(term)
        _vector(cx, 'product', traction, traction, volume)
        contributions.append(traction)
    for tile in (*slopes, volume):
        cx.release(tile)
    owner = cx.temp(*safe.shape)
    for node in range(nodes):
        _vector(cx, 'owner', owner, safe, node)
        for axis, terms in enumerate(contributions):
            local = cx.select(owner, terms, 0.)
            _vector(cx, 'total', force.rows(node, 1).cols(axis), local, None)
            cx.release(local)
    for tile in (owner, safe, *contributions):
        cx.release(tile)


def execute_ops(slots, ops):
    for instruction in ops:
        op, dest, source, operand = instruction
        dst, src = _conv._view(slots, dest), _conv._view(slots, source)
        if op == 'component':
            nisa.tensor_copy(dst=dst, src=src[:, :, :, operand::3], engine=nisa.vector_engine)
        elif op == 'particle_mask':
            mask = _conv._view(slots, operand).view(nl.uint32).broadcast(3, dst.shape[3])
            nisa.tensor_copy_predicated(dst=dst, src=src, predicate=mask)
        elif op == 'product':
            factor = _conv._view(slots, operand).broadcast(3, dst.shape[3])
            nisa.tensor_tensor(dst=dst, data1=src, data2=factor, op=nl.multiply, engine=nisa.vector_engine)
        elif op == 'owner':
            nisa.tensor_scalar(dst=dst, data=src, op0=nl.equal, operand0=operand, engine=nisa.vector_engine)
        elif op == 'total':
            nisa.tensor_reduce(dst=dst, data=src, axis=(2, 3), op=nl.add, engine=nisa.vector_engine)
        else:
            mpm_grid_to_particle.execute_ops(slots, (instruction,))


def build(m=None, G=1, *, nnode, nparticle, nneighbor):
    """Bind positive extents; supply valid active indices and per-particle material fields."""
    sizes = nnode, nparticle, nneighbor
    if any(type(size) is not int or size < 1 for size in sizes):
        raise ValueError('expected positive node, particle and neighbor counts')
    if m is not None:
        return m.cache((__name__, G, *sizes), lambda: build(G=G, nnode=nnode, nparticle=nparticle, nneighbor=nneighbor))
    cx = _conv.Context(G)
    grid, stencil, scalar, matrix = (nnode, 3), (nparticle, nneighbor), (nparticle, 1), (nparticle, 9)
    tails = (grid, stencil, (nparticle, 3 * nneighbor), scalar, scalar, scalar, scalar, stencil,
             matrix, matrix, scalar, matrix, scalar, grid)
    for name, tail in zip(BINDING.reads + BINDING.writes, tails, strict=True):
        integer = name in ('node_index', 'particle_valid', 'neighbor_valid')
        cx.fields[name] = cx.temp(*tail, dtype=nl.int32 if integer else nl.float32)
    emit(cx)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    results = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(tails)

    @nki.jit
    def kernel(grid_velocity, node_index, weight_gradient, volume, shear_viscosity, bulk_viscosity,
               particle_valid, neighbor_valid):
        sources = (grid_velocity, node_index, weight_gradient, volume, shear_viscosity, bulk_viscosity,
                   particle_valid, neighbor_valid)
        slots = [nl.ndarray(shape, dtype=types[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, src in enumerate(sources):
            nisa.dma_copy(dst=slots[num], src=src)
        execute_ops(slots, ops)
        outputs = []
        for num in results:
            out = nl.ndarray(shapes[num], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[num])
            outputs.append(out)
        return tuple(outputs)

    dtypes = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in types[:8])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:8], dtypes)
