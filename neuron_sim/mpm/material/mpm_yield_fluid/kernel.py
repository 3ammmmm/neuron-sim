"""Regularized Bingham stress, nodal force and heat in one MPM launch."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.mpm.core.mpm_grid_to_particle import kernel as mpm_grid_to_particle
from neuron_sim.mpm.material.mpm_stress_scatter import kernel as mpm_stress_scatter
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding('mpm_yield_fluid',
                  ('grid_velocity', 'node_index', 'weight_gradient', 'volume', 'yield_stress',
                   'plastic_viscosity', 'regularization', 'heat_capacity', 'temperature', 'dt',
                   'particle_valid', 'neighbor_valid'),
                  ('velocity_gradient', 'deviatoric_rate', 'shear_rate', 'effective_viscosity', 'stress',
                   'dissipation_power', 'dissipated_work', 'grid_force', 'particle_heat', 'temperature'))


def _gradient(cx):
    fields = cx.fields
    grid, index = fields['grid_velocity'], fields['node_index']
    count, width = index.shape
    nodes = grid.shape[0]
    supported = cx.temp(count, 1, nl.int32)
    safe = cx.temp(count, width, nl.int32)
    cx.issue('fill', supported, supported, 0)
    cx.issue('fill', safe, safe, nodes)
    directions = []
    for slot in range(width):
        enabled = cx.temp(count, 1, nl.int32)
        cx.issue('fill', enabled, enabled, 0)
        cx.issue('copy_if', enabled, fields['neighbor_valid'].cols(slot), fields['particle_valid'])
        direction = mpm_stress_scatter._masked_columns(cx, fields['weight_gradient'].cols(3 * slot, 3), enabled)
        magnitude = cx.binary('mask_bits', direction, 0x7fffffff)
        for axis in range(3):
            cx.issue('copy_if', safe.cols(slot), index.cols(slot), magnitude.cols(axis))
            cx.issue('copy_if', supported, enabled, magnitude.cols(axis))
        cx.release(magnitude)
        cx.release(enabled)
        directions.append(direction)

    flow = fields['velocity_gradient']
    table = cx.temp(nodes + 1, 1)
    values = cx.temp(count, width)
    cx.issue('fill', table.rows(nodes, 1), table.rows(nodes, 1), 0.)
    cx.issue('fill', flow, flow, 0.)
    for row in range(3):
        cx.issue('copy', table.rows(0, nodes), grid.cols(row))
        cx.ops.append(('gather', values.ref(), table.ref(), safe.ref()))
        cx.instructions['GpSimd'] += cx.G
        for slot, direction in enumerate(directions):
            for col in range(3):
                term = cx.binary('mul', values.cols(slot), direction.cols(col))
                target = flow.cols(3 * row + col)
                cx.issue('add', target, target, term)
                cx.release(term)
    cx.release(table)
    cx.release(values)
    return supported, safe, directions


def _response(cx, supported):
    fields = cx.fields
    flow, rate, shear, viscosity, stress = (fields[name] for name in BINDING.writes[:5])
    transpose = _math.emit_mat_t(cx, flow)
    cx.issue('add', rate, flow, transpose)
    cx.release(transpose)
    cx.issue('scale', rate, rate, .5)
    xy = cx.binary('sub', flow.cols(0), flow.cols(4))
    yz = cx.binary('sub', flow.cols(4), flow.cols(8))
    zx = cx.binary('sub', flow.cols(8), flow.cols(0))
    for col, forward, backward in ((0, xy, zx), (4, yz, xy), (8, zx, yz)):
        diagonal = rate.cols(col)
        cx.issue('sub', diagonal, forward, backward)
        cx.issue('scale', diagonal, diagonal, 1 / 3)
    for difference in (xy, yz, zx):
        cx.release(difference)
    squares = cx.binary('mul', rate, rate)
    cx.issue('sum_cols', shear, squares)
    cx.release(squares)
    cx.issue('scale', shear, shear, 2.)
    nonzero = cx.binary('mask_bits', shear, 0x7fffffff)
    safe = cx.select(nonzero, shear, 1.)
    inverse = emit_rsqrt(cx, safe)
    cx.issue('mul', shear, shear, inverse)
    for tile in (nonzero, safe, inverse):
        cx.release(tile)

    epsilon = cx.select(supported, fields['regularization'], 1.)
    threshold = cx.select(supported, fields['yield_stress'], 0.)
    plastic = cx.select(supported, fields['plastic_viscosity'], 0.)
    larger = cx.binary('greater', shear, epsilon)
    scale = cx.select(larger, shear, epsilon)
    small = cx.select(larger, epsilon, shear)
    ratio = emit_div(cx, small, scale)
    cx.issue('mul', ratio, ratio, ratio)
    cx.issue('offset', ratio, ratio, 1.)
    factor = emit_rsqrt(cx, ratio)
    scaled = emit_div(cx, threshold, scale)
    cx.issue('mul', viscosity, scaled, factor)
    cx.issue('add', viscosity, viscosity, plastic)
    for tile in (epsilon, threshold, plastic, larger, scale, small, ratio, factor, scaled):
        cx.release(tile)
    twice = cx.binary('scale', viscosity, 2.)
    for col in range(9):
        cx.issue('mul', stress.cols(col), rate.cols(col), twice)
    cx.release(twice)


def _heat(cx, supported, volume):
    fields = cx.fields
    power, work, heat = fields['dissipation_power'], fields['dissipated_work'], fields['particle_heat']
    terms = cx.binary('mul', fields['stress'], fields['deviatoric_rate'])
    cx.issue('sum_cols', power, terms)
    cx.release(terms)
    cx.issue('mul', power, power, volume)
    cx.issue('mul_rows', work, power, fields['dt'])
    capacity = cx.select(supported, fields['heat_capacity'], 0.)
    positive = cx.binary('mask_bits', capacity, 0x7fffffff)
    cx.issue('fill', heat, heat, 0.)
    cx.issue('copy_if', heat, work, positive)
    safe = cx.select(positive, capacity, 1.)
    delta = emit_div(cx, heat, safe)
    updated = cx.binary('add', fields['temperature'], delta)
    changed = cx.binary('mask_bits', heat, 0x7fffffff)
    cx.issue('copy_if', fields['temperature'], updated, changed)
    for tile in (capacity, positive, safe, delta, updated, changed):
        cx.release(tile)


def _scatter(cx, safe, directions, volume):
    grid = cx.fields['grid_force']
    components = [cx.temp(*safe.shape) for axis in range(3)]
    cx.issue('neg', volume, volume)
    for slot, direction in enumerate(directions):
        traction = _math.emit_mat_vec(cx, cx.fields['stress'], direction)
        for axis, component in enumerate(components):
            cx.issue('mul', component.cols(slot), traction.cols(axis), volume)
        cx.release(traction)
        cx.release(direction)
    other = cx.temp(*safe.shape, nl.int32)
    zeros = cx.temp(*safe.shape)
    cx.issue('fill', zeros, zeros, 0.)
    for node in range(grid.shape[0]):
        cx.ops.append(('xor_node', other.ref(), safe.ref(), node))
        cx.instructions['Vector'] += 1
        for axis, component in enumerate(components):
            selected = cx.select(other, zeros, component)
            target = grid.rows(node, 1).cols(axis)
            cx.ops.append(('sum_slots', target.ref(), selected.ref(), None))
            cx.instructions['Vector'] += 1
            cx.release(selected)
    for tile in (other, zeros, *components):
        cx.release(tile)


def emit(cx):
    supported, safe, directions = _gradient(cx)
    volume = cx.select(supported, cx.fields['volume'], 0.)
    _response(cx, supported)
    _heat(cx, supported, volume)
    _scatter(cx, safe, directions, volume)
    for tile in (supported, safe, volume):
        cx.release(tile)


def build(m=None, G=1, *, nnode=None, nparticle=None, nneighbor=None):
    """Bind physical capacities. Active indices must be local, epsilon positive and capacity nonnegative."""
    if m is not None and nnode is None:
        nnode, nparticle, nneighbor = m.nnode, m.nparticle, m.nneighbor
    sizes = nnode, nparticle, nneighbor
    if any(type(size) is not int or size < 1 for size in sizes):
        raise ValueError('expected positive grid, particle and stencil capacities')
    if hasattr(m, 'cache'):
        return m.cache((__name__, G, *sizes), lambda: build(G=G, nnode=nnode, nparticle=nparticle, nneighbor=nneighbor))
    cx = _conv.Context(G)
    scalar, matrix, stencil, grid = (nparticle, 1), (nparticle, 9), (nparticle, nneighbor), (nnode, 3)
    inputs = (grid, stencil, (nparticle, 3 * nneighbor), *(scalar,) * 6, (1, 1), scalar, stencil)
    outputs = (matrix, matrix, scalar, scalar, matrix, scalar, scalar, grid, scalar)
    types = tuple(np.int32 if name in ('node_index', 'particle_valid', 'neighbor_valid') else np.float32
                  for name in BINDING.reads)
    for name, tail, dtype in zip(BINDING.reads, inputs, types, strict=True):
        cx.fields[name] = cx.temp(*tail, nl.int32 if dtype == np.int32 else nl.float32)
    for name, tail in zip(BINDING.writes[:-1], outputs, strict=True):
        cx.fields[name] = cx.temp(*tail)
    emit(cx)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    destinations = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(inputs) + len(destinations)

    @nki.jit
    def kernel(grid_velocity, node_index, weight_gradient, volume, yield_stress, plastic_viscosity,
               regularization, heat_capacity, temperature, dt, particle_valid, neighbor_valid):
        sources = (grid_velocity, node_index, weight_gradient, volume, yield_stress, plastic_viscosity,
                   regularization, heat_capacity, temperature, dt, particle_valid, neighbor_valid)
        slots = [nl.ndarray(shape, dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, source in enumerate(sources):
            nisa.dma_copy(dst=slots[num], src=source)
        for instruction in ops:
            if instruction[0] == 'gather':
                mpm_grid_to_particle.execute_ops(slots, (instruction,))
            else:
                mpm_stress_scatter.execute_ops(slots, (instruction,))
        results = []
        for slot in destinations:
            result = nl.ndarray(shapes[slot], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[slot])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], types, input_names=BINDING.reads)
