"""Spatial MPM fluid update with runtime stencils and node-owned forces."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.mpm.core.mpm_grid_to_particle import kernel as mpm_grid_to_particle
from neuron_sim.sph.core import sph_force_accumulate
from neuron_sim.types import Binding

BINDING = Binding('mpm_fluid_stress',
                  ('mass', 'reference_volume', 'volume_ratio', 'grid_velocity', 'node_index', 'weight_gradient',
                   'dt', 'bulk_modulus', 'viscosity', 'particle_valid', 'neighbor_valid'),
                  ('velocity_gradient', 'updated_volume_ratio', 'volume', 'pressure', 'stress', 'force', 'abnormal'))


def _check(cx, valid, value, positive=None):
    exponent = cx.binary('mask_bits', value, 0x7f800000)
    mask = cx.binary('le', exponent, 2.**127)
    cx.release(exponent)
    if positive is not None:
        sign = cx.binary('le' if positive else 'lt', value, 0.)
        cx.issue('sub', mask, mask, sign)
        cx.issue('ge', mask, mask, 1.)
        cx.release(sign)
    cx.issue('mul_rows' if value.shape != valid.shape else 'mul', valid, valid, mask)
    cx.release(mask)


def _flow(cx, valid, flow):
    grid, index, gradient, neighbors = (cx.fields[name] for name in
                                       ('grid_velocity', 'node_index', 'weight_gradient', 'neighbor_valid'))
    count, width = index.shape
    nodes = grid.shape[0]
    keys = cx.temp(count, width, nl.int32)
    cx.issue('fill', keys, keys, nodes)
    enabled = cx.temp(count, width)
    cx.issue('fill', enabled, enabled, 0.)
    for slot in range(width):
        cx.issue('copy_if', enabled.cols(slot), valid, neighbors.cols(slot))
    gradients = []
    for axis in range(3):
        component = cx.temp(count, width)
        cx.issue('fill', component, component, 0.)
        for slot in range(width):
            cx.issue('copy_if', component.cols(slot), gradient.cols(3 * slot + axis), enabled.cols(slot))
        magnitude = cx.binary('mask_bits', component, 0x7fffffff)
        cx.issue('copy_if', keys, index, magnitude)
        cx.release(magnitude)
        gradients.append(component)
    cx.release(enabled)
    table = cx.temp(nodes + 1, 1)
    cx.issue('fill', table.rows(nodes, 1), table.rows(nodes, 1), 0.)
    values = cx.temp(count, width)
    terms = cx.temp(count, width)
    cx.issue('fill', flow, flow, 0.)
    for axis in range(3):
        cx.issue('copy', table.rows(0, nodes), grid.cols(axis))
        cx.ops.append(('gather', values.ref(), table.ref(), keys.ref()))
        cx.instructions['GpSimd'] += cx.G
        for column, component in enumerate(gradients):
            cx.issue('mul', terms, values, component)
            entry = flow.cols(3 * axis + column)
            for slot in range(width):
                cx.issue('add', entry, entry, terms.cols(slot))
    for tile in (table, values, terms):
        cx.release(tile)
    return keys, gradients


def _scatter(cx, keys, gradients, stress, volume, force):
    count, width = keys.shape
    nodes = force.shape[0]
    ordinal = cx.temp(nodes, 1, nl.int32)
    owner = cx.temp(nodes, 1, nl.int32)
    term = cx.temp(nodes, 3)
    gradient = cx.temp(count, 3)
    negative_volume = cx.binary('neg', volume)
    cx.issue('fill', force, force, 0.)
    for node in range(nodes):
        row = ordinal.rows(node, 1)
        cx.issue('fill', row, row, node)
    contributions = []
    for slot in range(width):
        for axis, component in enumerate(gradients):
            cx.issue('copy', gradient.cols(axis), component.cols(slot))
        traction = _math.emit_mat_vec(cx, stress, gradient)
        for axis in range(3):
            entry = traction.cols(axis)
            cx.issue('mul', entry, negative_volume, entry)
        contributions.append(traction)
    cx.release(gradient)
    cx.release(negative_volume)
    for particle in range(count):
        for slot, source in enumerate(contributions):
            key = keys.rows(particle, 1).cols(slot)
            cx.ops.append(('sph_match', owner.ref(), ordinal.ref(), key.ref()))
            cx.issue('fill', term, term, 0.)
            cx.ops.append(('sph_select', term.ref(), source.rows(particle, 1).ref(), owner.ref()))
            cx.instructions['Vector'] += 2
            cx.issue('add', force, force, term)
    for tile in (ordinal, owner, term, *contributions):
        cx.release(tile)


def emit(cx):
    mass, initial, old, _, _, _, step, bulk, viscosity, particles, _ = (cx.fields[name] for name in BINDING.reads)
    flow, updated, volume, pressure, stress, force, abnormal = (cx.fields[name] for name in BINDING.writes)
    one = cx.temp(*mass.shape)
    cx.issue('fill', one, one, 1.)
    magnitude = cx.binary('mask_bits', mass, 0x7fffffff)
    nonzero = cx.select(magnitude, one, 0.)
    occupied = cx.select(particles, nonzero, 0.)
    cx.release(magnitude)
    cx.release(nonzero)
    valid = cx.binary('copy', occupied)
    for field in (mass, initial, old):
        _check(cx, valid, field, True)
    for field in (step, bulk, viscosity):
        _check(cx, valid, field, False)
    keys, gradients = _flow(cx, valid, flow)
    trace = cx.binary('add', flow.cols(0), flow.cols(4))
    cx.issue('add', trace, trace, flow.cols(8))
    cx.issue('mul_rows', trace, trace, step)
    cx.issue('offset', trace, trace, 1.)
    trial = cx.binary('mul', old, trace)
    cx.release(trace)
    cx.issue('mul', volume, initial, trial)
    cx.issue('sub', pressure, one, trial)
    cx.issue('mul', pressure, pressure, bulk)
    _check(cx, valid, trial, True)
    _check(cx, valid, volume, True)
    for axis in range(3):
        for column in range(axis, 3):
            direct, reverse = 3 * axis + column, 3 * column + axis
            entry = stress.cols(direct)
            cx.issue('add', entry, flow.cols(direct), flow.cols(reverse))
            cx.issue('mul', entry, entry, viscosity)
            if axis == column:
                cx.issue('sub', entry, entry, pressure)
            else:
                cx.issue('copy', stress.cols(reverse), entry)
            _check(cx, valid, entry)
    cx.issue('copy', updated, old)
    cx.issue('copy_if', updated, trial, valid)
    failed = cx.binary('sub', occupied, valid)
    cx.issue('copy', abnormal, failed)
    invalid = cx.binary('sub', one, valid)
    cx.issue('fill', one, one, 0.)
    for tile in (flow, stress, volume, pressure, *gradients):
        for column in range(tile.shape[1]):
            cx.issue('copy_if', tile.cols(column), one, invalid)
    for tile in (one, occupied, valid, trial, failed, invalid):
        cx.release(tile)
    _scatter(cx, keys, gradients, stress, volume, force)
    for tile in (keys, *gradients):
        cx.release(tile)


def execute_ops(slots, ops):
    for instruction in ops:
        if instruction[0] == 'gather':
            mpm_grid_to_particle.execute_ops(slots, (instruction,))
        else:
            sph_force_accumulate.execute_ops(slots, (instruction,))


def build(m=None, G=1, *, nnode, nparticle, nneighbor):
    """Use per-particle material fields, per-env dt and in-range participating indices."""
    sizes = (nnode, nparticle, nneighbor)
    if any(type(size) is not int or size < 1 for size in sizes):
        raise ValueError('expected positive node, particle and neighbor capacities')
    if m is not None:
        return m.cache((__name__, G, *sizes), lambda: build(G=G, nnode=nnode, nparticle=nparticle, nneighbor=nneighbor))
    cx = _conv.Context(G)
    scalar, grid, stencil = (nparticle, 1), (nnode, 3), (nparticle, nneighbor)
    tensor = (nparticle, 9)
    tails = (scalar, scalar, scalar, grid, stencil, (nparticle, 3 * nneighbor), (1, 1), scalar, scalar, scalar, stencil,
             tensor, scalar, scalar, scalar, tensor, grid, scalar)
    for name, tail in zip(BINDING.reads + BINDING.writes, tails, strict=True):
        integer = name in ('node_index', 'particle_valid', 'neighbor_valid', 'abnormal')
        cx.fields[name] = cx.temp(*tail, dtype=nl.int32 if integer else nl.float32)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    emit(cx)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(tails)

    @nki.jit
    def kernel(mass, reference_volume, volume_ratio, grid_velocity, node_index, weight_gradient,
               dt, bulk_modulus, viscosity, particle_valid, neighbor_valid):
        sources = (mass, reference_volume, volume_ratio, grid_velocity, node_index, weight_gradient,
                   dt, bulk_modulus, viscosity, particle_valid, neighbor_valid)
        slots = [nl.ndarray(shape, dtype=dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, source in enumerate(sources):
            nisa.dma_copy(dst=slots[num], src=source)
        execute_ops(slots, ops)
        results = []
        for num in outputs:
            result = nl.ndarray(shapes[num], dtype=dtypes[num], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[num])
            results.append(result)
        return tuple(results)

    inputs = len(BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:inputs], tuple(np.dtype(dtype).type for dtype in dtypes[:inputs]))
