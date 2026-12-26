"""Volumetric perfect plasticity and ordered scatter on runtime MPM stencils."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.sph.core import sph_force_accumulate
from neuron_sim.mpm.material.mpm_fluid_stress.kernel import _check
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding

BINDING = Binding('mpm_volume_plastic',
                  ('volume_ratio', 'plastic_ratio', 'reference_volume', 'bulk_modulus', 'compression_limit',
                   'expansion_limit', 'node_index', 'weight_gradient', 'particle_valid', 'neighbor_valid'),
                  ('trial', 'elastic', 'plastic', 'pressure', 'slot_force', 'grid_force', 'valid'))


def _vector_seed(cx, value):
    return cx.binary('recip_exact', value)


def _forces(cx, valid, scale):
    index, gradient, neighbors, slots, grid = (cx.fields[name] for name in
                                              ('node_index', 'weight_gradient', 'neighbor_valid',
                                               'slot_force', 'grid_force'))
    count, width = index.shape
    nodes = grid.shape[0]
    enabled = cx.temp(count, 1)
    term = cx.temp(count, 1)
    cx.issue('fill', slots, slots, 0.)
    for slot in range(width):
        cx.issue('fill', enabled, enabled, 0.)
        cx.issue('copy_if', enabled, valid, neighbors.cols(slot))
        for column in range(3 * slot, 3 * slot + 3):
            cx.issue('mul', term, scale, gradient.cols(column))
            cx.issue('copy_if', slots.cols(column), term, enabled)
    cx.release(enabled)
    cx.release(term)

    ordinal = cx.temp(nodes, 1, nl.int32)
    owner = cx.temp(nodes, 1, nl.int32)
    contribution = cx.temp(nodes, 3)
    for node in range(nodes):
        row = ordinal.rows(node, 1)
        cx.issue('fill', row, row, node)
    cx.issue('fill', grid, grid, 0.)
    for particle in range(count):
        for slot in range(width):
            key = index.rows(particle, 1).cols(slot)
            source = slots.rows(particle, 1).cols(3 * slot, 3)
            cx.ops.append(('sph_match', owner.ref(), ordinal.ref(), key.ref()))
            cx.issue('fill', contribution, contribution, 0.)
            cx.ops.append(('sph_select', contribution.ref(), source.ref(), owner.ref()))
            cx.instructions['Vector'] += 2
            cx.issue('add', grid, grid, contribution)
    for tile in (ordinal, owner, contribution):
        cx.release(tile)


def emit(cx):
    total, old, initial, bulk, lower, upper, _, _, particles, _ = (cx.fields[name] for name in BINDING.reads)
    trial, elastic, plastic, pressure, _, _, valid_out = (cx.fields[name] for name in BINDING.writes)
    one = cx.binary('fill', total, 1.)
    valid = cx.select(particles, one, 0.)
    for value in (total, old, initial, lower, upper):
        _check(cx, valid, value, True)
    _check(cx, valid, bulk, False)
    for op, limit in (('le', lower), ('ge', upper)):
        allowed = cx.binary(op, limit, 1.)
        cx.issue('mul', valid, valid, allowed)
        cx.release(allowed)

    safe_old = cx.select(valid, old, 1.)
    quotient = emit_div(cx, total, safe_old, seed=_vector_seed, steps=0)
    difference = cx.binary('sub', total, safe_old)
    cx.release(safe_old)
    ratio = cx.select(difference, quotient, one)
    cx.release(difference)
    cx.release(quotient)
    _check(cx, valid, ratio, True)
    below = cx.binary('greater', lower, ratio)
    above = cx.binary('greater', ratio, upper)
    cx.issue('copy', elastic, ratio)
    cx.issue('copy_if', elastic, lower, below)
    cx.issue('copy_if', elastic, upper, above)
    cx.issue('add', below, below, above)
    cx.release(above)
    divisor = cx.select(valid, elastic, 1.)
    projected = emit_div(cx, total, divisor, seed=_vector_seed, steps=0)
    cx.release(divisor)
    history = cx.select(below, projected, old)
    cx.release(below)
    cx.release(projected)
    _check(cx, valid, history, True)
    cx.issue('sub', pressure, one, elastic)
    cx.issue('mul', pressure, pressure, bulk)
    volume = cx.binary('mul', initial, total)
    _check(cx, valid, volume, True)
    scale = cx.binary('mul', volume, pressure)
    cx.release(volume)
    _check(cx, valid, scale)
    cx.issue('copy', valid_out, valid)
    cx.issue('copy', plastic, old)
    cx.issue('copy_if', plastic, history, valid)
    cx.release(history)
    cx.issue('fill', trial, trial, 0.)
    cx.issue('copy_if', trial, ratio, valid)
    cx.release(ratio)
    invalid = cx.binary('sub', one, valid)
    cx.issue('fill', one, one, 0.)
    for field in (elastic, pressure):
        cx.issue('copy_if', field, one, invalid)
    cx.release(one)
    cx.release(invalid)
    _forces(cx, valid, scale)
    cx.release(valid)
    cx.release(scale)


def build(m=None, G=1, *, nnode, nparticle, nneighbor):
    """Specialize capacities only. Broadcast materials to particle shape before packing."""
    sizes = (nnode, nparticle, nneighbor)
    if any(type(size) is not int or size < 1 for size in sizes):
        raise ValueError('expected positive node, particle and neighbor capacities')
    if m is not None:
        return m.cache((__name__, G, *sizes), lambda: build(G=G, nnode=nnode, nparticle=nparticle, nneighbor=nneighbor))
    cx = _conv.Context(G)
    for name in BINDING.reads + BINDING.writes:
        shape = (nparticle, 1)
        if name in ('node_index', 'neighbor_valid'):
            shape = (nparticle, nneighbor)
        elif name in ('weight_gradient', 'slot_force'):
            shape = (nparticle, 3 * nneighbor)
        elif name == 'grid_force':
            shape = (nnode, 3)
        integer = name in ('node_index', 'particle_valid', 'neighbor_valid', 'valid')
        cx.fields[name] = cx.temp(*shape, dtype=nl.int32 if integer else nl.float32)
    emit(cx)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    inputs = len(BINDING.reads)
    cx.instructions['DMA'] = inputs + len(outputs)

    @nki.jit
    def kernel(volume_ratio, plastic_ratio, reference_volume, bulk_modulus, compression_limit, expansion_limit,
               node_index, weight_gradient, particle_valid, neighbor_valid):
        sources = (volume_ratio, plastic_ratio, reference_volume, bulk_modulus, compression_limit, expansion_limit,
                   node_index, weight_gradient, particle_valid, neighbor_valid)
        slots = [nl.ndarray(shape, dtype=dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, source in enumerate(sources):
            nisa.dma_copy(dst=slots[num], src=source)
        sph_force_accumulate.execute_ops(slots, ops)
        results = []
        for num in outputs:
            result = nl.ndarray(shapes[num], dtype=dtypes[num], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[num])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:inputs], tuple(np.dtype(dtype).type for dtype in dtypes[:inputs]))
