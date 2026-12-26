"""Runtime Drucker-Prager return and node-owned MPM force reduction."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding(
    'mpm_frictional_yield',
    ('trial_stress', 'plastic_shear', 'volume', 'material', 'shear_modulus', 'friction', 'material_valid',
     'node_index', 'weight_gradient', 'particle_valid', 'neighbor_valid'),
    ('trial_pressure', 'trial_deviator', 'trial_shear', 'increment', 'plastic_shear', 'stress', 'slot_force',
     'material_force', 'grid_force', 'valid', 'flowing'),
)
_INTEGER = {'material', 'material_valid', 'node_index', 'particle_valid', 'neighbor_valid', 'valid', 'flowing'}


def _match(cx, ids, index):
    mask = cx.binary('ge', ids, index)
    upper = cx.binary('le', ids, index)
    cx.issue('mul', mask, mask, upper)
    cx.release(upper)
    return mask


def _materials(cx, count):
    fields = cx.fields
    valid = cx.binary('copy', fields['particle_valid'])
    masks = [_match(cx, fields['material'], index) for index in range(count)]
    ones = cx.binary('fill', valid, 1.)
    values = []
    for name in ('shear_modulus', 'friction', 'material_valid'):
        value = cx.binary('fill', valid, 0.)
        for index, mask in enumerate(masks):
            expanded = cx.binary('mul_rows', ones, fields[name].rows(index, 1))
            cx.issue('copy_if', value, expanded, mask)
            cx.release(expanded)
        values.append(value)
    cx.release(ones)
    modulus, slope, enabled = values
    cx.issue('mul', valid, valid, enabled)
    cx.release(enabled)
    zero = cx.binary('fill', valid, 0.)
    for value, positive in ((modulus, True), (slope, False), (fields['volume'], True),
                            (fields['old_history'], False)):
        lower = cx.binary('greater', value, zero) if positive else cx.binary('ge', value, 0.)
        upper = cx.binary('lt', value, float('inf'))
        cx.issue('mul', valid, valid, lower)
        cx.issue('mul', valid, valid, upper)
        cx.release(lower)
        cx.release(upper)
    cx.release(zero)
    exponent = cx.binary('mask_bits', fields['trial_stress'], 0x7f800000)
    finite = cx.binary('lt', exponent, float('inf'))
    cx.release(exponent)
    all_finite = cx.temp(*valid.shape)
    cx.issue('min_cols', all_finite, finite)
    cx.release(finite)
    cx.issue('mul', valid, valid, all_finite)
    cx.release(all_finite)
    cx.issue('copy', fields['valid'], valid)
    return valid, masks, modulus, slope


def _invariants(cx, valid):
    fields = cx.fields
    stress, dev, pressure = fields['stress'], fields['trial_deviator'], fields['trial_pressure']
    cx.issue('fill', stress, stress, 0.)
    for col in range(9):
        cx.issue('copy_if', stress.cols(col), fields['trial_stress'].cols(col), valid)
    normal = [stress.cols(col) for col in (0, 4, 8)]
    cx.issue('add', pressure, normal[0], normal[1])
    cx.issue('add', pressure, pressure, normal[2])
    cx.issue('scale', pressure, pressure, -1 / 3)
    cx.issue('copy', dev, stress)
    for axis, diagonal in enumerate(normal):
        first, second = [other for index, other in enumerate(normal) if index != axis]
        dest = dev.cols(4 * axis)
        cx.issue('sub', dest, diagonal, first)
        diff = cx.binary('sub', diagonal, second)
        cx.issue('add', dest, dest, diff)
        cx.release(diff)
        cx.issue('scale', dest, dest, 1 / 3)
    squares = cx.binary('mul', dev, dev)
    invariant = cx.temp(*valid.shape)
    cx.issue('sum_cols', invariant, squares)
    cx.release(squares)
    cx.issue('scale', invariant, invariant, .5)
    positive = cx.binary('ge', invariant, 2.**-149)
    safe = cx.select(positive, invariant, 1.)
    cx.release(positive)
    inverse = emit_rsqrt(cx, safe)
    cx.release(safe)
    cx.issue('mul', fields['trial_shear'], invariant, inverse)
    cx.release(invariant)
    return inverse


def _inverse(cx, mask, denominator):
    safe = cx.select(mask, denominator, 1.)
    result = emit_recip(cx, safe, seed=lambda ctx, value: ctx.binary('recip_exact', value), steps=0)
    cx.release(safe)
    return result


def _project(cx, valid, modulus, slope, scale):
    fields = cx.fields
    pressure, tau = fields['trial_pressure'], fields['trial_shear']
    limit = cx.select(valid, slope, 0.)
    cx.release(slope)
    cx.issue('mul', limit, limit, pressure)
    compressed = cx.binary('ge', pressure, 0.)
    flow = cx.binary('greater', tau, limit)
    cx.issue('mul', flow, flow, compressed)
    cx.issue('copy', fields['flowing'], flow)
    inverse = _inverse(cx, flow, modulus)
    cx.release(modulus)
    excess = cx.binary('sub', tau, limit)
    cx.issue('mul', excess, excess, inverse)
    cx.release(inverse)
    increment = fields['increment']
    cx.issue('fill', increment, increment, 0.)
    cx.issue('copy_if', increment, excess, flow)
    cx.release(excess)
    cx.issue('add', fields['plastic_shear'], fields['old_history'], increment)
    cx.issue('mul', scale, scale, limit)
    cx.release(limit)
    for col in range(9):
        dest = fields['stress'].cols(col)
        returned = cx.binary('mul', fields['trial_deviator'].cols(col), scale)
        if col % 4 == 0:
            cx.issue('sub', returned, returned, pressure)
        cx.issue('mul', dest, dest, compressed)
        cx.issue('copy_if', dest, returned, flow)
        cx.release(returned)
    for tile in (scale, flow, compressed):
        cx.release(tile)


def _forces(cx, valid, nslot):
    fields = cx.fields
    volume = cx.select(valid, fields['volume'], 0.)
    cx.issue('neg', volume, volume)
    for slot in range(nslot):
        gradient = fields['weight_gradient'].cols(3 * slot, 3)
        active = cx.binary('mul', valid, fields['neighbor_valid'].cols(slot))
        for axis in range(3):
            row = fields['stress'].cols(3 * axis, 3)
            products = cx.binary('mul', row, gradient)
            force = cx.temp(*valid.shape)
            cx.issue('sum_cols', force, products)
            cx.release(products)
            cx.issue('mul', force, force, volume)
            dest = fields['slot_force'].cols(3 * slot + axis)
            cx.issue('fill', dest, dest, 0.)
            cx.issue('copy_if', dest, force, active)
            cx.release(force)
        cx.release(active)
    cx.release(volume)


def _scatter(cx, masks, nnode, nslot):
    fields = cx.fields
    phases, grid = fields['material_force'], fields['grid_force']
    cx.issue('fill', phases, phases, 0.)
    cx.issue('fill', grid, grid, 0.)
    total = cx.temp(1, 1)
    for node in range(nnode):
        for slot in range(nslot):
            hit = _match(cx, fields['node_index'].cols(slot), node)
            for material, mask in enumerate(masks):
                include = cx.binary('mul', hit, mask)
                for axis in range(3):
                    values = cx.binary('mul', fields['slot_force'].cols(3 * slot + axis), include)
                    cx.ops.append(('particles', total.ref(), values.ref(), None))
                    cx.instructions['Vector'] += 1
                    cx.release(values)
                    dest = phases.rows(node, 1).cols(3 * material + axis)
                    cx.issue('add', dest, dest, total)
                cx.release(include)
            cx.release(hit)
        dest = grid.rows(node, 1)
        for material in range(len(masks)):
            cx.issue('add', dest, dest, phases.rows(node, 1).cols(3 * material, 3))
    cx.release(total)


def emit(cx, nmaterial, nnode, nslot):
    valid, masks, modulus, slope = _materials(cx, nmaterial)
    inverse = _invariants(cx, valid)
    _project(cx, valid, modulus, slope, inverse)
    _forces(cx, valid, nslot)
    cx.release(valid)
    _scatter(cx, masks, nnode, nslot)
    for mask in masks:
        cx.release(mask)


def execute_ops(slots, ops):
    for instruction in ops:
        op, dest, source, _ = instruction
        if op == 'particles':
            nisa.tensor_reduce(dst=_conv._view(slots, dest), data=_conv._view(slots, source),
                               axis=(2, 3), op=nl.add, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def build(m=None, G=1, *, nparticle, nmaterial, nnode, nslot):
    """Build standalone ports; replicate material tables across environments before batching."""
    sizes = (nparticle, nmaterial, nnode, nslot)
    if any(type(size) is not int or size < 1 for size in sizes):
        raise ValueError('positive static counts required')
    if m is not None:
        return m.cache((__name__, G, *sizes), lambda: build(G=G, nparticle=nparticle, nmaterial=nmaterial,
                                                           nnode=nnode, nslot=nslot))
    cx = _conv.Context(G)
    particle, table = (nparticle, 1), (nmaterial, 1)
    tensor, ids, vectors = (nparticle, 9), (nparticle, nslot), (nparticle, 3 * nslot)
    tails = (tensor, particle, particle, particle, table, table, table, ids, vectors, particle, ids,
             particle, tensor, particle, particle, particle, tensor, vectors, (nnode, 3 * nmaterial),
             (nnode, 3), particle, particle)
    inputs = tuple('old_history' if name == 'plastic_shear' else name for name in BINDING.reads)
    for name, shape in zip(inputs + BINDING.writes, tails, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if name in _INTEGER else nl.float32)
    emit(cx, nmaterial, nnode, nslot)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    output_slots = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(tails)

    @nki.jit
    def kernel(trial_stress, plastic_shear, volume, material, shear_modulus, friction, material_valid,
               node_index, weight_gradient, particle_valid, neighbor_valid):
        inputs = (trial_stress, plastic_shear, volume, material, shear_modulus, friction, material_valid,
                  node_index, weight_gradient, particle_valid, neighbor_valid)
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        outputs = []
        for index in output_slots:
            output = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            outputs.append(output)
        return tuple(outputs)

    types = tuple(np.int32 if name in _INTEGER else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(types)], types)
