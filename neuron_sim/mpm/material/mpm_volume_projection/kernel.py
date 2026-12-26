"""Material-local MPM volume projection over a runtime particle stencil."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives import prim_recip
from neuron_sim.types import Binding

BINDING = Binding('mpm_volume_projection',
                  ('deformation_gradient', 'reference_volume', 'material', 'node_index', 'weight',
                   'particle_valid', 'neighbor_valid', 'strength'),
                  ('grid_weight', 'grid_volume', 'grid_volume_ratio', 'projected_volume_ratio',
                   'deformation_gradient', 'volume_ratio', 'invalid'))


def _positive(cx, value):
    zero = cx.binary('fill', value, 0.)
    valid = cx.binary('greater', value, zero)
    cx.release(zero)
    finite = cx.binary('lt', value, float('inf'))
    cx.issue('mul', valid, valid, finite)
    cx.release(finite)
    return valid


def _divide(cx, numerator, denominator):
    zero = cx.binary('fill', denominator, 0.)
    present = cx.binary('greater', denominator, zero)
    cx.release(zero)
    safe = cx.select(present, denominator, 1.)
    quotient = prim_recip.emit_div(cx, numerator, safe)
    result = cx.select(present, quotient, 0.)
    _math._release(cx, present, safe, quotient)
    return result


def _cube_root(cx, relative):
    """Keep log inside [2^-64, 2^64] using powers of eight, then refine once."""
    positive = _positive(cx, relative)
    value = cx.select(positive, relative, 1.)
    small = cx.binary('lt', value, 2.**-60)
    large = cx.binary('ge', value, 2.**60)
    multiplier = cx.binary('fill', value, 1.)
    restore = cx.binary('fill', value, 1.)
    constant = cx.temp(*value.shape)
    for mask, exponent in ((small, 30), (large, -30)):
        cx.issue('fill', constant, constant, 2.**(3 * exponent))
        cx.issue('copy_if', multiplier, constant, mask)
        cx.issue('fill', constant, constant, 2.**-exponent)
        cx.issue('copy_if', restore, constant, mask)
    _math._release(cx, constant, small, large)
    cx.issue('mul', value, value, multiplier)
    cx.release(multiplier)
    root = cx.temp(*value.shape)
    cx.ops.append(('log', root.ref(), value.ref(), None))
    cx.instructions['Scalar'] += 1
    cx.issue('scale', root, root, 1. / 3.)
    cx.issue('exp', root, root)
    square = cx.binary('mul', root, root)
    term = prim_recip.emit_div(cx, value, square)
    cx.issue('scale', root, root, 2.)
    cx.issue('add', root, root, term)
    cx.issue('scale', root, root, 1. / 3.)
    cx.issue('mul', root, root, restore)
    cx.release(restore)
    result = cx.select(positive, root, relative)
    _math._release(cx, square, term, value, positive, root)
    return result


def _match(cx, source, index):
    mask = cx.temp(*source.shape)
    cx.ops.append(('match', mask.ref(), source.ref(), index))
    cx.instructions['Vector'] += 1
    return mask


def _mask_particles(cx, slots, particles):
    cx.ops.append(('mask_particles', slots.ref(), slots.ref(), particles.ref()))
    cx.instructions['Vector'] += 1


def _grid(cx, weights, volume, ratio, active):
    nodes = cx.fields['node_index']
    material = cx.fields['material']
    mass, total, average = (cx.fields[name] for name in BINDING.writes[:3])
    particles, width = weights.shape
    deposited = cx.temp(particles, width)
    weighted = cx.temp(particles, width)
    for slot in range(width):
        cx.issue('mul', deposited.cols(slot), weights.cols(slot), volume)
        cx.issue('mul', weighted.cols(slot), deposited.cols(slot), ratio)
    keys = cx.temp(particles, width, nl.int32)
    cx.issue('fill', keys, keys, 0)
    key = cx.temp(particles, width, nl.int32)
    for phase in range(mass.shape[1]):
        belongs = _match(cx, material, phase)
        for node in range(mass.shape[0]):
            mask = _match(cx, nodes, node)
            _mask_particles(cx, mask, belongs)
            cx.issue('fill', key, key, node * mass.shape[1] + phase)
            cx.issue('copy_if', keys, key, mask)
            for target, source in ((mass, deposited), (total, weighted)):
                contribution = cx.select(mask, source, 0.)
                cell = target.rows(node, 1).cols(phase)
                cx.ops.append(('sum', cell.ref(), contribution.ref(), None))
                cx.instructions['Vector'] += 1
                cx.release(contribution)
            cx.release(mask)
        cx.release(belongs)
    _math._release(cx, key, deposited, weighted)
    mean = _divide(cx, total, mass)
    cx.issue('copy', average, mean)
    cx.release(mean)
    gathered = cx.temp(particles, width)
    cx.ops.append(('gather', gathered.ref(), average.ref(), keys.ref()))
    cx.instructions['GpSimd'] += cx.G
    cx.release(keys)
    selected = cx.select(active, gathered, 0.)
    cx.release(gathered)
    cx.issue('mul', selected, selected, weights)
    support, numerator = cx.temp(particles, 1), cx.temp(particles, 1)
    cx.issue('sum_cols', support, weights)
    cx.issue('sum_cols', numerator, selected)
    cx.release(selected)
    projected = _divide(cx, numerator, support)
    _math._release(cx, numerator, support)
    return projected


def emit(cx):
    gradient, volume, _, _, weight, enabled, neighbors, blend = (cx.fields[name] for name in BINDING.reads)
    area = _math.emit_cross(cx, gradient.cols(3, 3), gradient.cols(6, 3))
    ratio = _math.emit_dot3(cx, gradient.cols(0, 3), area)
    cx.release(area)
    valid = _positive(cx, ratio)
    positive = _positive(cx, volume)
    cx.issue('mul', valid, valid, positive)
    cx.issue('mul', valid, valid, enabled)
    cx.release(positive)
    active = _positive(cx, weight)
    cx.issue('mul', active, active, neighbors)
    _mask_particles(cx, active, valid)
    weights = cx.select(active, weight, 0.)
    safe_volume = cx.select(valid, volume, 0.)
    safe_ratio = cx.select(valid, ratio, 1.)
    cx.release(valid)
    projected = _grid(cx, weights, safe_volume, safe_ratio, active)
    _math._release(cx, weights, safe_volume, active)
    ok = _positive(cx, projected)
    invalid = cx.fields['invalid']
    cx.issue('lt', invalid, ok, 1.)
    output = cx.fields['projected_volume_ratio']
    cx.issue('fill', output, output, 0.)
    cx.issue('copy_if', output, projected, ok)
    cx.release(projected)
    enabled_blend = cx.select(ok, blend, 0.)
    cx.release(ok)
    delta = cx.binary('sub', output, safe_ratio)
    different = cx.binary('mask_bits', delta, 0x7fffffff)
    cx.release(delta)
    fraction = cx.select(different, enabled_blend, 0.)
    _math._release(cx, different, enabled_blend)
    change = cx.binary('mask_bits', fraction, 0x7fffffff)
    complement = cx.binary('scale', fraction, -1.)
    cx.issue('offset', complement, complement, 1.)
    target = cx.binary('mul', safe_ratio, complement)
    cx.issue('mul', fraction, fraction, output)
    cx.issue('add', target, target, fraction)
    _math._release(cx, complement, fraction)
    result = cx.fields['volume_ratio']
    cx.issue('copy', result, ratio)
    cx.issue('copy_if', result, target, change)
    cx.release(ratio)
    numerator = cx.select(change, target, 1.)
    denominator = cx.select(change, safe_ratio, 1.)
    _math._release(cx, safe_ratio, target)
    relative = prim_recip.emit_div(cx, numerator, denominator)
    _math._release(cx, numerator, denominator)
    scale = _cube_root(cx, relative)
    cx.release(relative)
    corrected = _math._scale(cx, scale, gradient)
    for col in range(9):
        cx.issue('copy_if', gradient.cols(col), corrected.cols(col), change)
    _math._release(cx, scale, corrected, change)


def execute_ops(slots, ops):
    for instruction in ops:
        kind, dest, source, arg = instruction
        dst, data = _conv._view(slots, dest), _conv._view(slots, source)
        if kind == 'sum':
            nisa.tensor_reduce(dst=dst, data=data, axis=(2, 3), op=nl.add, engine=nisa.vector_engine)
        elif kind == 'match':
            nisa.tensor_scalar(dst=dst, data=data, op0=nl.equal, operand0=arg, engine=nisa.vector_engine)
        elif kind == 'mask_particles':
            mask = _conv._view(slots, arg).broadcast(3, data.shape[3])
            nisa.tensor_tensor(dst=dst, data1=data, data2=mask, op=nl.multiply, engine=nisa.vector_engine)
        elif kind == 'log':
            nisa.activation(dst=dst, data=data, op=nl.log)
        elif kind == 'gather':
            table = slots[source[0]].reshape((128, data.shape[1], data.shape[2] * data.shape[3]))
            keys = _conv._view(slots, arg)
            for group in range(data.shape[1]):
                nisa.nc_n_gather(dst=dst[:, group, :, :], data=table[:, group, :],
                                 indices=keys[:, group, :, :].view(nl.uint32))
        else:
            _conv.execute_ops(slots, (instruction,))


def build(m=None, G=1, *, nnode, nmaterial, nparticle, nneighbor):
    """Specialize sizes only; active indices must be in range and strength in [0, 1]."""
    sizes = nnode, nmaterial, nparticle, nneighbor
    if any(type(size) is not int or size < 1 for size in sizes):
        raise ValueError('expected positive grid, material, particle and stencil sizes')
    if m is not None:
        return m.cache((__name__, G, *sizes), lambda: build(G=G, nnode=nnode, nmaterial=nmaterial,
                                                            nparticle=nparticle, nneighbor=nneighbor))
    cx = _conv.Context(G)
    widths = (9, 1, 1, nneighbor, nneighbor, 1, nneighbor, 1)
    types = (np.float32, np.float32, np.int32, np.int32, np.float32, np.int32, np.int32, np.float32)
    for name, width, dtype in zip(BINDING.reads, widths, types, strict=True):
        cx.fields[name] = cx.temp(nparticle, width, nl.float32 if dtype == np.float32 else nl.int32)
    for name in BINDING.writes[:3]:
        cx.fields[name] = cx.temp(nnode, nmaterial)
    for name in ('projected_volume_ratio', 'volume_ratio', 'invalid'):
        cx.fields[name] = cx.temp(nparticle, 1, nl.int32 if name == 'invalid' else nl.float32)
    emit(cx)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(widths) + len(outputs)

    @nki.jit
    def kernel(deformation_gradient, reference_volume, material, node_index, weight,
               particle_valid, neighbor_valid, strength):
        inputs = (deformation_gradient, reference_volume, material, node_index, weight,
                  particle_valid, neighbor_valid, strength)
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        results = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm) for index in outputs]
        for index, result in enumerate(results):
            nisa.dma_copy(dst=result, src=slots[outputs[index]])
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(widths)], types)
