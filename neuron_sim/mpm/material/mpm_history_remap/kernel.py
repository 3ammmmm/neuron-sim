"""Resident one-sided Jacobi polar transfer and plastic StVK force commit."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.mpm.material.mpm_stress_scatter import kernel as mpm_stress_scatter
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding('mpm_history_remap',
                  ('deformation_gradient', 'plastic_strain', 'equivalent_plastic_strain', 'source_material',
                   'target_weight', 'target_material', 'reference_volume', 'lame_lambda', 'shear_modulus',
                   'node_index', 'weight_gradient', 'neighbor_valid'),
                  ('target_gradient', 'target_plastic', 'target_alpha', 'piola', 'kirchhoff',
                   'slot_force', 'grid_force', 'valid'))
HistoryRemapResult = NamedTuple('HistoryRemapResult', [(name, np.ndarray) for name in (
    *BINDING.reads[:3], *BINDING.writes[3:])])
_CUT = 3. * 2.**-23


def _extra(cx, kind, dest, source, operand=None):
    cx.ops.append((kind, dest.ref(), source.ref(), operand.ref() if isinstance(operand, _conv.Tile) else operand))
    cx.instructions['Vector'] += 1
    return dest


def _scale(cx, value, factor):
    return _extra(cx, 'scale_columns', cx.temp(*value.shape), value, factor)


def _where(cx, mask, value, fallback=0.):
    result = cx.binary('copy', fallback) if isinstance(fallback, _conv.Tile) else cx.binary('fill', value, fallback)
    return _extra(cx, 'choose', result, value, mask)


def _reduce(cx, kind, value):
    return _extra(cx, kind, cx.temp(value.shape[0], 1), value)


def _all(cx, *terms):
    result = cx.binary('copy', terms[0])
    for term in terms[1:]:
        cx.issue('mul', result, result, term)
    return result


def _positive(cx, value):
    return cx.binary('lt', cx.binary('neg', value), 0.)


def _finite(cx, value):
    return _reduce(cx, 'minimum', cx.binary('le', cx.binary('mask_bits', value, 0x7fffffff),
                                             float(np.finfo(np.float32).max)))


def _inverse(cx, value, root=False):
    safe = cx.select(_positive(cx, value), value, 1.)
    if root:
        return emit_rsqrt(cx, safe, seed=lambda ctx, arg: ctx.binary('rsqrt_exact', arg), steps=0)
    return emit_recip(cx, safe, seed=lambda ctx, arg: ctx.binary('recip_exact', arg), steps=0)


def _pair(cx, first, second):
    """Rotate two packed [F v_i, v_i] columns to annihilate their spatial dot product."""
    left, right = first.cols(0, 3), second.cols(0, 3)
    delta = cx.binary('sub', _math.emit_dot3(cx, left, left), _math.emit_dot3(cx, right, right))
    twice = cx.binary('scale', _math.emit_dot3(cx, left, right), 2.)
    norm2 = cx.binary('add', cx.binary('mul', delta), cx.binary('mul', twice))
    radius = cx.binary('mul', norm2, _inverse(cx, norm2, True))
    adjacent = cx.binary('add', cx.binary('abs', delta), radius)
    opposite = cx.select(cx.binary('lt', delta, 0.), cx.binary('neg', twice), twice)
    length2 = cx.binary('add', cx.binary('mul', adjacent), cx.binary('mul', opposite))
    inverse = _inverse(cx, length2, True)
    active = cx.binary('ge', length2, 2.**-120)
    cosine = cx.select(active, cx.binary('mul', adjacent, inverse), 1.)
    sine = cx.select(active, cx.binary('mul', opposite, inverse), 0.)
    new_left = cx.binary('add', _scale(cx, first, cosine), _scale(cx, second, sine))
    new_right = cx.binary('sub', _scale(cx, second, cosine), _scale(cx, first, sine))
    cx.issue('copy', first, new_left)
    cx.issue('copy', second, new_right)


def _release_since(cx, previous, *keep):
    retained = previous | {tile.slot for tile in keep}
    for slot, shape in enumerate(cx.shapes):
        if slot not in retained and slot not in cx.free:
            cx.release(_conv.Tile(slot, 0, shape[2], 0, shape[3]))


def _live(cx):
    return set(range(len(cx.shapes))) - cx.free


def _polar(cx, matrix, source):
    """Complete both leading singular frames by cross products, including rank two."""
    previous = _live(cx)
    peak = _reduce(cx, 'maximum', cx.binary('abs', matrix))
    scaled = _scale(cx, matrix, _inverse(cx, peak))
    columns = []
    for col in range(3):
        packed = cx.temp(matrix.shape[0], 6)
        for row in range(3):
            cx.issue('copy', packed.cols(row), scaled.cols(3 * row + col))
            cx.issue('fill', packed.cols(3 + row), packed.cols(3 + row), float(row == col))
        columns.append(packed)
    for _ in range(4):
        for first, second in ((0, 1), (0, 2), (1, 2)):
            before = _live(cx)
            _pair(cx, columns[first], columns[second])
            _release_since(cx, before)

    norms = [_math.emit_dot3(cx, col.cols(0, 3), col.cols(0, 3)) for col in columns]
    for first, second in ((0, 1), (0, 2), (1, 2)):
        swap = cx.binary('greater', norms[second], norms[first])
        for values in (columns, norms):
            left, right = values[first], values[second]
            values[first], values[second] = _where(cx, swap, right, left), _where(cx, swap, left, right)

    frames = []
    for offset in (0, 3):
        axes = []
        for col in columns[:2]:
            axis = col.cols(offset, 3)
            axes.append(_scale(cx, axis, _inverse(cx, _math.emit_dot3(cx, axis, axis), True)))
        axes.append(_math.emit_cross(cx, *axes))
        frames.append(axes)
    spatial, material = frames
    signed = _all(cx, _math.emit_dot3(cx, spatial[2], columns[2].cols(0, 3)),
                  _math.emit_dot3(cx, material[2], columns[2].cols(3, 3)))
    if source:
        largest = cx.binary('mul', norms[0], _inverse(cx, norms[0], True))
        valid = cx.binary('greater', signed, cx.binary('scale', largest, _CUT))
    else:
        middle = cx.binary('mul', norms[1], _inverse(cx, norms[1], True))
        gap = cx.binary('mul', peak, cx.binary('add', middle, signed))
        valid = _positive(cx, cx.binary('offset', gap, -_CUT))
    rotation = _math.emit_mat_mat(cx, _math.emit_mat_t(cx, _math._join(cx, *spatial)), _math._join(cx, *material))
    transpose = _math.emit_mat_t(cx, rotation)
    residual = _math.emit_mat_mat(cx, transpose, rotation)
    for col in (0, 4, 8):
        cx.issue('offset', residual.cols(col), residual.cols(col), -1.)
    update = _math.emit_mat_mat(cx, rotation, residual)
    cx.issue('scale', update, update, .5)
    cx.issue('sub', rotation, rotation, update)
    _release_since(cx, previous, rotation, valid)
    return rotation, valid


def _sources(cx):
    fields = cx.fields
    raw, plastic, alpha, material = (fields[name] for name in BINDING.reads[:4])
    usable = _all(cx, cx.binary('ge', material, 0), _finite(cx, raw), _finite(cx, plastic),
                  _finite(cx, alpha), cx.binary('ge', alpha, 0.))
    clean = _where(cx, usable, plastic)
    limit = cx.binary('scale', cx.binary('offset', _reduce(cx, 'maximum', cx.binary('abs', clean)), 1.), _CUT)
    trace = cx.binary('add', cx.binary('add', clean.cols(0), clean.cols(4)), clean.cols(8))
    skew = cx.binary('sub', clean, _math.emit_mat_t(cx, clean))
    for error in (cx.binary('abs', trace), _reduce(cx, 'maximum', cx.binary('abs', skew))):
        cx.issue('mul', usable, usable, cx.binary('le', cx.binary('greater', error, limit), 0.))
    gradient = _where(cx, usable, raw)
    rotation, proper = _polar(cx, gradient, True)
    stretch = _math.emit_mat_mat(cx, _math.emit_mat_t(cx, rotation), gradient)
    cx.issue('mul', usable, usable, proper)
    return usable, _math._join(cx, rotation, stretch, clean, _where(cx, usable, alpha))


def _transfer(cx, usable, history):
    fields = cx.fields
    weights, material, volume, lame, shear = (fields[name] for name in BINDING.reads[4:9])
    valid = _all(cx, cx.binary('ge', material, 0), _finite(cx, volume), _positive(cx, volume),
                 _finite(cx, lame), _finite(cx, shear), cx.binary('ge', shear, 0.),
                 cx.binary('ge', cx.binary('add', lame, cx.binary('scale', shear, 2. / 3)), 0.),
                 _finite(cx, weights), _reduce(cx, 'minimum', cx.binary('ge', weights, 0.)))
    clean = _where(cx, valid, weights)
    peak = _reduce(cx, 'maximum', clean)
    cx.issue('mul', valid, valid, _positive(cx, peak))
    relative = _scale(cx, clean, _inverse(cx, peak))
    fractions = _scale(cx, relative, _inverse(cx, _reduce(cx, 'total', relative)))
    targets = material.shape[0]
    mean = cx.temp(targets, history.shape[1])
    cx.issue('fill', mean, mean, 0.)
    for index in range(history.shape[0]):
        before = _live(cx)
        other = _extra(cx, 'different_id', cx.temp(targets, 1, nl.int32), material,
                       fields['source_material'].rows(index, 1))
        accepted = cx.binary('mul_rows', cx.binary('fill', valid, 1.), usable.rows(index, 1))
        cx.issue('copy_if', accepted, cx.binary('fill', valid, 0.), other)
        required = _positive(cx, clean.cols(index))
        cx.issue('mul', valid, valid, cx.select(required, accepted, 1.))
        term = _extra(cx, 'weighted', cx.temp(*mean.shape), history.rows(index, 1), fractions.cols(index))
        cx.issue('add', mean, mean, term)
        _release_since(cx, before)
    rotation, unique = _polar(cx, mean.cols(0, 9), False)
    gradient = _math.emit_mat_mat(cx, rotation, mean.cols(9, 9))
    area = _math.emit_cross(cx, gradient.cols(3, 3), gradient.cols(6, 3))
    det = _math.emit_dot3(cx, gradient.cols(0, 3), area)
    valid = _all(cx, valid, unique, _finite(cx, det), _positive(cx, det))
    for name, value in zip(BINDING.writes[:3], (gradient, mean.cols(18, 9), mean.cols(27)), strict=True):
        cx.issue('copy', fields[name], _where(cx, valid, value))
    cx.issue('copy', fields['valid'], valid)
    return valid


def _commit(cx, valid):
    fields = cx.fields
    gradient = fields['target_gradient']
    transpose = _math.emit_mat_t(cx, gradient)
    strain = _math.emit_mat_mat(cx, transpose, gradient)
    for col in (0, 4, 8):
        cx.issue('offset', strain.cols(col), strain.cols(col), -1.)
    cx.issue('scale', strain, strain, .5)
    cx.issue('sub', strain, strain, fields['target_plastic'])
    trace = cx.binary('add', cx.binary('add', strain.cols(0), strain.cols(4)), strain.cols(8))
    pressure = cx.binary('mul', trace, cx.select(valid, fields['lame_lambda'], 0.))
    stress = _scale(cx, strain, cx.binary('scale', cx.select(valid, fields['shear_modulus'], 0.), 2.))
    for col in (0, 4, 8):
        cx.issue('add', stress.cols(col), stress.cols(col), pressure)
    piola = _math.emit_mat_mat(cx, gradient, stress)
    tau = _math.emit_mat_mat(cx, piola, transpose)
    cx.issue('copy', fields['piola'], piola)
    cx.issue('copy', fields['kirchhoff'], tau)
    volume = cx.binary('neg', cx.select(valid, fields['reference_volume'], 0.))
    nodes, forces, grid = fields['node_index'], fields['slot_force'], fields['grid_force']
    components = [cx.temp(*nodes.shape) for _ in range(3)]
    for slot in range(nodes.shape[1]):
        before = _live(cx)
        enabled = cx.select(fields['neighbor_valid'].cols(slot), valid, 0.)
        direction = _where(cx, enabled, fields['weight_gradient'].cols(3 * slot, 3))
        force = _scale(cx, _math.emit_mat_vec(cx, tau, direction), volume)
        cx.issue('copy', forces.cols(3 * slot, 3), force)
        for axis, component in enumerate(components):
            cx.issue('copy', component.cols(slot), force.cols(axis))
        _release_since(cx, before)
    other = cx.temp(*nodes.shape, nl.int32)
    zeros = cx.binary('fill', components[0], 0.)
    selected = cx.temp(*nodes.shape)
    for node in range(grid.shape[0]):
        _extra(cx, 'xor_node', other, nodes, node)
        for axis, component in enumerate(components):
            cx.issue('copy', selected, component)
            cx.issue('copy_if', selected, zeros, other)
            _extra(cx, 'sum_slots', grid.rows(node, 1).cols(axis), selected)


def emit(cx, model=None, constants=()):
    previous = _live(cx)
    usable, history = _sources(cx)
    _release_since(cx, previous, usable, history)
    valid = _transfer(cx, usable, history)
    _release_since(cx, previous, valid)
    _commit(cx, valid)
    _release_since(cx, previous)


def execute_ops(slots, ops):
    for instruction in ops:
        kind, dest, source, operand = instruction
        if kind in ('scale_columns', 'weighted', 'different_id', 'choose'):
            target = _conv._view(slots, dest)
            left = _conv._view(slots, source)
            right = _conv._view(slots, operand)
            if kind == 'different_id':
                nisa.tensor_tensor(dst=target, data1=left, data2=right.broadcast(2, target.shape[2]),
                                   op=nl.bitwise_xor, engine=nisa.vector_engine)
            elif kind == 'choose':
                nisa.tensor_copy_predicated(dst=target, src=left,
                                            predicate=right.view(nl.uint32).broadcast(3, target.shape[3]))
            else:
                if kind == 'weighted':
                    left = left.broadcast(2, target.shape[2])
                nisa.tensor_tensor(dst=target, data1=left, data2=right.broadcast(3, target.shape[3]),
                                   op=nl.multiply, engine=nisa.vector_engine)
        elif kind in ('maximum', 'minimum', 'total'):
            func = nl.max if kind == 'maximum' else nl.min if kind == 'minimum' else nl.add
            nisa.tensor_reduce(dst=_conv._view(slots, dest), data=_conv._view(slots, source),
                               op=func, axis=(3,), engine=nisa.vector_engine)
        else:
            mpm_stress_scatter.execute_ops(slots, (instruction,))


def build(m=None, G=1, *, nsource=None, ntarget=None, nneighbor=None, nnode=None):
    if m is not None:
        nsource, ntarget, nneighbor, nnode = m.nsource, m.ntarget, m.nneighbor, m.nnode
    if min(nsource, ntarget, nneighbor, nnode) < 1:
        raise ValueError('positive static capacities required')
    cx = _conv.Context(G)
    src, dst = (nsource, 1), (ntarget, 1)
    matrix, stencil, vectors = (ntarget, 9), (ntarget, nneighbor), (ntarget, 3 * nneighbor)
    tails = ((nsource, 9), (nsource, 9), src, src, (ntarget, nsource), dst, dst, dst, dst, stencil, vectors,
             stencil, matrix, matrix, dst, matrix, matrix, vectors, (nnode, 3), dst)
    for index, (name, tail) in enumerate(zip(BINDING.reads + BINDING.writes, tails, strict=True)):
        cx.fields[name] = cx.temp(*tail, nl.int32 if index in (3, 5, 9, 11, 19) else nl.float32)
    emit(cx)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(tails)

    @nki.jit
    def kernel(gradient, plastic, alpha, source, weights, target, volume, lame, shear, nodes, direction, neighbors):
        inputs = (gradient, plastic, alpha, source, weights, target, volume, lame, shear, nodes, direction, neighbors)
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, value in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=value)
        execute_ops(slots, ops)
        outputs = []
        for index in range(12, 20):
            output = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            outputs.append(output)
        return outputs[0], outputs[1], outputs[2], outputs[3], outputs[4], outputs[5], outputs[6], outputs[7]

    types = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:12])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:12], types)


def run(deformation_gradient, plastic_strain, equivalent_plastic_strain, source_material, target_weight,
        target_material, reference_volume, lame_lambda, shear_modulus, node_index, weight_gradient,
        neighbor_valid, nnode, *, G=1):
    """Pack the history-remap tensor interface, run physical batches and restore logical axes."""
    real = (deformation_gradient, plastic_strain, equivalent_plastic_strain, target_weight, weight_gradient)
    if any(value.dtype != np.float32 for value in real):
        raise TypeError('expected float32 history, weights and gradients')
    indices = (source_material, target_material, node_index)
    if neighbor_valid.dtype != np.bool_ or any(value.dtype.kind != 'i' for value in indices):
        raise TypeError('expected signed indices and boolean neighbor mask')
    if any(value.min(initial=0) < -2**31 or value.max(initial=0) >= 2**31 for value in indices):
        raise OverflowError('indices must fit int32')
    nenv, ntarget, nsource = target_weight.shape
    nneighbor = node_index.shape[-1]
    src, dst = (nenv, nsource), (nenv, ntarget)
    if (source_material.shape != src or equivalent_plastic_strain.shape != src or target_material.shape != dst
            or deformation_gradient.shape != (*src, 3, 3) or plastic_strain.shape != deformation_gradient.shape
            or node_index.shape != (*dst, nneighbor) or neighbor_valid.shape != node_index.shape
            or weight_gradient.shape != (*node_index.shape, 3) or nnode < 0):
        raise ValueError('inconsistent history, weight or grid axes')
    parameters = [np.broadcast_to(np.asarray(value, np.float32), dst)
                  for value in (reference_volume, lame_lambda, shear_modulus)]
    arrays = (*real[:3], source_material, target_weight, target_material, *parameters,
              node_index, weight_gradient, neighbor_valid)
    data = SimpleNamespace(nenv=nenv)
    for name, value in zip(BINDING.reads, arrays, strict=True):
        if 0 in value.shape[1:]:
            value = np.zeros((nenv, *(max(size, 1) for size in value.shape[1:])), value.dtype)
        setattr(data, name, value)
    kernel = build(G=G, nsource=max(nsource, 1), ntarget=max(ntarget, 1),
                   nneighbor=max(nneighbor, 1), nnode=max(nnode, 1))
    matrix = (ntarget, 3, 3)
    tails = (matrix, matrix, (ntarget,), matrix, matrix, (ntarget, nneighbor, 3), (nnode, 3), (ntarget,))
    chunks = [[] for _ in tails]
    for args in kernel.batches(data):
        for pieces, value, tail in zip(chunks, kernel.simulate_batch(*args), tails, strict=True):
            physical = value.reshape(128 * G, *(max(size, 1) for size in tail))
            pieces.append(physical[(slice(None), *(slice(size) for size in tail))])
    arrays = [np.concatenate(parts)[:nenv] if parts else np.empty((0, *tail), np.float32)
              for parts, tail in zip(chunks, tails, strict=True)]
    arrays[-1] = arrays[-1].astype(bool)
    outside = (node_index < 0) | (node_index >= nnode)
    if weight_gradient[outside & neighbor_valid & arrays[-1][..., None]].any():
        raise IndexError('active node index outside grid')
    return HistoryRemapResult(*arrays)
