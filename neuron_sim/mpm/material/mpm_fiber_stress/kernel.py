"""Dynamic StVK and tension-only fiber response on resident MPM particle rows."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import _release, _scale, emit_cross, emit_dot3, emit_mat_mat, emit_mat_t, emit_mat_vec
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.types import Binding

BINDING = Binding('mpm_fiber_stress',
                  ('deformation_gradient', 'reference_volume', 'lame_lambda', 'shear_modulus',
                   'reference_direction', 'stretch_threshold', 'stiffness', 'node_index',
                   'weight_gradient', 'particle_valid', 'neighbor_valid'),
                  ('current_direction', 'stretch', 'fiber_energy', 'fiber_piola', 'first_piola',
                   'kirchhoff', 'slot_force', 'grid_force', 'valid'))


def _masked(cx, source, mask):
    result = cx.binary('fill', source, 0.)
    for col in range(source.shape[1]):
        cx.issue('copy_if', result.cols(col), source.cols(col), mask)
    return result


def _material(cx, gradient, enabled):
    area = emit_cross(cx, gradient.cols(3, 3), gradient.cols(6, 3))
    det = emit_dot3(cx, gradient.cols(0, 3), area)
    cx.release(area)
    zero = cx.binary('fill', det, 0.)
    positive = cx.binary('greater', det, zero)
    finite = cx.binary('lt', det, float('inf'))
    cx.issue('mul', positive, positive, finite)
    cx.issue('mul', positive, positive, enabled)
    _release(cx, det, zero, finite)
    cx.issue('copy', cx.fields['valid'], positive)
    return positive, _masked(cx, gradient, positive)


def _elastic(cx, gradient, transpose, valid):
    strain = emit_mat_mat(cx, transpose, gradient)
    for col in (0, 4, 8):
        cx.issue('offset', strain.cols(col), strain.cols(col), -1.)
    trace = cx.binary('add', strain.cols(0), strain.cols(4))
    cx.issue('add', trace, trace, strain.cols(8))
    cx.issue('scale', trace, trace, .5)
    lame = cx.select(valid, cx.fields['lame_lambda'], 0.)
    shear = cx.select(valid, cx.fields['shear_modulus'], 0.)
    cx.issue('mul', trace, trace, lame)
    second = _scale(cx, shear, strain)
    _release(cx, strain, lame, shear)
    for col in (0, 4, 8):
        cx.issue('add', second.cols(col), second.cols(col), trace)
    cx.release(trace)
    first = emit_mat_mat(cx, gradient, second)
    cx.release(second)
    return first


def _fibers(cx, gradient, volume, valid):
    fields = cx.fields
    fiber = fields['fiber_piola']
    cx.issue('fill', fiber, fiber, 0.)
    for group in range(fields['stretch'].shape[1]):
        start = 3 * group
        reference = _masked(cx, fields['reference_direction'].cols(start, 3), valid)
        axis, norm = emit_normalize3(cx, reference)
        _release(cx, reference, norm)
        mapped = emit_mat_vec(cx, gradient, axis)
        unit, length = emit_normalize3(cx, mapped)
        cx.release(mapped)
        current = _masked(cx, unit, valid)
        cx.release(unit)
        cx.issue('copy', fields['current_direction'].cols(start, 3), current)
        cx.issue('copy', fields['stretch'].cols(group), length)
        threshold = cx.select(valid, fields['stretch_threshold'].cols(group), 1.)
        active = cx.binary('greater', length, threshold)
        cx.issue('sub', length, length, threshold)
        extension = cx.select(active, length, 0.)
        _release(cx, active, length, threshold)
        tension = cx.select(valid, fields['stiffness'].cols(group), 0.)
        cx.issue('mul', tension, tension, extension)
        energy = fields['fiber_energy'].cols(group)
        cx.issue('scale', energy, volume, .5)
        cx.issue('mul', energy, energy, tension)
        cx.issue('mul', energy, energy, extension)
        weighted = _scale(cx, tension, axis)
        _release(cx, tension, extension, axis)
        for row in range(3):
            term = _scale(cx, current.cols(row), weighted)
            target = fiber.cols(3 * row, 3)
            cx.issue('add', target, target, term)
            cx.release(term)
        _release(cx, weighted, current)


def _scatter(cx, base, extra, volume, valid):
    fields = cx.fields
    indices, force, grid = fields['node_index'], fields['slot_force'], fields['grid_force']
    negative = cx.binary('scale', volume, -1.)
    for slot in range(indices.shape[1]):
        active = cx.binary('mul', valid, fields['neighbor_valid'].cols(slot))
        direction = _masked(cx, fields['weight_gradient'].cols(3 * slot, 3), active)
        cx.release(active)
        target = force.cols(3 * slot, 3)
        for stress in (base, extra):
            response = emit_mat_vec(cx, stress, direction)
            contribution = _scale(cx, negative, response)
            if stress is base:
                cx.issue('copy', target, contribution)
            else:
                cx.issue('add', target, target, contribution)
            _release(cx, response, contribution)
        cx.release(direction)
    cx.release(negative)
    for node in range(grid.shape[0]):
        owner = cx.binary('ge', indices, node)
        upper = cx.binary('le', indices, node)
        cx.issue('mul', owner, owner, upper)
        cx.release(upper)
        terms = cx.temp(*indices.shape)
        for component in range(3):
            for slot in range(indices.shape[1]):
                cx.issue('mul', terms.cols(slot), owner.cols(slot), force.cols(3 * slot + component))
            dest = grid.rows(node, 1).cols(component)
            cx.ops.append(('sum_slots', dest.ref(), terms.ref(), None))
            cx.instructions['Vector'] += 1
        _release(cx, terms, owner)


def emit(cx, model=None, constants=()):
    fields = cx.fields
    valid, gradient = _material(cx, fields['deformation_gradient'], fields['particle_valid'])
    volume = cx.select(valid, fields['reference_volume'], 0.)
    transpose = emit_mat_t(cx, gradient)
    first = _elastic(cx, gradient, transpose, valid)
    _fibers(cx, gradient, volume, valid)
    cx.release(gradient)
    cx.issue('add', fields['first_piola'], first, fields['fiber_piola'])
    base = emit_mat_mat(cx, first, transpose)
    extra = emit_mat_mat(cx, fields['fiber_piola'], transpose)
    _release(cx, first, transpose)
    cx.issue('add', fields['kirchhoff'], base, extra)
    _scatter(cx, base, extra, volume, valid)
    _release(cx, base, extra, volume, valid)


def execute_ops(slots, ops):
    for instruction in ops:
        op, dest, source, _ = instruction
        if op == 'sum_slots':
            nisa.tensor_reduce(dst=_conv._view(slots, dest), data=_conv._view(slots, source),
                               op=nl.add, axis=(2, 3), engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def build(m=None, G=1, *, nparticle, nfamily, nslot, nnode):
    """Build for fixed positive capacities; all material and slot data are runtime inputs."""
    if any(type(size) is not int or size < 1 for size in (nparticle, nfamily, nslot, nnode)):
        raise ValueError('expected positive particle, family, slot and node counts')
    cx = _conv.Context(G)
    widths = (9, 1, 1, 1, 3*nfamily, nfamily, nfamily, nslot, 3*nslot, 1, nslot,
              3*nfamily, nfamily, nfamily, 9, 9, 9, 3*nslot, 3, 1)
    names = BINDING.reads + BINDING.writes
    integers = ('node_index', 'particle_valid', 'neighbor_valid', 'valid')
    for name, width in zip(names, widths, strict=True):
        rows = nnode if name == 'grid_force' else nparticle
        cx.fields[name] = cx.temp(rows, width, nl.int32 if name in integers else nl.float32)
    emit(cx)
    cx.instructions['DMA'] = len(names)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)

    @nki.jit
    def kernel(deformation_gradient, reference_volume, lame_lambda, shear_modulus, reference_direction,
               stretch_threshold, stiffness, node_index, weight_gradient, particle_valid, neighbor_valid):
        slots = [nl.ndarray(shape, dtypes[idx], buffer=nl.sbuf) for idx, shape in enumerate(shapes)]
        for idx, source in enumerate((deformation_gradient, reference_volume, lame_lambda, shear_modulus,
                                      reference_direction, stretch_threshold, stiffness, node_index,
                                      weight_gradient, particle_valid, neighbor_valid)):
            nisa.dma_copy(dst=slots[idx], src=source)
        execute_ops(slots, ops)
        result = []
        for idx in outputs:
            out = nl.ndarray(shapes[idx], dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[idx])
            result.append(out)
        return tuple(result)

    types = tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(types)], types)
