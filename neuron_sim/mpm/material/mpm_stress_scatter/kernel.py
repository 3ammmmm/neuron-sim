"""Saint Venant–Kirchhoff response and node-owned spatial force reduction."""

from dataclasses import replace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('mpm_stress_scatter',
                  ('deformation_gradient', 'reference_volume', 'lame_lambda', 'shear_modulus',
                   'node_index', 'weight_gradient', 'particle_valid', 'neighbor_valid'),
                  ('piola', 'tau', 'slot_force', 'grid_force', 'material_valid'))
StressData = make_data_class(BINDING.reads + BINDING.writes)
# A rolled node loop carries the node in an int32 tile that the Vector engine increments in float32.
ROLL_LIMIT = 1 << 24


def _masked_columns(cx, source, mask):
    result = cx.temp(*source.shape)
    cx.issue('fill', result, result, 0.)
    for col in range(source.shape[1]):
        cx.issue('copy_if', result.cols(col), source.cols(col), mask)
    return result


def _material(cx):
    fields = cx.fields
    raw = fields['deformation_gradient']
    area = _math.emit_cross(cx, raw.cols(3, 3), raw.cols(6, 3))
    determinant = _math.emit_dot3(cx, raw.cols(0, 3), area)
    cx.release(area)
    finite = cx.binary('le', determinant, float(np.finfo(np.float32).max))
    negative = cx.binary('neg', determinant)
    positive = cx.binary('lt', negative, 0.)
    cx.release(negative)
    cx.release(determinant)
    cx.issue('mul', positive, positive, finite)
    cx.release(finite)
    valid = cx.select(fields['particle_valid'], positive, 0.)
    cx.release(positive)
    cx.issue('copy', fields['material_valid'], valid)

    gradient = _masked_columns(cx, raw, valid)
    transpose = _math.emit_mat_t(cx, gradient)
    strain = _math.emit_mat_mat(cx, transpose, gradient)
    for col in (0, 4, 8):
        cx.issue('offset', strain.cols(col), strain.cols(col), -1.)
    cx.issue('scale', strain, strain, .5)
    trace = cx.binary('add', strain.cols(0), strain.cols(4))
    cx.issue('add', trace, trace, strain.cols(8))
    lame = cx.select(valid, fields['lame_lambda'], 0.)
    shear = cx.select(valid, fields['shear_modulus'], 0.)
    cx.issue('mul', trace, trace, lame)
    cx.release(lame)
    cx.issue('scale', shear, shear, 2.)
    for col in range(9):
        component = strain.cols(col)
        cx.issue('mul', component, component, shear)
        if col % 4 == 0:
            cx.issue('add', component, component, trace)
    cx.release(trace)
    cx.release(shear)
    piola = _math.emit_mat_mat(cx, gradient, strain)
    cx.release(gradient)
    cx.release(strain)
    cx.issue('copy', fields['piola'], piola)
    tau = _math.emit_mat_mat(cx, piola, transpose)
    cx.release(piola)
    cx.release(transpose)
    cx.issue('copy', fields['tau'], tau)
    cx.release(tau)
    return valid


def _slot_forces(cx, valid):
    """Per-slot forces into ``slot_force``, and one (particles, slots) tile per axis for the node sums."""
    fields = cx.fields
    volume = cx.select(valid, fields['reference_volume'], 0.)
    cx.issue('neg', volume, volume)
    nodes = fields['node_index']
    forces = fields['slot_force']
    components = [cx.temp(*nodes.shape) for axis in range(3)]
    for slot in range(nodes.shape[1]):
        enabled = cx.select(fields['neighbor_valid'].cols(slot), valid, 0.)
        direction = _masked_columns(cx, fields['weight_gradient'].cols(3 * slot, 3), enabled)
        magnitude = cx.binary('mask_bits', direction, 0x7fffffff)
        active = cx.binary('fill', enabled, 0.)
        for axis in range(3):
            cx.issue('copy_if', active, enabled, magnitude.cols(axis))
        cx.release(enabled)
        cx.release(magnitude)
        product = _math.emit_mat_vec(cx, fields['tau'], direction)
        cx.release(direction)
        target = forces.cols(3 * slot, 3)
        cx.issue('fill', target, target, 0.)
        for axis, component in enumerate(components):
            value = product.cols(axis)
            cx.issue('mul', value, value, volume)
            cx.issue('copy_if', target.cols(axis), value, active)
            cx.issue('copy', component.cols(slot), target.cols(axis))
        cx.release(product)
        cx.release(active)
    cx.release(volume)
    cx.release(valid)
    return components


def node_sums(cx, index, streams, kind='sum_slots', *, roll=False):
    """For every grid node in order, sum each source over the slots whose node index is that node.

    ``streams`` pairs a (particles, slots) source with a target column that has one row per node.
    Unrolled, each node costs one ``xor_node`` and three instructions per stream. Rolled, the same
    instructions run in one runtime loop over the nodes, so the program no longer grows with the
    grid and every node gets bit-identical values: the same masked copy, the same reduction over the
    same (particles, slots) tile, in the same node order. ``kind`` names the reduction op of the caller
    (``sum_slots`` or ``sum_particles``); both are the same add-reduction over the whole tile.
    """
    nodes = streams[0][1].shape[0]
    other = cx.temp(*index.shape, nl.int32)
    selected = cx.temp(*index.shape)
    zeros = cx.temp(*index.shape)
    cx.issue('fill', zeros, zeros, 0.)
    if roll and 0 < nodes < ROLL_LIMIT:
        counter = cx.temp(1, 1, nl.int32)
        cx.issue('fill', counter, counter, 0)
        pairs = tuple((source.ref(), target.ref()) for source, target in streams)
        operand = (counter.ref(), selected.ref(), zeros.ref(), pairs, nodes)
        cx.ops.append(('node_loop', other.ref(), index.ref(), operand))
        cx.instructions['Vector'] += nodes * (2 + 3 * len(streams))
        cx.release(counter)
    else:
        for node in range(nodes):
            cx.ops.append(('xor_node', other.ref(), index.ref(), node))
            cx.instructions['Vector'] += 1
            for source, target in streams:
                cx.issue('copy', selected, source)
                cx.issue('copy_if', selected, zeros, other)
                cx.ops.append((kind, target.rows(node, 1).ref(), selected.ref(), None))
                cx.instructions['Vector'] += 1
    for tile in (other, zeros, selected):
        cx.release(tile)


def node_forces(cx, components, *, roll=False):
    """Reduce the per-slot force components onto ``grid_force``, then release them."""
    grid = cx.fields['grid_force']
    streams = tuple((component, grid.cols(axis)) for axis, component in enumerate(components))
    node_sums(cx, cx.fields['node_index'], streams, roll=roll)
    for tile in components:
        cx.release(tile)


def emit(cx, model=None, constants=(), *, roll=False):
    valid = _material(cx)
    node_forces(cx, _slot_forces(cx, valid), roll=roll)


def _node_loop(slots, dest, source, operand):
    """Run ``node_sums`` as a runtime loop. ``counter`` holds the node of the current iteration."""
    counter, selected, zeros, pairs, nodes = operand
    other, index, current, chosen, zero = (_conv._view(slots, ref) for ref in (dest, source, counter, selected, zeros))
    rows, width = index.shape[2], index.shape[3]
    node = current.broadcast(2, rows) if rows > 1 else current
    node = node.broadcast(3, width) if width > 1 else node
    streams = tuple((_conv._view(slots, left), _conv._view(slots, right)) for left, right in pairs)

    def body(row):
        nisa.tensor_tensor(dst=other, data1=index, data2=node, op=nl.bitwise_xor, engine=nisa.vector_engine)
        for values, target in streams:
            nisa.tensor_copy(dst=chosen, src=values, engine=nisa.vector_engine)
            nisa.tensor_copy_predicated(dst=chosen, src=zero, predicate=other.view(nl.uint32))
            nisa.tensor_reduce(dst=target[:, :, nl.ds(row, 1), :], data=chosen, op=nl.add, axis=(2, 3),
                               engine=nisa.vector_engine)
        nisa.tensor_scalar(dst=current, data=current, op0=nl.add, operand0=1, engine=nisa.vector_engine)

    nl.fori_loop(0, nodes, body, unroll=False)


def execute_ops(slots, ops):
    for instruction in ops:
        kind, dest, source, operand = instruction
        if kind == 'xor_node':
            nisa.tensor_scalar(dst=_conv._view(slots, dest), data=_conv._view(slots, source),
                               op0=nl.bitwise_xor, operand0=operand, engine=nisa.vector_engine)
        elif kind == 'sum_slots':
            nisa.tensor_reduce(dst=_conv._view(slots, dest), data=_conv._view(slots, source),
                               op=nl.add, axis=(2, 3), engine=nisa.vector_engine)
        elif kind == 'node_loop':
            _node_loop(slots, dest, source, operand)
        else:
            _conv.execute_ops(slots, (instruction,))


def build(m, G=1, *, roll=False):
    """Use MPM exchange dimensions. Active nonzero gradients require in-range nodes.

    ``roll`` runs the node reduction as a runtime loop (:func:`node_sums`); the outputs are the same bits.
    """
    count, width = m.fields['node_index'].shape
    grid = m.fields['grid_force'].shape
    if m.dtype != np.float32:
        raise TypeError('expected float32 layout')
    if not count or not width:
        raise ValueError('expected positive particle and neighbor capacities')
    cx = _conv.Context(G)
    scalar = (count, 1)
    matrix = (count, 9)
    stencil = (count, width)
    vectors = (count, width * 3)
    tails = (matrix, scalar, scalar, scalar, stencil, vectors, scalar, stencil, matrix, matrix, vectors, grid, scalar)
    for name, tail in zip(BINDING.reads + BINDING.writes, tails, strict=True):
        integer = name == 'node_index' or name.endswith('_valid')
        cx.fields[name] = cx.temp(*tail, nl.int32 if integer else nl.float32)
    emit(cx, m, roll=roll)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(tails)

    @nki.jit
    def kernel(deformation_gradient, reference_volume, lame_lambda, shear_modulus, node_index,
               weight_gradient, particle_valid, neighbor_valid):
        sources = (deformation_gradient, reference_volume, lame_lambda, shear_modulus, node_index,
                   weight_gradient, particle_valid, neighbor_valid)
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(sources):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        outputs = []
        for index in range(8, 13):
            output = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            outputs.append(output)
        return outputs[0], outputs[1], outputs[2], outputs[3], outputs[4]

    types = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:8])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:8], types)


def run(layout, deformation_gradient, reference_volume, lame_lambda, shear_modulus, node_index,
        weight_gradient, particle_valid, neighbor_valid):
    """Pack stress-scatter arrays with MPM exchange dimensions; empty axes use one disabled slot."""
    for name, value in (('particle_valid', particle_valid), ('neighbor_valid', neighbor_valid),
                        ('node_index', node_index)):
        layout.check(name, value)
    if deformation_gradient.dtype != np.float32 or weight_gradient.dtype != np.float32:
        raise TypeError('expected float32 gradients')
    if (deformation_gradient.shape != (*particle_valid.shape, 3, 3)
            or weight_gradient.shape != (*node_index.shape, 3)):
        raise ValueError('inconsistent gradient shapes')
    materials = tuple(np.broadcast_to(np.asarray(value, np.float32), particle_valid.shape)
                      for value in (reference_volume, lame_lambda, shear_modulus))
    count, width = layout.nparticle, layout.nneighbor
    if not count or not width:
        physical = replace(layout, nparticle=max(count, 1), nneighbor=max(width, 1))
        shape = (layout.nenv, physical.nparticle, physical.nneighbor)
        if not count:
            deformation_gradient = np.zeros((*shape[:2], 3, 3), np.float32)
            materials = (np.zeros(shape[:2], np.float32),) * 3
            particle_valid = np.zeros(shape[:2], bool)
        node_index = np.zeros(shape, np.int32)
        weight_gradient = np.zeros((*shape, 3), np.float32)
        neighbor_valid = np.zeros(shape, bool)
    else:
        physical = layout
    data = StressData(layout.nenv, np.float32, deformation_gradient, *materials, node_index, weight_gradient,
                      particle_valid, neighbor_valid, np.empty_like(deformation_gradient),
                      np.empty_like(deformation_gradient), np.empty_like(weight_gradient),
                      np.empty(layout.exchange['grid_force'].shape, np.float32), np.empty_like(particle_valid))
    result = build(physical).simulate(data)
    outside = (node_index < 0) | (node_index >= layout.nnode)
    if weight_gradient[outside & neighbor_valid & result.material_valid[..., None]].any():
        raise IndexError('active node index outside grid')
    return (result.piola[:, :count], result.tau[:, :count], result.slot_force[:, :count, :width],
            result.grid_force, result.material_valid[:, :count])
