"""Dynamic APIC angular ledger. Each output packs the fields of the NumPy reference in declaration order."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.types import Binding

BINDING = Binding('mpm_angular_ledger',
                  ('position', 'mass', 'velocity', 'affine', 'valid', 'material', 'node_index', 'weight',
                   'neighbor_valid', 'node_position', 'grid_before', 'grid_after', 'reference', 'external_impulse',
                   'reference_after'), ('particle', 'by_material', 'total'))


def _op(cx, kind, target, source, arg=None):
    cx.ops.append((kind, target.ref(), source.ref(), arg.ref() if isinstance(arg, _conv.Tile) else arg))
    if kind == 'gather':
        cx.instructions['GpSimd'] += cx.G
    else:
        cx.instructions['Vector'] += 1


def _sum_rows(cx, dest, source):
    count = dest.shape[0]
    cx.issue('copy', dest, source.rows(0, count))
    for start in range(count, source.shape[0], count):
        cx.issue('add', dest, dest, source.rows(start, count))


def _moments(cx, first):
    fields = cx.fields
    mass, weight = fields['mass'], fields['weight']
    count, width = weight.shape
    nodes = fields['node_position']
    positive = cx.temp(count, 1)
    _op(cx, 'positive', positive, mass)
    enabled = cx.select(fields['valid'], positive, 0.)
    cx.release(positive)
    positive = cx.temp(count, width)
    _op(cx, 'positive', positive, weight)
    neighbors = cx.select(fields['neighbor_valid'], positive, 0.)
    cx.release(positive)
    active = cx.temp(count, width)
    cx.issue('fill', active, active, 0.)
    _op(cx, 'masked', active, neighbors, enabled)
    _math._release(cx, neighbors, enabled)
    safe = cx.temp(count, width, nl.int32)
    cx.issue('fill', safe, safe, 0)
    cx.issue('copy_if', safe, fields['node_index'], active)
    amount = cx.select(active, weight, 0.)
    _op(cx, 'scale_rows', amount, amount, mass)
    support = cx.temp(count, 1)
    cx.issue('sum_cols', support, active)
    supported = cx.temp(count, 1)
    cx.issue('sum_cols', supported, amount)
    table = cx.temp(nodes.shape[0], 1)
    delta = []
    for axis in range(3):
        cx.issue('copy', table, nodes.cols(axis))
        component = cx.temp(count, width)
        _op(cx, 'gather', component, table, safe)
        _op(cx, 'subtract', component, component, fields['position'].cols(axis))
        delta.append(cx.select(active, component, 0.))
        cx.release(component)
    _math._release(cx, table, safe, active)
    second = cx.temp(count, 9)
    for row in range(3):
        weighted = cx.binary('mul', amount, delta[row])
        cx.issue('sum_cols', first.cols(row), weighted)
        for col in range(3):
            product = cx.binary('mul', weighted, delta[col])
            cx.issue('sum_cols', second.cols(3 * row + col), product)
            cx.release(product)
        cx.release(weighted)
    _math._release(cx, amount, *delta)
    return support, supported, second


def _particles(cx):
    fields = cx.fields
    out = cx.temp(*fields['particle'].shape)
    count = out.shape[0]
    first = out.cols(0, 3)
    support, supported, second = _moments(cx, first)
    moment = _math.emit_mat_mat(cx, fields['affine'], second)
    cx.release(second)
    cx.issue('copy', out.cols(3, 9), moment)
    momentum, orbital, spin, offset, angular = (out.cols(col, 3) for col in range(12, 27, 3))
    for axis, (left, right) in enumerate(((7, 5), (2, 6), (3, 1))):
        cx.issue('sub', spin.cols(axis), moment.cols(left), moment.cols(right))
    cx.release(moment)
    arm = cx.temp(count, 3)
    _op(cx, 'subtract', arm, fields['position'], fields['reference'])
    linear = _math._scale(cx, supported, fields['velocity'])
    cx.release(supported)
    drift = _math.emit_mat_vec(cx, fields['affine'], first)
    cx.issue('add', momentum, linear, drift)
    orbit = _math.emit_cross(cx, arm, linear)
    cx.issue('copy', orbital, orbit)
    _math._release(cx, orbit, linear)
    translation = _math.emit_cross(cx, first, fields['velocity'])
    rotation = _math.emit_cross(cx, arm, drift)
    cx.issue('add', offset, translation, rotation)
    _math._release(cx, translation, rotation, arm, drift)
    cx.issue('add', angular, orbital, spin)
    cx.issue('add', angular, angular, offset)
    cx.issue('fill', fields['particle'], fields['particle'], 0.)
    _op(cx, 'masked', fields['particle'], out, support)
    _math._release(cx, out, support)


def emit(cx):
    fields = cx.fields
    _particles(cx)
    particle, grouped = fields['particle'], fields['by_material']
    phases = grouped.shape[0]
    mask = cx.temp(particle.shape[0], 1)
    selected = cx.temp(particle.shape[0], 15)
    for phase in range(phases):
        _op(cx, 'phase', mask, fields['material'], phase)
        cx.issue('fill', selected, selected, 0.)
        _op(cx, 'masked', selected, particle.cols(12, 15), mask)
        _sum_rows(cx, grouped.rows(phase, 1).cols(0, 15), selected)
    _math._release(cx, mask, selected)
    before, after = fields['grid_before'], fields['grid_after']
    _sum_rows(cx, grouped.cols(15, 3), before)
    _sum_rows(cx, grouped.cols(18, 3), after)
    nodes = fields['node_position']
    arm = cx.temp(*before.shape)
    change = cx.binary('sub', after, before)
    for reference, vectors in (('reference', ((21, before),)), ('reference_after', ((24, after), (30, change)))):
        relative = cx.temp(*nodes.shape)
        _op(cx, 'subtract', relative, nodes, fields[reference])
        for node in range(nodes.shape[0]):
            _op(cx, 'repeat', arm.rows(node * phases, phases), relative.rows(node, 1))
        cx.release(relative)
        for col, vector in vectors:
            angular = _math.emit_cross(cx, arm, vector)
            _sum_rows(cx, grouped.cols(col, 3), angular)
            cx.release(angular)
    _math._release(cx, arm, change)
    cx.issue('sub', grouped.cols(27, 3), grouped.cols(21, 3), grouped.cols(12, 3))
    cx.issue('sub', grouped.cols(33, 3), grouped.cols(30, 3), fields['external_impulse'])
    _sum_rows(cx, fields['total'], grouped)


def execute_ops(slots, ops):
    for instruction in ops:
        kind, dest, source, arg = instruction
        target, data = _conv._view(slots, dest), _conv._view(slots, source)
        if kind == 'gather':
            index = _conv._view(slots, arg).view(nl.uint32)
            for group in range(target.shape[1]):
                nisa.nc_n_gather(dst=target[:, group, :, :], data=data[:, group, :, 0], indices=index[:, group, :, :])
        elif kind == 'masked':
            mask = _conv._view(slots, arg).view(nl.uint32).broadcast(3, target.shape[3])
            nisa.tensor_copy_predicated(dst=target, src=data, predicate=mask)
        elif kind == 'repeat':
            nisa.tensor_copy(dst=target, src=data.broadcast(2, target.shape[2]), engine=nisa.vector_engine)
        elif kind == 'positive':
            nisa.tensor_scalar(dst=target, data=data, op0=nl.greater, operand0=0., engine=nisa.vector_engine)
        elif kind == 'phase':
            nisa.tensor_scalar(dst=target, data=data, op0=nl.equal, operand0=arg, engine=nisa.vector_engine)
        elif kind in ('subtract', 'scale_rows'):
            other = _conv._view(slots, arg)
            if other.shape[2] != target.shape[2]:
                other = other.broadcast(2, target.shape[2])
            if other.shape[3] != target.shape[3]:
                other = other.broadcast(3, target.shape[3])
            func = nl.subtract if kind == 'subtract' else nl.multiply
            nisa.tensor_tensor(dst=target, data1=data, data2=other, op=func, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def build(m=None, G=1, *, nparticle, nneighbor, nnode, nmaterial):
    """Bind dimensions only. Active indices must be in range; supply both reference tiles."""
    sizes = nparticle, nneighbor, nnode, nmaterial
    if any(type(size) is not int or size < 1 for size in sizes):
        raise ValueError('expected positive particle, neighbor, node and material counts')
    if m is not None:
        return m.cache((__name__, G, *sizes), lambda: build(G=G, nparticle=nparticle, nneighbor=nneighbor,
                                                            nnode=nnode, nmaterial=nmaterial))
    cx = _conv.Context(G)
    scalar, vector, stencil = (nparticle, 1), (nparticle, 3), (nparticle, nneighbor)
    grid = (nnode * nmaterial, 3)
    tails = (vector, scalar, vector, (nparticle, 9), scalar, scalar, stencil, stencil, stencil, (nnode, 3),
             grid, grid, (1, 3), (nmaterial, 3), (1, 3))
    integers = ('valid', 'material', 'node_index', 'neighbor_valid')
    for name, tail in zip(BINDING.reads, tails, strict=True):
        cx.fields[name] = cx.temp(*tail, dtype=nl.int32 if name in integers else nl.float32)
    for name, tail in zip(BINDING.writes, ((nparticle, 27), (nmaterial, 36), (1, 36)), strict=True):
        cx.fields[name] = cx.temp(*tail)
    emit(cx)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    results = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(tails) + len(results)

    @nki.jit
    def kernel(position, mass, velocity, affine, valid, material, node_index, weight, neighbor_valid,
               node_position, grid_before, grid_after, reference, external_impulse, reference_after):
        inputs = (position, mass, velocity, affine, valid, material, node_index, weight, neighbor_valid,
                  node_position, grid_before, grid_after, reference, external_impulse, reference_after)
        slots = [nl.ndarray(shape, dtype=types[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[num], src=source)
        execute_ops(slots, ops)
        outputs = [nl.ndarray(shapes[num], dtype=nl.float32, buffer=nl.shared_hbm) for num in results]
        for index, num in enumerate(results):
            nisa.dma_copy(dst=outputs[index], src=slots[num])
        return outputs[0], outputs[1], outputs[2]

    dtypes = tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(tails)], dtypes)
