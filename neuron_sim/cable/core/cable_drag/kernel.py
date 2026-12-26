"""Current-frame anisotropic cable drag with static connectivity."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import emit_dot3
from neuron_sim.cable.core.cable_bending_geometry.kernel import _normalize, _rescale
from neuron_sim.types import Binding, make_data_class


class CableDrag(NamedTuple):
    edge_force: np.ndarray
    node_force: np.ndarray
    dissipation_power: np.ndarray


BINDING = Binding('cable_drag', ('position', 'velocity', 'flow', 'axial_drag', 'transverse_drag'), CableDrag._fields)
_CableData = make_data_class(BINDING.reads + BINDING.writes)


def _weight(cx, vector, factor):
    for axis in range(3):
        column = vector.cols(axis)
        cx.issue('mul', column, column, factor)


def _split(cx, relative, indices, tangent):
    transverse = _conv.gather_static(cx, relative, indices)
    speed = emit_dot3(cx, transverse, tangent)
    axial = cx.binary('copy', tangent)
    _weight(cx, axial, speed)
    cx.release(speed)
    cx.issue('sub', transverse, transverse, axial)
    return axial, transverse


def _loss(cx, left, right, coefficient, sixth):
    total = cx.binary('add', left, right)
    squares = emit_dot3(cx, left, left)
    for vector in (right, total):
        term = emit_dot3(cx, vector, vector)
        cx.issue('add', squares, squares, term)
        cx.release(term)
    cx.release(total)
    cx.issue('mul', squares, squares, sixth)
    cx.issue('mul', squares, squares, coefficient)
    return squares


def emit(cx, starts, ends):
    fields = cx.fields
    position = fields['position']
    nodes = cx.temp(*position.shape)
    cx.issue('fill', nodes, nodes, 0.)
    fields['node_force'] = nodes
    if not starts:
        return

    tangent = _conv.gather_static(cx, position, ends)
    origin = _conv.gather_static(cx, position, starts)
    cx.issue('sub', tangent, tangent, origin)
    cx.release(origin)
    undo = _rescale(cx, tangent)
    sixth, valid = _normalize(cx, tangent, 0.)
    cx.release(valid)
    cx.issue('mul', sixth, sixth, undo)
    cx.release(undo)
    cx.issue('scale', sixth, sixth, 1. / 6.)

    relative = cx.binary('sub', fields['velocity'], fields['flow'])
    left = _split(cx, relative, starts, tangent)
    right = _split(cx, relative, ends, tangent)
    cx.release(relative)
    cx.release(tangent)
    parallel, normal = fields['axial_drag'], fields['transverse_drag']
    power = _loss(cx, left[0], right[0], parallel, sixth)
    loss = _loss(cx, left[1], right[1], normal, sixth)
    cx.issue('add', power, power, loss)
    cx.release(loss)
    fields['dissipation_power'] = power

    for axial, transverse in (left, right):
        _weight(cx, axial, parallel)
        _weight(cx, transverse, normal)
        cx.issue('add', axial, axial, transverse)
        cx.release(transverse)
    total = cx.binary('add', left[0], right[0])
    cx.issue('neg', sixth, sixth)
    for indices, load in ((starts, left[0]), (ends, right[0])):
        cx.issue('add', load, load, total)
        _weight(cx, load, sixth)
        _conv.scatter_add_static(cx, nodes, indices, load)
    cx.issue('add', total, left[0], right[0])
    fields['edge_force'] = total
    for tile in (sixth, left[0], right[0]):
        cx.release(tile)


def build(nnode, edges, G=1):
    """Only the node count and directed edge table are static."""
    if edges.ndim != 2 or edges.shape[1] != 2 or not np.issubdtype(edges.dtype, np.integer):
        raise ValueError('expected integer edges of shape (nedge, 2)')
    starts, ends = edges.T.tolist()
    if nnode < 0 or any(not 0 <= node < nnode for indices in (starts, ends) for node in indices):
        raise ValueError('node index out of range')
    cx = _conv.Context(G)
    reads = BINDING.reads if len(edges) else ('position',) if nnode else ()
    for name in reads:
        cx.fields[name] = cx.temp(len(edges), 1) if name.endswith('_drag') else cx.temp(nnode, 3)
    if nnode:
        emit(cx, starts, ends)
    writes = tuple(name for name in BINDING.writes if name in cx.fields)
    outputs = tuple(cx.fields[name].slot for name in writes)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(reads) + len(writes)

    def launch(args):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    @nki.jit
    def kernel(position, velocity, flow, axial_drag, transverse_drag):
        return launch((position, velocity, flow, axial_drag, transverse_drag))

    # no edges: the program reads the positions alone, or nothing when there are no nodes
    @nki.jit
    def isolated(position=None):
        return launch((position,)[:len(reads)])

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel if len(edges) else isolated, shapes[:len(reads)], (), reads, writes)


def _data(position, velocity, edges, flow, axial_drag, transverse_drag):
    if position.ndim != 3 or position.shape[-1] != 3 or position.dtype != np.float32:
        raise ValueError('expected float32 positions of shape (nenv, nnode, 3)')
    if velocity.shape != position.shape or velocity.dtype != position.dtype:
        raise ValueError('velocity must match position shape and dtype')
    shape = (len(position), len(edges))
    flow = np.broadcast_to(np.asarray(flow, np.float32), position.shape)

    def coefficient(value):
        field = np.broadcast_to(np.asarray(value, np.float32), shape)
        if any(not 0 <= value < np.inf for value in field.flat):
            raise ValueError('drag coefficients must be finite and nonnegative')
        return field

    return _CableData(len(position), position.dtype, position, velocity, flow, coefficient(axial_drag),
                      coefficient(transverse_drag), np.empty((*shape, 3), np.float32), np.empty_like(position),
                      np.empty(shape, np.float32))


def run(position, velocity, edges, flow, axial_drag, transverse_drag) -> CableDrag:
    data = _data(position, velocity, edges, flow, axial_drag, transverse_drag)
    result = build(position.shape[1], edges).simulate(data)
    return CableDrag(*(getattr(result, name) for name in BINDING.writes))
