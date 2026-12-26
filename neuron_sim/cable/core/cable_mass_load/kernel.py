"""Reference mass and current distributed load on a static directed cable graph."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import emit_dot3
from neuron_sim.cable.core.cable_bending_geometry.kernel import _rescale
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding, make_data_class


class CableMassLoad(NamedTuple):
    node_mass: np.ndarray
    inv_mass: np.ndarray
    body_force: np.ndarray
    distributed_force: np.ndarray
    node_force: np.ndarray
    support_load: np.ndarray


BINDING = Binding('cable_mass_load', ('reference_position', 'position', 'density', 'edge_load', 'endpoint_load',
                                     'acceleration', 'fixed'), CableMassLoad._fields)
_CableData = make_data_class(BINDING.reads + BINDING.writes)


def _length(cx, position, starts, ends):
    delta = _conv.gather_static(cx, position, ends)
    origin = _conv.gather_static(cx, position, starts)
    cx.issue('sub', delta, delta, origin)
    cx.release(origin)
    undo = _rescale(cx, delta)
    squared = emit_dot3(cx, delta, delta)
    cx.release(delta)
    zero = cx.binary('fill', squared, 0.)
    positive = cx.binary('greater', squared, zero)
    cx.release(zero)
    finite = cx.binary('le', squared, float(np.finfo(np.float32).max))
    cx.issue('mul', finite, finite, positive)
    safe = cx.select(finite, squared, 1.)
    inverse = emit_rsqrt(cx, safe)
    cx.issue('mul', squared, squared, inverse)
    cx.issue('mul', squared, squared, undo)
    for tile in (undo, safe, inverse, finite):
        cx.release(tile)
    return squared, positive


def _integrate(cx, position, starts, ends, left, right, target, constant=None):
    length, active = _length(cx, position, starts, ends)
    if constant is not None:
        left = cx.binary('add', left, constant)
        right = cx.binary('add', right, constant)
    total = cx.binary('add', left, right)
    contributions = []
    for value in (left, right):
        part = cx.binary('add', value, total)
        for axis in range(part.shape[1]):
            column = part.cols(axis)
            cx.issue('mul', column, column, length)
            if constant is not None:
                selected = cx.select(active, column, 0.)
                cx.issue('copy', column, selected)
                cx.release(selected)
        cx.issue('scale', part, part, 1. / 6.)
        contributions.append(part)
    for edge, nodes in enumerate(zip(starts, ends, strict=True)):
        for node, part in zip(nodes, contributions, strict=True):
            row = target.rows(node, 1)
            cx.issue('add', row, row, part.rows(edge, 1))
    for tile in (length, active, total, *contributions):
        cx.release(tile)
    if constant is not None:
        for tile in (left, right):
            cx.release(tile)


def emit(cx, starts, ends):
    fields = cx.fields
    nnode = fields['position'].shape[0]
    mass = cx.temp(nnode, 1)
    distributed = cx.temp(nnode, 3)
    cx.issue('fill', mass, mass, 0.)
    cx.issue('fill', distributed, distributed, 0.)
    if starts:
        density = fields['density']
        loads = fields['endpoint_load']
        _integrate(cx, fields['reference_position'], starts, ends, density.cols(0), density.cols(1), mass)
        _integrate(cx, fields['position'], starts, ends, loads.cols(0, 3), loads.cols(3, 3), distributed,
                   fields['edge_load'])

    zero = cx.binary('fill', mass, 0.)
    movable = cx.binary('greater', mass, zero)
    cx.issue('copy_if', movable, zero, fields['fixed'])
    safe = cx.select(movable, mass, 1.)
    inverse = emit_recip(cx, safe)
    cx.issue('mul', inverse, inverse, movable)
    for tile in (zero, movable, safe):
        cx.release(tile)
    body = cx.temp(nnode, 3)
    for axis in range(3):
        cx.issue('mul_rows', body.cols(axis), mass, fields['acceleration'].cols(axis))
    force = cx.binary('add', body, distributed)
    support = cx.binary('fill', force, 0.)
    for axis in range(3):
        cx.issue('copy_if', support.cols(axis), force.cols(axis), fields['fixed'])
    fields.update(node_mass=mass, inv_mass=inverse, body_force=body, distributed_force=distributed,
                  node_force=force, support_load=support)


def build(nnode, edges, G=1):
    """Specialize the graph, allowing parallel edges, branches and repeated IDs."""
    if edges.ndim != 2 or edges.shape[1] != 2 or not np.issubdtype(edges.dtype, np.integer):
        raise ValueError('expected integer edges of shape (nedge, 2)')
    starts, ends = edges.T.tolist()
    if nnode < 0 or any(node < 0 or node >= nnode for node in starts + ends):
        raise ValueError('node index out of range')
    cx = _conv.Context(G)
    count = max(1, len(edges))
    sizes = ((nnode, 3), (nnode, 3), (count, 2), (count, 3), (count, 6), (1, 3), (nnode, 1))
    for name, size in zip(BINDING.reads, sizes, strict=True):
        cx.fields[name] = cx.temp(*size, nl.int32 if name == 'fixed' else nl.float32)
    emit(cx, starts, ends)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(sizes) + len(outputs)

    @nki.jit
    def kernel(reference_position, position, density, edge_load, endpoint_load, acceleration, fixed):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (reference_position, position, density, edge_load, endpoint_load, acceleration, fixed)
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(sizes)], (np.float32,) * 6 + (np.int32,))


def _data(reference_position, position, edges, density, edge_load=0, endpoint_load=0, acceleration=0, fixed=False):
    nenv, nnode, _ = position.shape
    nodes = (nenv, nnode)
    segments = (nenv, len(edges))

    def field(value, shape):
        return np.broadcast_to(np.asarray(value, dtype=np.float32), shape)

    fixed = np.broadcast_to(fixed, nodes)
    if fixed.dtype != np.bool_:
        raise ValueError('expected a boolean fixed mask')
    if np.ndim(density) < 3:
        density = field(density, segments)[..., None]
    density = field(density, (*segments, 2))
    if any(not 0 <= value < np.inf for value in density.flat):
        raise ValueError('density must be finite and nonnegative')
    edge_load = field(edge_load, (*segments, 3))
    endpoint_load = field(endpoint_load, (*segments, 2, 3))
    if not len(edges):
        density, edge_load, endpoint_load = (np.zeros((nenv, 1, width), np.float32) for width in (2, 3, 6))
    return _CableData(nenv, position.dtype, field(reference_position, position.shape), position, density, edge_load,
                      endpoint_load, field(acceleration, (nenv, 3)), fixed, np.empty(nodes, np.float32),
                      np.empty(nodes, np.float32), *(np.empty_like(position) for _ in range(4)))


def run(reference_position, position, edges, density, edge_load=0, endpoint_load=0, acceleration=0, fixed=False):
    """Simulate float32 arrays with the same runtime broadcasting contract."""
    if position.ndim != 3 or position.shape[-1] != 3 or position.dtype != np.float32:
        raise ValueError('expected float32 positions of shape (nenv, nnode, 3)')
    kernel = build(position.shape[1], edges)
    data = _data(reference_position, position, edges, density, edge_load, endpoint_load, acceleration, fixed)
    result = kernel.simulate(data) if position.size else data
    return CableMassLoad(*(getattr(result, name) for name in BINDING.writes))
