"""Two material directions per directed cable hinge, with static node reduction."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import _release, _scale, emit_cross, emit_dot3
from neuron_sim.cable.core.cable_bending_geometry.kernel import _normalize, _rescale
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding, make_data_class


class CableAnisotropicBending(NamedTuple):
    curvature: np.ndarray
    energy: np.ndarray
    force_start: np.ndarray
    force_middle: np.ndarray
    force_end: np.ndarray
    node_force: np.ndarray
    hinge_valid: np.ndarray


BINDING = Binding('cable_anisotropic_bending', ('position', 'frame', 'stiffness', 'rest_curvature'),
                  CableAnisotropicBending._fields)
_CableData = make_data_class(BINDING.reads + BINDING.writes)


def _collinear(cx, left, right):
    cross = emit_cross(cx, left, right)
    squared = emit_dot3(cx, cross, cross)
    cx.release(cross)
    cx.issue('le', squared, squared, (4 * float(np.finfo(np.float32).eps)) ** 2)
    return squared


def _gradient(cx, nodes, before, after):
    axes = []
    for offset in (0, 3):
        axis = _conv.gather_static(cx, cx.fields['frame'].cols(offset, 3), nodes)
        cx.release(_rescale(cx, axis))
        _release(cx, *_normalize(cx, axis, 0.))
        axes.append(axis)

    folded = _collinear(cx, before, after)
    cosine = emit_dot3(cx, before, after)
    cx.issue('le', cosine, cosine, 0.)
    cx.issue('mul', folded, folded, cosine)
    collinear = _collinear(cx, *axes)
    cx.issue('add', folded, folded, collinear)
    valid = cx.binary('le', folded, 0.)
    _release(cx, folded, cosine, collinear)
    _conv.scatter_static(cx, cx.fields['hinge_valid'], nodes, valid)

    delta = cx.binary('sub', after, before)
    change = _conv.gather_static(cx, cx.fields['rest_curvature'], nodes)
    for index, axis in enumerate(axes):
        projection = emit_dot3(cx, axis, delta)
        cx.issue('mul', projection, projection, valid)
        _conv.scatter_static(cx, cx.fields['curvature'].cols(index), nodes, projection)
        component = change.cols(index)
        cx.issue('sub', component, projection, component)
        cx.issue('mul', component, component, valid)
        cx.release(projection)
    _release(cx, delta, valid)
    moment = _conv.gather_static(cx, cx.fields['stiffness'], nodes)
    cx.issue('mul', moment, moment, change)
    cx.issue('mul', change, change, moment)
    energy = cx.binary('add', change.cols(0), change.cols(1))
    cx.issue('scale', energy, energy, .5)
    _conv.scatter_static(cx, cx.fields['energy'], nodes, energy)
    _release(cx, change, energy)
    for index, axis in enumerate(axes):
        for col in range(3):
            cx.issue('mul', axis.cols(col), axis.cols(col), moment.cols(index))
    cx.issue('add', axes[0], axes[0], axes[1])
    _release(cx, moment, axes[1])
    return axes[0]


def _endpoint(cx, gradient, tangent, inverse, indices):
    parallel = emit_dot3(cx, gradient, tangent)
    force = _scale(cx, parallel, tangent)
    _release(cx, parallel, tangent)
    cx.issue('sub', force, force, gradient)
    factor = _conv.gather_static(cx, inverse, indices)
    for col in range(3):
        cx.issue('mul', force.cols(col), force.cols(col), factor)
    cx.release(factor)
    return force


def emit(cx, starts, ends):
    """Emit all hinges together; each endpoint scatter is injective."""
    position = cx.fields['position']
    for name, width in zip(BINDING.writes, (2, 1, 3, 3, 3, 3, 1), strict=True):
        tile = cx.temp(position.shape[0], width, nl.int32 if name == 'hinge_valid' else nl.float32)
        cx.issue('fill', tile, tile, 0.)
        cx.fields[name] = tile
    incoming = {node: index for index, node in enumerate(ends)}
    outgoing = {node: index for index, node in enumerate(starts)}
    nodes = [node for node in incoming if node in outgoing]
    if not nodes:
        return
    left = [incoming[node] for node in nodes]
    right = [outgoing[node] for node in nodes]
    tangent = _conv.gather_static(cx, position, ends)
    origin = _conv.gather_static(cx, position, starts)
    cx.issue('sub', tangent, tangent, origin)
    cx.release(origin)
    undo = _rescale(cx, tangent)
    length, valid = _normalize(cx, tangent, 0.)
    cx.issue('mul', length, length, undo)
    inverse = emit_recip_or(cx, length, valid, 0.)
    _release(cx, length, valid, undo)
    before = _conv.gather_static(cx, tangent, left)
    after = _conv.gather_static(cx, tangent, right)
    cx.release(tangent)
    gradient = _gradient(cx, nodes, before, after)
    start = _endpoint(cx, gradient, before, inverse, left)
    end = _endpoint(cx, gradient, after, inverse, right)
    _release(cx, gradient, inverse)
    middle = cx.binary('add', start, end)
    cx.issue('neg', middle, middle)
    for name, force in (('force_start', start), ('force_middle', middle), ('force_end', end)):
        _conv.scatter_static(cx, cx.fields[name], nodes, force)
    total = cx.fields['node_force']
    _conv.scatter_static(cx, total, nodes, middle)
    _conv.scatter_add_static(cx, total, [starts[index] for index in left], start)
    _conv.scatter_add_static(cx, total, [ends[index] for index in right], end)
    _release(cx, start, end, middle)


def build(nnode, edges, G=1):
    if edges.ndim != 2 or edges.shape[1] != 2 or not np.issubdtype(edges.dtype, np.integer):
        raise ValueError('expected integer edges of shape (nedge, 2)')
    starts, ends = edges.T.tolist()
    for indices in (starts, ends):
        if any(node < 0 or node >= nnode for node in indices):
            raise ValueError('node index out of range')
        if len(set(indices)) != len(indices):
            raise ValueError('a cable node can have at most one incoming and one outgoing edge')
    cx = _conv.Context(G)
    for name, width in zip(BINDING.reads, (3, 6, 2, 2), strict=True):
        cx.fields[name] = cx.temp(nnode, width)
    emit(cx, starts, ends)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(position, frame, stiffness, rest_curvature):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((position, frame, stiffness, rest_curvature)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.slot_bytes, kernel, shapes[:len(BINDING.reads)])


def run(position, edges, frame, stiffness, rest_curvature=0):
    """Simulate two-axis bending with broadcast material inputs and float32 positions."""
    if position.ndim != 3 or position.shape[-1] != 3 or position.dtype != np.float32:
        raise ValueError('expected float32 positions of shape (nenv, nnode, 3)')
    shape = position.shape[:2]
    frame = np.broadcast_to(np.asarray(frame, np.float32), (*shape, 2, 3))
    stiffness = np.broadcast_to(np.asarray(stiffness, np.float32), (*shape, 2))
    rest = np.broadcast_to(np.asarray(rest_curvature, np.float32), (*shape, 2))
    if any(not 0 <= value < np.inf for value in stiffness.flat):
        raise ValueError('expected finite nonnegative bending stiffness')
    if not np.isfinite(frame).all() or not np.isfinite(rest).all():
        raise ValueError('expected finite frame and rest curvature')
    data = _CableData(shape[0], position.dtype, position, frame, stiffness, rest,
                      np.empty_like(rest), np.empty(shape, np.float32),
                      *(np.empty_like(position) for _ in range(4)), np.empty(shape, bool))
    kernel = build(shape[1], edges)
    result = kernel.simulate(data) if position.size else data
    return CableAnisotropicBending(*(getattr(result, name) for name in BINDING.writes))
