"""Coupled material strains and restoring couples on directed cable chains."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.cable.core.cable_bending_geometry import kernel as geometry
from neuron_sim.runtime.conv import gather_static, scatter_add_static, scatter_static
from neuron_sim.primitives.vector_math.kernel import _release, _scale, emit_cross, emit_dot3
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_trig import emit_atan2
from neuron_sim.types import Binding, make_data_class


class CableBendTwist(NamedTuple):
    hinge_valid: np.ndarray
    strain: np.ndarray
    moment: np.ndarray
    energy: np.ndarray
    hinge_torque: np.ndarray
    edge_torque: np.ndarray
    node_torque: np.ndarray
    reaction: np.ndarray


BINDING = Binding('cable_bend_twist', ('position', 'material', 'stiffness', 'rest_strain', 'fixed'),
                  CableBendTwist._fields)
_CableData = make_data_class(BINDING.reads + BINDING.writes)
_EPS = 4 * float(np.finfo(np.float32).eps)


def _unit(cx, vector):
    cx.release(geometry._rescale(cx, vector))
    _release(cx, *geometry._normalize(cx, vector, 0.))


def _frames(cx, starts, ends):
    tangent = gather_static(cx, cx.fields['position'], ends)
    origin = gather_static(cx, cx.fields['position'], starts)
    cx.issue('sub', tangent, tangent, origin)
    cx.release(origin)
    _unit(cx, tangent)
    material = cx.binary('copy', cx.fields['material'])
    _unit(cx, material)
    normal = emit_cross(cx, tangent, material)
    cx.release(material)
    length, usable = geometry._normalize(cx, normal, _EPS)
    cx.release(length)
    director = emit_cross(cx, normal, tangent)
    _release(cx, *geometry._normalize(cx, director, 0.))
    return tangent, director, normal, usable


def _hinges(cx, starts, ends, left, right):
    """For unit bisector b, curvature is 2(d·b) and transport maps d to d - 2(d·b)b."""
    tangent, director, normal, usable = _frames(cx, starts, ends)
    before, after = (gather_static(cx, tangent, indices) for indices in (left, right))
    first, target = (gather_static(cx, director, indices) for indices in (left, right))
    second = gather_static(cx, normal, left)
    valid, other = (gather_static(cx, usable, indices) for indices in (left, right))
    cx.issue('mul', valid, valid, other)
    _release(cx, tangent, director, normal, usable, other)
    axis = emit_cross(cx, before, after)
    square = emit_dot3(cx, axis, axis)
    cosine = emit_dot3(cx, before, after)
    collinear = cx.binary('le', square, _EPS ** 2)
    backward = cx.binary('le', cosine, 0.)
    cx.issue('mul', collinear, collinear, backward)
    zero = cx.binary('fill', valid, 0.)
    cx.issue('copy_if', valid, zero, collinear)
    _release(cx, axis, square, cosine, collinear, backward, zero)

    bisector = cx.binary('add', before, after)
    cx.release(before)
    length, nonzero = geometry._normalize(cx, bisector, 0.)
    cx.release(nonzero)
    safe = cx.select(valid, length, 1.)
    cx.release(length)
    inverse = emit_recip(cx, safe)
    cx.release(safe)
    cx.issue('scale', inverse, inverse, 2.)

    bend_first = emit_dot3(cx, first, bisector)
    bend_second = emit_dot3(cx, second, bisector)
    for bend in (bend_first, bend_second):
        cx.issue('scale', bend, bend, 2.)
    moved = _scale(cx, bend_first, bisector)
    cx.issue('sub', moved, first, moved)
    cross = emit_cross(cx, moved, target)
    sine = emit_dot3(cx, after, cross)
    cosine = emit_dot3(cx, moved, target)
    _release(cx, cross, moved, target)
    cx.issue('offset', sine, sine, 0.)
    twist = emit_atan2(cx, sine, cosine)
    strain = _math._join(cx, bend_first, bend_second, twist)
    _release(cx, sine, cosine, bend_first, bend_second, twist)
    return valid, strain, first, second, after, bisector, inverse


def _response(cx, nodes, valid, strain, first, second, after, bisector, inverse):
    rest = gather_static(cx, cx.fields['rest_strain'], nodes)
    change = cx.binary('sub', strain, rest)
    cx.release(rest)
    for vector in (strain, change):
        for axis in range(3):
            cx.issue('mul', vector.cols(axis), vector.cols(axis), valid)
    matrix = gather_static(cx, cx.fields['stiffness'], nodes)
    moment = _math.emit_mat_vec(cx, matrix, change)
    cx.release(matrix)
    energy = emit_dot3(cx, change, moment)
    cx.issue('scale', energy, energy, .5)
    cx.release(change)
    gradient = _scale(cx, moment.cols(0), first)
    other = _scale(cx, moment.cols(1), second)
    cx.issue('add', gradient, gradient, other)
    _release(cx, other, first, second)
    products = cx.binary('mul', moment.cols(0, 2), strain.cols(0, 2))
    projection = cx.binary('add', products.cols(0), products.cols(1))
    cx.release(products)
    cx.issue('scale', projection, projection, -.5)
    adjusted = _math.emit_scale_add(cx, gradient, projection, bisector)
    _release(cx, gradient, projection)
    bending = emit_cross(cx, after, adjusted)
    _release(cx, after, adjusted)
    combined = _math.emit_scale_add(cx, bending, moment.cols(2), bisector)
    _release(cx, bending, bisector)
    torque = _scale(cx, inverse, combined)
    _release(cx, inverse, combined)
    for name, tile in zip(('hinge_valid', 'strain', 'moment', 'energy'),
                          (valid, strain, moment, energy), strict=True):
        scatter_static(cx, cx.fields[name], nodes, tile)
        cx.release(tile)
    return torque


def emit(cx, starts, ends):
    """Emit all frame-dependent operations; only directed connectivity is static."""
    count = cx.fields['position'].shape[0]
    for name in BINDING.writes:
        rows = len(starts) if name == 'edge_torque' else count
        if not rows:
            continue
        width = 1 if name in ('hinge_valid', 'energy') else 3
        tile = cx.temp(rows, width, nl.int32 if name == 'hinge_valid' else nl.float32)
        cx.issue('fill', tile, tile, 0.)
        cx.fields[name] = tile
    incoming = {node: index for index, node in enumerate(ends)}
    outgoing = {node: index for index, node in enumerate(starts)}
    nodes = [node for node in incoming if node in outgoing]
    if not nodes:
        return
    left = [incoming[node] for node in nodes]
    right = [outgoing[node] for node in nodes]
    torque = _response(cx, nodes, *_hinges(cx, starts, ends, left, right))
    scatter_static(cx, cx.fields['hinge_torque'], nodes, torque)
    edge = cx.fields['edge_torque']
    node = cx.fields['node_torque']
    scatter_static(cx, edge, left, torque)
    cx.issue('neg', torque, torque)
    scatter_add_static(cx, edge, right, torque)
    cx.release(torque)
    for indices in (starts, ends):
        scatter_add_static(cx, node, indices, edge)
    cx.issue('scale', node, node, .5)
    negative = cx.binary('neg', node)
    for axis in range(3):
        cx.issue('copy_if', cx.fields['reaction'].cols(axis), negative.cols(axis), cx.fields['fixed'])
    cx.release(negative)


def build(nnode, edges, G=1):
    """Specialize to the directed edge table and a physical batch width."""
    if edges.ndim != 2 or edges.shape[1] != 2 or not np.issubdtype(edges.dtype, np.integer):
        raise ValueError('expected integer edges of shape (nedge, 2)')
    starts, ends = edges.T.tolist()
    for indices in (starts, ends):
        if any(node < 0 or node >= nnode for node in indices) or len(set(indices)) != len(indices):
            raise ValueError('expected in-range nodes with at most one incoming and one outgoing edge')
    cx = _conv.Context(G)
    reads = BINDING.reads if starts else ('position',)
    for name, width in zip(reads, (3, 3, 9, 3, 1), strict=False):
        rows = len(starts) if name == 'material' else nnode
        cx.fields[name] = cx.temp(rows, width, nl.int32 if name == 'fixed' else nl.float32)
    emit(cx, starts, ends)
    writes = tuple(name for name in BINDING.writes if name in cx.fields)
    outputs = tuple(cx.fields[name].slot for name in writes)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(reads) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')

    @nki.jit
    def kernel(position, material=None, stiffness=None, rest_strain=None, fixed=None):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (position, material, stiffness, rest_strain, fixed)
        for index in range(len(reads)):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    types = tuple(np.int32 if name == 'fixed' else np.float32 for name in reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.slot_bytes, kernel, shapes[:len(reads)], types, reads, writes)


def run(position, edges, material, stiffness, rest_strain=0, fixed=False):
    """Simulate coupled bend-twist batches. Stiffness must already be positive semidefinite."""
    if position.ndim != 3 or position.shape[-1] != 3 or position.dtype != np.float32:
        raise ValueError('expected float32 positions of shape (nenv, nnode, 3)')
    nodes = position.shape[:2]
    edge_shape = (nodes[0], len(edges), 3)
    material = np.broadcast_to(np.asarray(material, np.float32), edge_shape)
    rest = np.broadcast_to(np.asarray(rest_strain, np.float32), position.shape)
    fixed = np.broadcast_to(fixed, nodes)
    matrix = np.asarray(stiffness, np.float32)
    if fixed.dtype != np.bool_ or not np.isfinite(material).all() or not np.isfinite(rest).all():
        raise ValueError('expected boolean fixed mask and finite material and rest strain')
    if (matrix.shape[-2:] != (3, 3) or not np.isfinite(matrix).all()
            or not np.array_equal(matrix, matrix.swapaxes(-1, -2))):
        raise ValueError('expected finite symmetric 3x3 stiffness')
    matrix = np.broadcast_to(matrix, (*nodes, 3, 3))
    data = _CableData(nodes[0], position.dtype, position, material, matrix, rest, fixed,
                      np.empty(nodes, bool), np.empty_like(position), np.empty_like(position),
                      np.empty(nodes, np.float32), np.empty_like(position), np.empty(edge_shape, np.float32),
                      np.empty_like(position), np.empty_like(position))
    kernel = build(nodes[1], edges)
    result = kernel.simulate(data) if nodes[1] else data
    return CableBendTwist(*(getattr(result, name) for name in BINDING.writes))
