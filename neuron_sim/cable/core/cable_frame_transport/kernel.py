"""Depth-wise rotation-minimizing frames for open cable chains."""

from math import tau
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.cable.core.cable_bending_geometry import kernel as geometry
from neuron_sim.runtime.conv import gather_static as gather
from neuron_sim.runtime.conv import scatter_static as scatter
from neuron_sim.primitives.vector_math.kernel import (
    _release, _scale, emit_axis_angle_to_quat, emit_cross, emit_dot3, emit_rotate)
from neuron_sim.primitives.prim_trig import _round_small, emit_atan2, emit_sincos
from neuron_sim.types import Binding, make_data_class


class CableFrames(NamedTuple):
    tangent: np.ndarray
    reference: np.ndarray
    director: np.ndarray
    binormal: np.ndarray
    frame_valid: np.ndarray
    hinge_valid: np.ndarray
    twist: np.ndarray


BINDING = Binding('cable_frame_transport', ('position', 'initial', 'spin', 'old_reference', 'old_twist',
                                            'old_hinge_valid'), CableFrames._fields)
_Data = make_data_class(BINDING.reads + BINDING.writes)


def _topology(nnode, edges):
    if edges.ndim != 2 or edges.shape[1] != 2 or not np.issubdtype(edges.dtype, np.integer):
        raise ValueError('expected integer edges of shape (nedge, 2)')
    starts, ends = edges.T.tolist()
    for nodes in (starts, ends):
        if len(set(nodes)) != len(nodes) or any(node < 0 or node >= nnode for node in nodes):
            raise ValueError('expected disjoint chains with in-range nodes')
    outgoing = {node: edge for edge, node in enumerate(starts)}
    levels = []
    chains = [-1] * len(edges)
    for chain, root in enumerate(sorted(set(starts) - set(ends))):
        node = root
        depth = 0
        while node in outgoing:
            edge = outgoing[node]
            if depth == len(levels):
                levels.append([])
            levels[depth].append(edge)
            chains[edge] = chain
            node = ends[edge]
            depth += 1
    if -1 in chains:
        raise ValueError('expected open cable chains, not cycles')
    return starts, ends, levels, chains


def _unit(cx, vector, threshold=0.):
    length, valid = geometry._normalize(cx, vector, threshold)
    cx.release(length)
    return valid


def _frame(cx, axis, material):
    normal = emit_cross(cx, axis, material)
    valid = _unit(cx, normal, 4. * float(np.finfo(np.float32).eps))
    director = emit_cross(cx, normal, axis)
    cx.release(_unit(cx, director))
    return director, normal, valid


def _replace(cx, target, source, mask):
    for col in range(3):
        cx.issue('copy_if', target.cols(col), source.cols(col), mask)


def _seeds(cx, axis, chains):
    material = gather(cx, cx.fields['initial'], chains)
    cx.release(geometry._rescale(cx, material))
    cx.release(_unit(cx, material))
    seed, normal, usable = _frame(cx, axis, material)
    _release(cx, material, normal)
    old, normal, known = _frame(cx, axis, cx.fields['old_reference'])
    alignment = emit_dot3(cx, seed, old)
    flip = cx.binary('lt', alignment, 0.)
    negative = cx.binary('neg', seed)
    _replace(cx, seed, negative, flip)
    missing = cx.binary('lt', usable, .5)
    _replace(cx, seed, old, missing)
    cx.issue('copy_if', usable, known, missing)
    _release(cx, normal, alignment, flip, negative, missing)
    return seed, usable, old, known


def _transport(cx, starts, ends, levels, chains, rotation):
    fields = cx.fields
    axis = fields['tangent']
    reference, valid, old, known = _seeds(cx, axis, chains)
    incoming = {node: edge for edge, node in enumerate(ends)}
    for edges in levels[1:]:
        nodes = [starts[edge] for edge in edges]
        parents = [incoming[node] for node in nodes]
        left = gather(cx, axis, parents)
        right = gather(cx, axis, edges)
        cosine = emit_dot3(cx, left, right)
        resolved = gather(cx, fields['direction_valid'], nodes)
        zero = cx.binary('fill', cosine, 0.)
        positive = cx.binary('greater', cosine, zero)
        cx.release(zero)
        cx.issue('copy_if', resolved, positive, positive)
        active = gather(cx, valid, parents)
        hinge = gather(cx, fields['edge_valid'], edges)
        cx.issue('mul', hinge, hinge, resolved)
        cx.issue('mul', hinge, hinge, active)
        scatter(cx, fields['hinge_valid'], nodes, hinge)
        _release(cx, left, cosine, positive, hinge)

        previous = gather(cx, reference, parents)
        quat = gather(cx, rotation, nodes)
        moved = emit_rotate(cx, previous, quat)
        fallback = gather(cx, old, edges)
        available = gather(cx, known, edges)
        _replace(cx, previous, fallback, available)
        _replace(cx, previous, moved, resolved)
        _release(cx, quat, moved, fallback, available, resolved)
        seed = gather(cx, reference, edges)
        _replace(cx, seed, previous, active)
        result, normal, usable = _frame(cx, right, seed)
        scatter(cx, reference, edges, result)
        scatter(cx, valid, edges, usable)
        _release(cx, right, previous, active, seed, result, normal, usable)
    _release(cx, old, known)
    fields['reference'] = reference
    fields['frame_valid'] = cx.temp(len(starts), 1, nl.int32)
    cx.issue('copy', fields['frame_valid'], valid)
    cx.release(valid)


def _angles(cx, starts, ends, rotation):
    fields = cx.fields
    incoming = {node: edge for edge, node in enumerate(ends)}
    edges = [edge for edge, node in enumerate(starts) if node in incoming]
    if not edges:
        return
    nodes = [starts[edge] for edge in edges]
    left = gather(cx, fields['director'], [incoming[node] for node in nodes])
    quat = gather(cx, rotation, nodes)
    moved = emit_rotate(cx, left, quat)
    right = gather(cx, fields['director'], edges)
    axis = gather(cx, fields['tangent'], edges)
    cross = emit_cross(cx, moved, right)
    sine = emit_dot3(cx, axis, cross)
    cosine = emit_dot3(cx, moved, right)
    _release(cx, left, quat, moved, right, axis, cross)
    angle = emit_atan2(cx, sine, cosine)
    delta = gather(cx, fields['old_twist'], nodes)
    cx.issue('sub', delta, delta, angle)
    cx.issue('scale', delta, delta, 1. / tau)
    turns = _round_small(cx, delta)
    cx.issue('scale', turns, turns, tau)
    cx.issue('add', turns, turns, angle)
    history = gather(cx, fields['old_hinge_valid'], nodes)
    cx.issue('copy_if', angle, turns, history)
    valid = gather(cx, fields['hinge_valid'], nodes)
    twist = cx.select(valid, angle, 0.)
    scatter(cx, fields['twist'], nodes, twist)
    _release(cx, sine, cosine, angle, delta, turns, history, valid, twist)


def emit(cx, starts, ends, levels, chains):
    fields = cx.fields
    geometry.emit(cx, starts, ends)
    cx.release(fields.pop('edge_length'))
    rotation = emit_axis_angle_to_quat(cx, fields['direction'], fields['angle'])
    _release(cx, fields.pop('direction'), fields.pop('angle'))
    for name, dtype in (('twist', nl.float32), ('hinge_valid', nl.int32)):
        tile = cx.temp(fields['position'].shape[0], 1, dtype)
        cx.issue('fill', tile, tile, 0.)
        fields[name] = tile
    _transport(cx, starts, ends, levels, chains, rotation)
    _release(cx, fields.pop('edge_valid'), fields.pop('direction_valid'))
    sine, cosine = emit_sincos(cx, fields['spin'])
    axis, reference = fields['tangent'], fields['reference']
    cross = emit_cross(cx, axis, reference)
    radial = _scale(cx, cosine, reference)
    lateral = _scale(cx, sine, cross)
    cx.issue('add', radial, radial, lateral)
    _release(cx, cross, sine, cosine, lateral)
    fields['director'], fields['binormal'], valid = _frame(cx, axis, radial)
    _release(cx, radial, valid)
    _angles(cx, starts, ends, rotation)
    cx.release(rotation)


def build(nnode, edges, G=1):
    """Specialize static topology; all frame and history values remain dynamic."""
    starts, ends, levels, chains = _topology(nnode, edges)
    count = len(edges)
    if not count:
        raise ValueError('no edges to transport')
    cx = _conv.Context(G)
    sizes = ((nnode, 3), (len(levels[0]), 3), (count, 1), (count, 3), (nnode, 1), (nnode, 1))
    for name, size in zip(BINDING.reads, sizes, strict=True):
        cx.fields[name] = cx.temp(*size, nl.int32 if name == 'old_hinge_valid' else nl.float32)
    emit(cx, starts, ends, levels, chains)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(sizes) + len(outputs)

    @nki.jit
    def kernel(position, initial, spin, old_reference, old_twist, old_hinge_valid):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((position, initial, spin, old_reference, old_twist, old_hinge_valid)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.slot_bytes, kernel, shapes[:len(sizes)], (np.float32,) * 5 + (np.int32,))


def inputs(position, edges, initial, spin=0, previous=None):
    """Pack frame transport inputs without evaluating any geometry on the host."""
    if position.ndim != 3 or position.shape[-1] != 3 or position.dtype != np.float32:
        raise ValueError('expected float32 positions of shape (nenv, nnode, 3)')
    nenv, nnode, _ = position.shape
    _, _, levels, _ = _topology(nnode, edges)
    edge_shape, node_shape = (nenv, len(edges)), (nenv, nnode)
    seeds = np.broadcast_to(np.asarray(initial, np.float32), (nenv, len(levels[0]) if levels else 0, 3))
    phase = np.broadcast_to(np.asarray(spin, np.float32), edge_shape)
    vectors = [np.empty((*edge_shape, 3), np.float32) for _ in range(4)]
    frames = CableFrames(*vectors, np.empty(edge_shape, bool), np.zeros(node_shape, bool),
                         np.zeros(node_shape, np.float32))
    if previous is None:
        previous = frames._replace(reference=np.zeros_like(frames.reference))
    return _Data(nenv, position.dtype, position, seeds, phase, previous.reference, previous.twist,
                 previous.hinge_valid, *frames)


def run(position, edges, initial, spin=0, previous=None):
    data = inputs(position, edges, initial, spin, previous)
    if len(edges):
        data = build(position.shape[1], edges).simulate(data)
    return CableFrames(*(getattr(data, name) for name in BINDING.writes))
