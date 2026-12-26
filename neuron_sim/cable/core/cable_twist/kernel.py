"""Resident material frames, hinge transport and axial spin for directed cables."""

from math import isfinite
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import _release, _scale, emit_cross, emit_dot3, emit_scale_add
from neuron_sim.cable.core.cable_bending_geometry.kernel import _rescale
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.primitives.prim_trig import emit_atan2, emit_sincos
from neuron_sim.types import Binding, make_data_class


class CableTwist(NamedTuple):
    tangent: np.ndarray
    director: np.ndarray
    binormal: np.ndarray
    frame_valid: np.ndarray
    transported: np.ndarray
    hinge_valid: np.ndarray
    twist: np.ndarray
    spring_torque: np.ndarray
    damping_torque: np.ndarray
    edge_torque: np.ndarray
    next_omega: np.ndarray
    next_material: np.ndarray


BINDING = Binding('cable_twist', ('position', 'material', 'omega', 'stiffness', 'damping',
                                  'inv_inertia', 'dt', 'fixed'), CableTwist._fields)
_CableData = make_data_class(BINDING.reads + BINDING.writes)
_NODES = {'position', 'stiffness', 'damping', 'transported', 'hinge_valid', 'twist',
          'spring_torque', 'damping_torque'}
_VECTORS = {'position', 'material', 'tangent', 'director', 'binormal', 'transported', 'next_material'}
_FLAGS = {'fixed', 'frame_valid', 'hinge_valid'}
_EPS = 4 * float(np.finfo(np.float32).eps)


def _copy_vector(cx, dst, src, mask):
    for col in range(3):
        cx.issue('copy_if', dst.cols(col), src.cols(col), mask)


def _unit(cx, vector, threshold=0.):
    """Normalize in place; unordered lengths, like zero lengths, give zero."""
    squared = emit_dot3(cx, vector, vector)
    limit = cx.binary('fill', squared, threshold ** 2)
    valid = cx.binary('greater', squared, limit)
    safe = cx.select(valid, squared, 1.)
    _release(cx, limit, squared)
    inverse = emit_rsqrt(cx, safe)
    cx.release(safe)
    scaled = _scale(cx, inverse, vector)
    cx.issue('fill', vector, vector, 0.)
    _copy_vector(cx, vector, scaled, valid)
    _release(cx, inverse, scaled)
    return valid


def _frame(cx, tangent, reference):
    cx.release(_unit(cx, reference))
    normal = emit_cross(cx, tangent, reference)
    cx.release(reference)
    valid = _unit(cx, normal, _EPS)
    director = emit_cross(cx, normal, tangent)
    cx.release(_unit(cx, director))
    return director, normal, valid


def _transport(cx, before, after, source, valid):
    axis = emit_cross(cx, before, after)
    resolved = _unit(cx, axis, _EPS)
    cosine = emit_dot3(cx, before, after)
    fold = cx.binary('le', cosine, 0.)
    cx.release(cosine)
    forward = cx.binary('lt', fold, 1.)
    cx.issue('copy_if', forward, resolved, resolved)
    cx.issue('mul', valid, valid, forward)
    _release(cx, fold, forward)
    along = emit_dot3(cx, source, axis)
    parallel = _scale(cx, along, axis)
    transverse = emit_cross(cx, axis, before)
    across = emit_dot3(cx, source, transverse)
    _release(cx, along, transverse)
    rotated = emit_cross(cx, axis, after)
    moved = emit_scale_add(cx, parallel, across, rotated)
    _release(cx, axis, parallel, across, rotated)
    _copy_vector(cx, source, moved, resolved)
    cx.issue('fill', moved, moved, 0.)
    _copy_vector(cx, moved, source, valid)
    _release(cx, resolved, source)
    return moved


def _hinges(cx, nodes, left, right, frames):
    fields = cx.fields
    before, after = (_conv.gather_static(cx, fields['tangent'], indices) for indices in (left, right))
    valid = _conv.gather_static(cx, frames, left)
    other = _conv.gather_static(cx, frames, right)
    cx.issue('mul', valid, valid, other)
    cx.release(other)
    source = _conv.gather_static(cx, fields['director'], left)
    moved = _transport(cx, before, after, source, valid)
    cx.release(before)
    _conv.scatter_static(cx, fields['transported'], nodes, moved)
    _conv.scatter_static(cx, fields['hinge_valid'], nodes, valid)
    target = _conv.gather_static(cx, fields['director'], right)
    cross = emit_cross(cx, moved, target)
    sine = emit_dot3(cx, after, cross)
    cosine = emit_dot3(cx, moved, target)
    _release(cx, cross, after, moved, target)
    cx.issue('offset', sine, sine, 0.)
    angle = emit_atan2(cx, sine, cosine)
    _release(cx, sine, cosine)
    twist = cx.select(valid, angle, 0.)
    cx.release(angle)
    _conv.scatter_static(cx, fields['twist'], nodes, twist)
    moment = _conv.gather_static(cx, fields['stiffness'], nodes)
    cx.issue('mul', moment, moment, twist)
    cx.release(twist)
    _conv.scatter_static(cx, fields['spring_torque'], nodes, moment)
    speed = _conv.gather_static(cx, fields['omega'], right)
    incoming = _conv.gather_static(cx, fields['omega'], left)
    cx.issue('sub', speed, speed, incoming)
    cx.release(incoming)
    damping = _conv.gather_static(cx, fields['damping'], nodes)
    cx.issue('mul', speed, speed, damping)
    drag = cx.select(valid, speed, 0.)
    _release(cx, valid, speed, damping)
    _conv.scatter_static(cx, fields['damping_torque'], nodes, drag)
    cx.issue('add', moment, moment, drag)
    cx.release(drag)
    _conv.scatter_add_static(cx, fields['edge_torque'], left, moment)
    cx.issue('neg', moment, moment)
    _conv.scatter_add_static(cx, fields['edge_torque'], right, moment)
    cx.release(moment)


def _advance(cx, active):
    fields = cx.fields
    step, omega = fields['dt'], fields['omega']
    stopped = cx.binary('le', step, 0.)
    zero = cx.binary('fill', step, 0.)
    for mask in (stopped, fields['fixed']):
        cx.issue('copy_if', active, zero, mask)
    _release(cx, stopped, zero)
    delta = cx.binary('mul', step, fields['inv_inertia'])
    cx.issue('mul', delta, delta, fields['edge_torque'])
    cx.issue('add', delta, omega, delta)
    speed = fields['next_omega'] = cx.select(active, delta, omega)
    cx.issue('mul', delta, step, speed)
    sine, cosine = emit_sincos(cx, delta)
    cx.release(delta)
    base = _scale(cx, cosine, fields['director'])
    rotated = emit_scale_add(cx, base, sine, fields['binormal'])
    _release(cx, base, sine, cosine)
    updated, normal, valid = _frame(cx, fields['tangent'], rotated)
    output = fields['next_material'] = cx.binary('copy', fields['material'])
    _copy_vector(cx, output, updated, active)
    _release(cx, updated, normal, valid, active)


def emit(cx, starts, ends):
    fields = cx.fields
    position = fields['position']
    for name in BINDING.writes:
        if name in _NODES or (name == 'edge_torque' and starts):
            tile = fields[name] = cx.temp(position.shape[0] if name in _NODES else len(starts),
                                          3 if name in _VECTORS else 1, nl.int32 if name in _FLAGS else nl.float32)
            cx.issue('fill', tile, tile, 0.)
    if not starts:
        return
    tangent = fields['tangent'] = _conv.gather_static(cx, position, ends)
    origin = _conv.gather_static(cx, position, starts)
    cx.issue('sub', tangent, tangent, origin)
    cx.release(origin)
    cx.release(_rescale(cx, tangent))
    cx.release(_unit(cx, tangent))
    reference = cx.binary('copy', fields['material'])
    cx.release(_rescale(cx, reference))
    fields['director'], fields['binormal'], frames = _frame(cx, tangent, reference)
    fields['frame_valid'] = cx.temp(len(starts), 1, nl.int32)
    cx.issue('copy', fields['frame_valid'], frames)
    incoming = {node: index for index, node in enumerate(ends)}
    outgoing = {node: index for index, node in enumerate(starts)}
    nodes = [node for node in incoming if node in outgoing]
    if nodes:
        _hinges(cx, nodes, [incoming[node] for node in nodes], [outgoing[node] for node in nodes], frames)
    _advance(cx, frames)


def build(nnode, edges, G=1):
    """Specialize only connectivity and tile sizes; all material data are dynamic."""
    if edges.ndim != 2 or edges.shape[1] != 2 or not np.issubdtype(edges.dtype, np.integer):
        raise ValueError('expected integer edges of shape (nedge, 2)')
    starts, ends = edges.T.tolist()
    for indices in (starts, ends):
        if any(node < 0 or node >= nnode for node in indices):
            raise ValueError('node index out of range')
        if len(set(indices)) != len(indices):
            raise ValueError('a cable node can have at most one incoming and one outgoing edge')
    cx = _conv.Context(G)
    reads = BINDING.reads if starts else ('position',)
    for name in reads:
        cx.fields[name] = cx.temp(nnode if name in _NODES else len(starts), 3 if name in _VECTORS else 1,
                                  nl.int32 if name in _FLAGS else nl.float32)
    emit(cx, starts, ends)
    writes = tuple(name for name in BINDING.writes if name in cx.fields)
    outputs = tuple(cx.fields[name].slot for name in writes)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(reads) + len(outputs)

    def execute(args):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, arg in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=arg)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    @nki.jit
    def kernel(position, material, omega, stiffness, damping, inv_inertia, dt, fixed):
        return execute((position, material, omega, stiffness, damping, inv_inertia, dt, fixed))

    @nki.jit
    def empty(position):
        return execute((position,))

    types = tuple(np.int32 if name in _FLAGS else np.float32 for name in reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.slot_bytes, kernel if starts else empty, shapes[:len(reads)], types, reads, writes)


def _data(position, edges, material, omega, stiffness, damping, inv_inertia, dt, fixed=False):
    if position.ndim != 3 or position.shape[-1] != 3 or position.dtype != np.float32:
        raise ValueError('expected float32 positions of shape (nenv, nnode, 3)')
    nenv, nnode, _ = position.shape

    def shape(name):
        base = (nenv, nnode if name in _NODES else len(edges))
        return (*base, 3) if name in _VECTORS else base

    inputs = [position]
    values = material, omega, stiffness, damping, inv_inertia, dt, fixed
    for name, value in zip(BINDING.reads[1:], values, strict=True):
        field = np.asarray(value, None if name == 'fixed' else np.float32)
        if name == 'fixed' and field.dtype != np.bool_:
            raise ValueError('expected boolean fixed mask')
        if name in ('stiffness', 'damping', 'inv_inertia', 'dt'):
            if any(not isfinite(item) or item < 0 for item in field.flat):
                raise ValueError('expected finite nonnegative coefficients and timestep')
        inputs.append(np.broadcast_to(field, shape(name)))
    outputs = [np.empty(shape(name), bool if name in _FLAGS else np.float32) for name in BINDING.writes]
    return _CableData(nenv, position.dtype, *inputs, *outputs)


def run(position, edges, material, omega, stiffness, damping, inv_inertia, dt, fixed=False):
    data = _data(position, edges, material, omega, stiffness, damping, inv_inertia, dt, fixed)
    kernel = build(position.shape[1], edges)
    result = kernel.simulate(data) if position.shape[1] else data
    return CableTwist(*(getattr(result, name) for name in BINDING.writes))
