"""Resident radial return and nodal loads for directed cable chains."""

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


class CableBendPlasticity(NamedTuple):
    hinge_valid: np.ndarray
    yielded: np.ndarray
    curvature: np.ndarray
    trial_moment: np.ndarray
    moment: np.ndarray
    plastic_curvature: np.ndarray
    history: np.ndarray
    force_start: np.ndarray
    force_middle: np.ndarray
    force_end: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray


BINDING = Binding('cable_bend_plasticity', ('position', 'material', 'stiffness', 'yield_curvature', 'hardening',
                                           'plastic_curvature', 'history', 'fixed'), CableBendPlasticity._fields)
_Data = make_data_class(tuple(dict.fromkeys(BINDING.reads + BINDING.writes)))
_WIDTH = dict(zip(BINDING.writes, (1, 1, 2, 2, 2, 2, 1, 3, 3, 3, 3, 3), strict=True))
_EPS = 4 * float(np.finfo(np.float32).eps)


def _unit(cx, vector):
    undo = _rescale(cx, vector)
    length, valid = _normalize(cx, vector, 0.)
    cx.issue('mul', length, length, undo)
    _release(cx, undo, valid)
    return length


def _frames(cx, starts, ends):
    tangent = _conv.gather_static(cx, cx.fields['position'], ends)
    origin = _conv.gather_static(cx, cx.fields['position'], starts)
    cx.issue('sub', tangent, tangent, origin)
    cx.release(origin)
    length = _unit(cx, tangent)
    material = cx.binary('copy', cx.fields['material'])
    cx.release(_unit(cx, material))
    binormal = emit_cross(cx, tangent, material)
    cx.release(material)
    sine, valid = _normalize(cx, binormal, _EPS)
    cx.release(sine)
    director = emit_cross(cx, binormal, tangent)
    _release(cx, *_normalize(cx, director, 0.))
    return tangent, length, valid, director, binormal


def _geometry(cx, starts, ends, left, right):
    def pair(tile):
        first = _conv.gather_static(cx, tile, left)
        second = _conv.gather_static(cx, tile, right)
        cx.release(tile)
        return first, second

    tangent, length, frames, director, binormal = _frames(cx, starts, ends)
    before, after = pair(tangent)
    valid, other = pair(frames)
    cx.issue('mul', valid, valid, other)
    cx.release(other)
    axis = emit_cross(cx, before, after)
    sine2 = emit_dot3(cx, axis, axis)
    cosine = emit_dot3(cx, before, after)
    collinear = cx.binary('le', sine2, _EPS ** 2)
    forward = cx.binary('ge', cosine, 0.)
    resolved = cx.select(collinear, forward, 1.)
    cx.issue('mul', valid, valid, resolved)
    _release(cx, sine2, cosine, collinear, forward, resolved)
    summed = cx.binary('add', before, after)
    denominator = emit_dot3(cx, summed, summed)
    cx.issue('scale', denominator, denominator, .5)
    inverse = emit_recip_or(cx, denominator, valid, 0.)
    cx.release(denominator)
    cx.issue('scale', axis, axis, 2.)
    bend = _scale(cx, inverse, axis)
    cx.release(axis)
    basis = []
    curvature = cx.temp(len(left), 2)
    for col, field in enumerate((director, binormal)):
        first, second = pair(field)
        cx.issue('add', first, first, second)
        cx.release(second)
        cx.issue('scale', first, first, .5)
        basis.append(first)
        component = emit_dot3(cx, first, bend)
        cx.issue('copy', curvature.cols(col), component)
        cx.release(component)
    cx.release(bend)
    return valid, curvature, basis, summed, inverse, (after, before), pair(length)


def _return_map(cx, nodes, valid, curvature):
    stiffness, threshold, hardening, permanent, history = (
        _conv.gather_static(cx, cx.fields[name], nodes) for name in BINDING.reads[2:7])
    strain = cx.binary('sub', curvature, permanent)
    trial = _scale(cx, stiffness, strain)
    cx.release(strain)
    normal = cx.temp(len(nodes), 3)
    cx.issue('fill', normal, normal, 0.)
    for col in range(2):
        cx.issue('copy_if', normal.cols(col), trial.cols(col), valid)
    cx.issue('copy', trial, normal.cols(0, 2))
    magnitude = _unit(cx, normal)
    cx.issue('mul', threshold, threshold, stiffness)
    limit = cx.binary('mul', hardening, history)
    cx.issue('add', limit, limit, threshold)
    yielded = cx.binary('greater', magnitude, limit)
    cx.issue('sub', magnitude, magnitude, limit)
    cx.issue('add', stiffness, stiffness, hardening)
    increment = emit_recip_or(cx, stiffness, yielded, 0.)
    cx.issue('mul', increment, increment, magnitude)
    _release(cx, magnitude, stiffness)
    updated = cx.binary('add', history, increment)
    cx.issue('copy_if', history, updated, yielded)
    cx.release(updated)
    cx.issue('mul', limit, hardening, history)
    cx.issue('add', limit, limit, threshold)
    _release(cx, hardening, threshold)
    moment = cx.binary('copy', trial)
    for col in range(2):
        change = cx.binary('mul', increment, normal.cols(col))
        cx.issue('add', change, permanent.cols(col), change)
        cx.issue('copy_if', permanent.cols(col), change, yielded)
        cx.issue('mul', change, limit, normal.cols(col))
        cx.issue('copy_if', moment.cols(col), change, yielded)
        cx.release(change)
    _release(cx, limit, increment, normal)
    return yielded, trial, moment, permanent, history


def emit(cx, starts, ends):
    incoming = {node: index for index, node in enumerate(ends)}
    outgoing = {node: index for index, node in enumerate(starts)}
    nodes = sorted(incoming.keys() & outgoing.keys())
    nnode = cx.fields['position'].shape[0]
    outputs = {}
    for name, width in _WIDTH.items():
        tile = cx.temp(nnode, width, nl.int32 if name in ('hinge_valid', 'yielded') else nl.float32)
        if name in ('plastic_curvature', 'history'):
            cx.issue('copy', tile, cx.fields[name])
        else:
            cx.issue('fill', tile, tile, 0.)
        outputs[name] = tile
    if not nodes:
        cx.fields.update(outputs)
        return

    left, right = [incoming[node] for node in nodes], [outgoing[node] for node in nodes]
    valid, curvature, basis, summed, inverse, others, lengths = _geometry(cx, starts, ends, left, right)
    yielded, trial, moment, permanent, history = _return_map(cx, nodes, valid, curvature)
    state = valid, yielded, curvature, trial, moment, permanent, history
    for name, field in zip(BINDING.writes[:7], state, strict=True):
        _conv.scatter_static(cx, outputs[name], nodes, field)
    _release(cx, yielded, trial, permanent, history)
    couple = _scale(cx, moment.cols(0), basis[0])
    second = _scale(cx, moment.cols(1), basis[1])
    cx.issue('add', couple, couple, second)
    _release(cx, *basis, second)
    products = cx.binary('mul', moment, curvature)
    radial = cx.binary('add', products.cols(0), products.cols(1))
    correction = _scale(cx, radial, summed)
    _release(cx, products, radial, summed, moment, curvature)
    loads = []
    for index, name in enumerate(('force_start', 'force_end')):
        gradient = emit_cross(cx, others[index], couple)
        cx.issue('scale', gradient, gradient, 2.)
        cx.issue('sub' if index == 0 else 'add', gradient, gradient, correction)
        reciprocal = emit_recip_or(cx, lengths[index], valid, 0.)
        for col in range(3):
            component = gradient.cols(col)
            cx.issue('mul', component, component, inverse)
            cx.issue('mul', component, component, reciprocal)
        _release(cx, reciprocal, others[index], lengths[index])
        _conv.scatter_static(cx, outputs[name], nodes, gradient)
        loads.append(gradient)
    _release(cx, couple, correction, valid, inverse)
    middle = cx.binary('add', *loads)
    cx.issue('neg', middle, middle)
    _conv.scatter_static(cx, outputs['force_middle'], nodes, middle)
    total = outputs['node_force']
    _conv.scatter_static(cx, total, nodes, middle)
    _conv.scatter_add_static(cx, total, [starts[index] for index in left], loads[0])
    _conv.scatter_add_static(cx, total, [ends[index] for index in right], loads[1])
    _release(cx, middle, *loads)
    negative = cx.binary('neg', total)
    for col in range(3):
        cx.issue('copy_if', outputs['reaction'].cols(col), negative.cols(col), cx.fields['fixed'])
    cx.release(negative)
    cx.fields.update(outputs)


def build(nnode, edges, G=1):
    if edges.ndim != 2 or edges.shape[1] != 2 or not np.issubdtype(edges.dtype, np.integer):
        raise ValueError('expected integer edges of shape (nedge, 2)')
    starts, ends = edges.T.tolist()
    for indices in (starts, ends):
        if nnode < 0 or any(node < 0 or node >= nnode for node in indices):
            raise ValueError('node index out of range')
        if len(set(indices)) != len(indices):
            raise ValueError('expected at most one incoming and one outgoing edge per node')
    cx = _conv.Context(G)
    for name, width in zip(BINDING.reads, (3, 3, 1, 1, 1, 2, 1, 1), strict=True):
        rows = max(1, len(edges)) if name == 'material' else nnode
        cx.fields[name] = cx.temp(rows, width, nl.int32 if name == 'fixed' else nl.float32)
    emit(cx, starts, ends)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(position, material, stiffness, yield_curvature, hardening, plastic_curvature, history, fixed):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (position, material, stiffness, yield_curvature, hardening, plastic_curvature, history, fixed)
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
                        kernel, shapes[:8], (np.float32,) * 7 + (np.int32,))


def _data(position, edges, material, stiffness, yield_curvature, hardening, plastic_curvature, history, fixed):
    nodes = position.shape[:2]
    nenv = nodes[0]
    fields = {'position': position, 'fixed': np.broadcast_to(fixed, nodes)}
    if fields['fixed'].dtype != np.bool_:
        raise ValueError('expected boolean fixed mask')
    references = np.broadcast_to(np.asarray(material, np.float32), (nenv, len(edges), 3))
    fields['material'] = references if len(edges) else np.zeros((nenv, 1, 3), np.float32)
    for name, value in zip(BINDING.reads[2:7], (stiffness, yield_curvature, hardening, plastic_curvature, history),
                           strict=True):
        shape = (*nodes, 2) if name == 'plastic_curvature' else nodes
        field = np.broadcast_to(np.asarray(value, np.float32), shape)
        if not np.isfinite(field).all() or (name != 'plastic_curvature' and (field < 0).any()):
            raise ValueError(f'invalid {name}')
        fields[name] = field
    for name, width in _WIDTH.items():
        if name not in fields:
            fields[name] = np.empty(nodes if width == 1 else (*nodes, width),
                                    bool if name in ('hinge_valid', 'yielded') else np.float32)
    return _Data(nenv, position.dtype, **fields)


def run(position, edges, material, stiffness, yield_curvature, hardening=0,
        plastic_curvature=0, history=0, fixed=False):
    if position.ndim != 3 or position.shape[-1] != 3 or position.dtype != np.float32:
        raise ValueError('expected float32 positions of shape (nenv, nnode, 3)')
    kernel = build(position.shape[1], edges)
    data = _data(position, edges, material, stiffness, yield_curvature, hardening, plastic_curvature, history, fixed)
    result = kernel.simulate(data) if position.shape[1] else data
    return CableBendPlasticity(*(getattr(result, name) for name in BINDING.writes))
