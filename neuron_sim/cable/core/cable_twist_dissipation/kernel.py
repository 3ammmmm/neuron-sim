"""Viscous twist on static open chains with runtime material frames."""

from math import factorial
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import (
    _join, _release, _scale, emit_cross, emit_dot3, emit_mat_t_vec, emit_mat_vec)
from neuron_sim.cable.core.cable_bending_geometry.kernel import _normalize, _rescale
from neuron_sim.primitives.prim_recip import emit_div, emit_recip_or
from neuron_sim.primitives.prim_trig import emit_exp
from neuron_sim.types import Binding, make_data_class


class CableTwistDissipation(NamedTuple):
    frame_valid: np.ndarray
    hinge_valid: np.ndarray
    relative_spin: np.ndarray
    hinge_torque: np.ndarray
    edge_torque: np.ndarray
    reaction: np.ndarray
    power: np.ndarray
    heat: np.ndarray
    next_omega: np.ndarray
    next_temperature: np.ndarray


BINDING = Binding('cable_twist_dissipation', ('position', 'material', 'omega', 'damping', 'inv_inertia',
                                             'temperature', 'heat_capacity', 'dt', 'fixed'),
                  CableTwistDissipation._fields)
_Data = make_data_class(BINDING.reads + BINDING.writes)
_EPS = 2.**-21


def _topology(nnode, edges):
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or not np.issubdtype(edges.dtype, np.integer):
        raise ValueError('expected integer edges of shape (nedge, 2)')
    starts, ends = edges.T.tolist()
    if any(not 0 <= node < nnode for node in starts + ends):
        raise ValueError('node index out of range')
    if any(len(set(ids)) != len(edges) for ids in (starts, ends)):
        raise ValueError('expected at most one incoming and outgoing edge per node')
    outgoing = {node: index for index, node in enumerate(starts)}
    roots = set(starts) - set(ends)
    hinges = []
    for root in sorted(roots):
        left = outgoing[root]
        while ends[left] in outgoing:
            right = outgoing[ends[left]]
            hinges.append((ends[left], left, right))
            left = right
    if len(roots) + len(hinges) != len(edges):
        raise ValueError('expected open cable chains')
    return starts, ends, hinges


def _frames(cx, starts, ends):
    tangent = _conv.gather_static(cx, cx.fields['position'], ends)
    origin = _conv.gather_static(cx, cx.fields['position'], starts)
    cx.issue('sub', tangent, tangent, origin)
    cx.release(origin)
    material = cx.binary('copy', cx.fields['material'])
    for vector in (tangent, material):
        cx.release(_rescale(cx, vector))
        _release(cx, *_normalize(cx, vector, 0.))
    normal = emit_cross(cx, tangent, material)
    cx.release(material)
    length, valid = _normalize(cx, normal, _EPS)
    cx.release(length)
    director = emit_cross(cx, normal, tangent)
    _release(cx, *_normalize(cx, director, 0.))
    frame = _join(cx, director, normal, tangent)
    _release(cx, normal, director)
    return frame, tangent, valid


def _axes(cx, tangent, valid, left, right):
    before = _conv.gather_static(cx, tangent, left)
    after = _conv.gather_static(cx, tangent, right)
    cross = emit_cross(cx, before, after)
    sine2 = emit_dot3(cx, cross, cross)
    cosine = emit_dot3(cx, before, after)
    axis = cx.binary('add', before, after)
    _release(cx, before, after, cross)
    cx.issue('le', sine2, sine2, _EPS**2)
    cx.issue('le', cosine, cosine, 0.)
    folded = cx.binary('mul', sine2, cosine)
    _release(cx, sine2, cosine)
    active = _conv.gather_static(cx, valid, left)
    other = _conv.gather_static(cx, valid, right)
    cx.issue('mul', active, active, other)
    cx.issue('sub', other, active, folded)
    cx.issue('ge', active, other, 1.)
    _release(cx, other, folded)
    squared = emit_dot3(cx, axis, axis)
    factor = emit_recip_or(cx, squared, active, 0.)
    cx.issue('scale', factor, factor, 2.)
    for col in range(3):
        cx.issue('mul', axis.cols(col), axis.cols(col), factor)
    _release(cx, squared, factor)
    return axis, active


def _integrate(cx, coefficient, response):
    """Return impulse and heat factors, using the analytic limit at zero mobility."""
    step = cx.binary('mul_rows', coefficient, cx.fields['dt'])
    exponent = cx.binary('mul', step, response)
    cx.issue('neg', exponent, exponent)
    decay = emit_exp(cx, exponent)
    small = cx.binary('ge', exponent, -1.)
    argument = cx.select(small, exponent, 0.)
    cx.release(exponent)
    series = cx.binary('fill', argument, 1. / factorial(11))
    for degree in range(10, 0, -1):
        cx.issue('mul', series, series, argument)
        cx.issue('offset', series, series, 1. / factorial(degree))
    cx.issue('mul', series, series, step)
    _release(cx, argument, step)
    one = cx.binary('fill', decay, 1.)
    loss = cx.binary('sub', one, decay)
    safe = cx.select(small, one, response)
    duration = emit_div(cx, loss, safe)
    cx.issue('copy_if', duration, series, small)
    _release(cx, small, series, one, loss, safe)
    cx.issue('offset', decay, decay, 1.)
    cx.issue('scale', decay, decay, .5)
    return duration, decay


def _hinges(cx, hinges, frame, tangent, valid, mobility, delta):
    fields = cx.fields
    nodes, left, right = zip(*hinges, strict=True)
    axis, active = _axes(cx, tangent, valid, left, right)
    _conv.scatter_static(cx, fields['hinge_valid'], nodes, active)
    cx.release(active)
    world = emit_mat_t_vec(cx, frame, fields['omega'])
    relative = _conv.gather_static(cx, world, right)
    incoming = _conv.gather_static(cx, world, left)
    cx.issue('sub', relative, relative, incoming)
    spin = emit_dot3(cx, relative, axis)
    _release(cx, relative, incoming, world)
    _conv.scatter_static(cx, fields['relative_spin'], nodes, spin)
    coefficient = _conv.gather_static(cx, fields['damping'], nodes)
    magnitude = cx.binary('mul', coefficient, spin)
    moment = _scale(cx, magnitude, axis)
    cx.release(magnitude)
    _conv.scatter_static(cx, fields['hinge_torque'], nodes, moment)
    _conv.scatter_static(cx, fields['edge_torque'], left, moment)
    cx.issue('neg', moment, moment)
    _conv.scatter_add_static(cx, fields['edge_torque'], right, moment)
    cx.release(moment)

    response = _conv.gather_static(cx, mobility, left)
    other = _conv.gather_static(cx, mobility, right)
    cx.issue('add', response, response, other)
    norm2 = emit_dot3(cx, axis, axis)
    cx.issue('mul', response, response, norm2)
    _release(cx, norm2, other)
    duration, mean = _integrate(cx, coefficient, response)
    _release(cx, coefficient, response)
    for index, (node, before, after) in enumerate(hinges):
        direction = axis.rows(index, 1)
        correction = emit_dot3(cx, delta.rows(before, 1), direction)
        rate = cx.binary('sub', spin.rows(index, 1), correction)
        impulse = cx.binary('mul', rate, duration.rows(index, 1))
        work = cx.binary('mul', impulse, rate)
        cx.issue('mul', fields['heat'].rows(node, 1), work, mean.rows(index, 1))
        _release(cx, correction, rate, work)
        for edge, op in ((before, 'add'), (after, 'sub')):
            factor = cx.binary('mul', mobility.rows(edge, 1), impulse)
            change = _scale(cx, factor, direction)
            target = delta.rows(edge, 1)
            cx.issue(op, target, target, change)
            _release(cx, factor, change)
        cx.release(impulse)
    _release(cx, axis, spin, duration, mean)


def _advance(cx, state, delta):
    result = cx.binary('add', state, delta)
    magnitude = cx.binary('abs', delta)
    cx.issue('le', magnitude, magnitude, 0.)
    cx.issue('copy_if', result, state, magnitude)
    _release(cx, magnitude, delta)
    return result


def emit(cx, starts, ends, hinges):
    fields = cx.fields
    nodes = fields['position'].shape[0]
    for name, width in (('hinge_valid', 1), ('relative_spin', 1), ('hinge_torque', 3), ('heat', 1)):
        target = cx.temp(nodes, width, nl.int32 if name == 'hinge_valid' else nl.float32)
        cx.issue('fill', target, target, 0.)
        fields[name] = target
    if starts:
        frame, tangent, valid = _frames(cx, starts, ends)
        fields['frame_valid'] = cx.temp(len(starts), 1, nl.int32)
        cx.issue('copy', fields['frame_valid'], valid)
        mobility = cx.binary('copy', fields['inv_inertia'])
        zero = cx.binary('fill', mobility, 0.)
        cx.issue('copy_if', mobility, zero, fields['fixed'])
        cx.release(zero)
        fields['edge_torque'] = cx.binary('fill', tangent, 0.)
        delta = cx.binary('fill', tangent, 0.)
        if hinges:
            _hinges(cx, hinges, frame, tangent, valid, mobility, delta)
        _release(cx, tangent, valid)
        clamped = cx.binary('le', mobility, 0.)
        reaction = cx.binary('fill', delta, 0.)
        opposite = cx.binary('neg', fields['edge_torque'])
        for col in range(3):
            cx.issue('copy_if', reaction.cols(col), opposite.cols(col), clamped)
        fields['reaction'] = reaction
        _release(cx, clamped, mobility, opposite)
        local = emit_mat_vec(cx, frame, delta)
        _release(cx, frame, delta)
        fields['next_omega'] = _advance(cx, fields['omega'], local)
    spin = fields['relative_spin']
    power = cx.binary('mul', spin, spin)
    cx.issue('mul', power, power, fields['damping'])
    fields['power'] = power
    rise = emit_div(cx, fields['heat'], fields['heat_capacity'])
    fields['next_temperature'] = _advance(cx, fields['temperature'], rise)


def build(nnode, edges, G=1):
    starts, ends, hinges = _topology(nnode, edges)
    count = len(starts)
    cx = _conv.Context(G)
    sizes = ((nnode, 3), (count, 3), (count, 3), (nnode, 1), (count, 1), (nnode, 1), (nnode, 1), (1, 1), (count, 1))
    for name, (rows, width) in zip(BINDING.reads, sizes, strict=True):
        if rows:
            cx.fields[name] = cx.temp(rows, width, nl.int32 if name == 'fixed' else nl.float32)
    reads = tuple(cx.fields)
    emit(cx, starts, ends, hinges)
    names = tuple(name for name in BINDING.writes if name in cx.fields)
    outputs = tuple(cx.fields[name].slot for name in names)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(reads) + len(outputs)

    def launch(inputs):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    @nki.jit
    def kernel(position, material, omega, damping, inv_inertia, temperature, heat_capacity, dt, fixed):
        return launch((position, material, omega, damping, inv_inertia, temperature, heat_capacity, dt, fixed))

    @nki.jit
    def isolated(position, damping, temperature, heat_capacity, dt):
        return launch((position, damping, temperature, heat_capacity, dt))

    types = tuple(np.int32 if name == 'fixed' else np.float32 for name in reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel if count else isolated, shapes[:len(reads)], types, reads, names)


def run(position, edges, material, omega, damping, inv_inertia, temperature, heat_capacity, dt, fixed=False):
    if position.ndim != 3 or position.shape[2] != 3 or position.dtype != np.float32:
        raise ValueError('expected float32 positions of shape (nenv, nnode, 3)')
    nodes = position.shape[:2]
    sections = (len(position), len(edges))
    vectors = (*sections, 3)
    fixed = np.broadcast_to(fixed, sections)
    if fixed.dtype != np.bool_:
        raise ValueError('expected boolean fixed mask')
    values = (position, material, omega, damping, inv_inertia, temperature, heat_capacity, dt)
    shapes = (position.shape, vectors, vectors, nodes, sections, nodes, nodes, (len(position),))
    inputs = [np.broadcast_to(np.asarray(value, np.float32), shape)
              for value, shape in zip(values, shapes, strict=True)]
    if not all(np.isfinite(value).all() for value in inputs):
        raise ValueError('expected finite input')
    if any((inputs[index] < 0).any() for index in (3, 4, 7)) or (inputs[6] <= 0).any():
        raise ValueError('expected nonnegative damping, inverse inertia, dt and positive heat capacity')
    outputs = (sections, nodes, nodes, position.shape, vectors, vectors, nodes, nodes, vectors, nodes)
    data = _Data(len(position), position.dtype, *inputs, fixed,
                 *(np.empty(shape, bool if index < 2 else np.float32) for index, shape in enumerate(outputs)))
    if nodes[1]:
        result = build(nodes[1], edges).simulate(data)
    else:
        _topology(0, edges)
        result = data
    return CableTwistDissipation(*(getattr(result, name) for name in BINDING.writes))
