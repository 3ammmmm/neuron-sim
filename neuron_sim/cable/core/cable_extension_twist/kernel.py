"""Coupled cable response from runtime nodal positions and section directors."""

from math import pi
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import emit_cross, emit_dot3
from neuron_sim.cable.core.cable_axial_force.kernel import _unit_and_length
from neuron_sim.cable.core.cable_bending_geometry.kernel import _normalize
from neuron_sim.cable.core.cable_node_force import _runs
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_trig import emit_atan2, emit_sincos
from neuron_sim.types import Binding, make_data_class


class ExtensionTwist(NamedTuple):
    edge_valid: np.ndarray
    strain: np.ndarray
    twist: np.ndarray
    energy: np.ndarray
    axial_force: np.ndarray
    torque: np.ndarray
    node_force: np.ndarray
    section_torque: np.ndarray
    reaction_force: np.ndarray
    reaction_torque: np.ndarray


BINDING = Binding('cable_extension_twist', ('position', 'material', 'rest_length', 'axial_stiffness',
                  'torsional_stiffness', 'coupling', 'rest_twist', 'valid', 'fixed'), ExtensionTwist._fields)
_CableData = make_data_class(BINDING.reads + BINDING.writes)


def _angle(cx, tangent, starts, ends, valid):
    """Both projected directors rotate by the same quarter turn into binormals."""
    unit = cx.binary('copy', cx.fields['material'])
    for tile in _unit_and_length(cx, unit):
        cx.release(tile)
    frames = []
    for nodes in (starts, ends):
        director = _conv.gather_static(cx, unit, nodes)
        frame = emit_cross(cx, tangent, director)
        cx.release(director)
        sine, defined = _normalize(cx, frame, 4. * float(np.finfo(np.float32).eps))
        cx.issue('mul', valid, valid, defined)
        cx.release(defined)
        cx.release(sine)
        frames.append(frame)
    cx.release(unit)
    cross = emit_cross(cx, *frames)
    sine = emit_dot3(cx, tangent, cross)
    cx.release(cross)
    cosine = emit_dot3(cx, *frames)
    for frame in frames:
        cx.release(frame)
    cx.issue('offset', sine, sine, 0.)
    angle = emit_atan2(cx, sine, cosine)
    cx.release(sine)
    cx.release(cosine)
    cx.issue('sub', angle, angle, cx.fields['rest_twist'])
    magnitude = cx.binary('abs', angle)
    direct = cx.binary('le', magnitude, pi)
    cx.release(magnitude)
    sine, cosine = emit_sincos(cx, angle)
    wrapped = emit_atan2(cx, sine, cosine)
    cx.issue('copy_if', wrapped, angle, direct)
    twist = cx.select(valid, wrapped, 0.)
    for tile in (angle, direct, sine, cosine, wrapped):
        cx.release(tile)
    return twist


def _assemble(cx, edges, tangent, load, total):
    vector = cx.temp(len(edges), 3)
    for axis in range(3):
        cx.issue('mul', vector.cols(axis), tangent.cols(axis), load)
    for first, length, left, right in _runs(edges):
        endpoints = ((left, 'add'), (right, 'sub'))
        for node, op in (endpoints if left >= right else endpoints[::-1]):
            target = total.rows(node, length)
            cx.issue(op, target, target, vector.rows(first, length))
    cx.release(vector)
    negative = cx.binary('neg', total)
    reaction = cx.temp(*total.shape)
    cx.issue('fill', reaction, reaction, 0.)
    for axis in range(3):
        cx.issue('copy_if', reaction.cols(axis), negative.cols(axis), cx.fields['fixed'])
    cx.release(negative)
    return reaction


def emit(cx, edges, nnode):
    fields = cx.fields
    for name in ('node_force', 'section_torque'):
        total = cx.temp(nnode, 3)
        cx.issue('fill', total, total, 0.)
        fields[name] = total
    if not edges:
        fields.update(reaction_force=cx.binary('copy', fields['node_force']),
                      reaction_torque=cx.binary('copy', fields['section_torque']))
        return
    starts, ends = zip(*edges, strict=True)
    tangent = _conv.gather_static(cx, fields['position'], ends)
    origin = _conv.gather_static(cx, fields['position'], starts)
    cx.issue('sub', tangent, tangent, origin)
    cx.release(origin)
    length, valid = _unit_and_length(cx, tangent)
    cx.issue('mul', valid, valid, fields['valid'])
    twist = _angle(cx, tangent, starts, ends, valid)
    mask = cx.temp(len(edges), 1, nl.int32)
    cx.issue('copy', mask, valid)
    for axis in range(3):
        component = cx.select(valid, tangent.cols(axis), 0.)
        cx.issue('copy', tangent.cols(axis), component)
        cx.release(component)
    rest = fields['rest_length']
    cx.issue('sub', length, length, rest)
    extension = cx.select(valid, length, 0.)
    cx.release(length)
    cx.release(valid)
    strain = emit_div(cx, extension, rest)
    cx.release(extension)
    rate = emit_div(cx, twist, rest)
    energy = cx.binary('fill', strain, 0.)
    fields.update(edge_valid=mask, strain=strain, twist=twist, energy=energy)
    for stiffness, primary, other, output, total, reaction in (
        ('axial_stiffness', strain, rate, 'axial_force', 'node_force', 'reaction_force'),
        ('torsional_stiffness', rate, strain, 'torque', 'section_torque', 'reaction_torque'),
    ):
        load = cx.binary('mul', fields[stiffness], primary)
        term = cx.binary('mul', fields['coupling'], other)
        cx.issue('add', load, load, term)
        cx.issue('mul', term, primary, load)
        cx.issue('add', energy, energy, term)
        cx.release(term)
        fields[output] = load
        fields[reaction] = _assemble(cx, edges, tangent, load, fields[total])
    cx.issue('scale', energy, energy, 0.5)
    cx.issue('mul', energy, energy, rest)
    cx.release(tangent)
    cx.release(rate)


def build(nnode, edges, G=1):
    """Specialize the directed incidence map, not the material law or frames."""
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer edges (nedge, 2)')
    edges = tuple(map(tuple, edges.tolist()))
    if nnode < 0 or any(not 0 <= node < nnode for pair in edges for node in pair):
        raise ValueError('node index out of range')
    cx = _conv.Context(G)
    inputs = BINDING.reads if edges else ()
    for name in inputs:
        if name in ('position', 'material'):
            cx.fields[name] = cx.temp(nnode, 3)
        elif name in ('valid', 'fixed'):
            cx.fields[name] = cx.temp(nnode if name == 'fixed' else len(edges), 1, nl.int32)
        else:
            cx.fields[name] = cx.temp(len(edges), 1)
    if nnode:
        emit(cx, edges, nnode)
    writes = tuple(name for name in BINDING.writes if name in cx.fields)
    outputs = tuple(cx.fields[name].slot for name in writes)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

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
    def kernel(position, material, rest_length, axial_stiffness, torsional_stiffness, coupling,
               rest_twist, valid, fixed):
        return launch((position, material, rest_length, axial_stiffness, torsional_stiffness, coupling,
                       rest_twist, valid, fixed))

    @nki.jit
    def isolated():
        return launch(())

    types = tuple(np.int32 if name in ('valid', 'fixed') else np.float32 for name in inputs)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel if edges else isolated, shapes[:len(inputs)], types, inputs, writes)


def run(position, edges, material, rest_length, axial_stiffness, torsional_stiffness,
        coupling, rest_twist=0, edge_valid=True, fixed=False):
    """Simulate the extension-twist response on float32 batches, with boolean logical masks."""
    if position.ndim != 3 or position.shape[-1] != 3 or position.dtype != np.float32:
        raise ValueError('expected float32 positions (nenv, nnode, 3)')
    nenv, nnode, _ = position.shape
    kernel = build(nnode, edges)
    shape = (nenv, len(edges))
    material = np.broadcast_to(np.asarray(material, np.float32), position.shape)
    valid = np.broadcast_to(edge_valid, shape)
    fixed = np.broadcast_to(fixed, position.shape[:2])
    if valid.dtype != np.bool_ or fixed.dtype != np.bool_:
        raise ValueError('expected boolean masks')
    params = [np.broadcast_to(np.asarray(value, np.float32), shape) for value in
              (rest_length, axial_stiffness, torsional_stiffness, coupling, rest_twist)]
    rest, axial, torsional, cross, _ = params
    if not all(np.isfinite(value).all() for value in params) or not (rest > 0).all():
        raise ValueError('expected finite parameters and positive rest length')
    if not ((axial > 0) & (torsional > 0) & (cross**2 < axial * torsional)).all():
        raise ValueError('expected positive definite extension-twist stiffness')
    data = _CableData(nenv, position.dtype, position, material, *params, valid, fixed, np.empty(shape, bool),
                      *(np.empty(shape, np.float32) for _ in range(5)), *(np.empty_like(position) for _ in range(4)))
    result = kernel.simulate(data) if nnode else data
    return ExtensionTwist(*(getattr(result, name) for name in BINDING.writes))
