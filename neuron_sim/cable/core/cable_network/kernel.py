"""Fused unilateral cable branches, nodal loads and semi-implicit step."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.cable.core import cable_node_force
from neuron_sim.cable.core.cable_node_step import kernel as cable_node_step
from neuron_sim.primitives.vector_math.kernel import emit_dot3
from neuron_sim.cable.core.cable_axial_force.kernel import _unit_and_length
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding, make_data_class


class CableNetwork(NamedTuple):
    tension: np.ndarray
    force_start: np.ndarray
    force_end: np.ndarray
    node_force: np.ndarray
    support_load: np.ndarray
    reaction: np.ndarray
    position: np.ndarray
    velocity: np.ndarray


_NODES = ('position', 'velocity', 'node_mass', 'external_force', 'dt', 'fixed')
_BRANCHES = ('rest_length', 'stiffness', 'damping', 'edge_enabled')
BINDING = Binding('cable_network', _NODES + _BRANCHES, CableNetwork._fields)
_Data = make_data_class(BINDING.reads + BINDING.writes[:-2])


def _branches(cx, edges):
    fields = cx.fields
    starts, ends = zip(*edges, strict=True)

    def difference(source):
        delta = _conv.gather_static(cx, source, ends)
        origin = _conv.gather_static(cx, source, starts)
        cx.issue('sub', delta, delta, origin)
        cx.release(origin)
        return delta

    tangent = difference(fields['position'])
    length, defined = _unit_and_length(cx, tangent)
    cx.release(defined)
    relative = difference(fields['velocity'])
    rate = emit_dot3(cx, relative, tangent)
    cx.release(relative)
    stretched = cx.binary('greater', length, fields['rest_length'])
    cx.issue('sub', length, length, fields['rest_length'])
    cx.issue('mul', length, length, fields['stiffness'])
    cx.issue('mul', rate, rate, fields['damping'])
    cx.issue('add', length, length, rate)
    cx.release(rate)
    positive = cx.binary('ge', length, 0.)
    cx.issue('mul', stretched, stretched, positive)
    cx.release(positive)
    active = cx.select(fields['edge_enabled'], stretched, 0.)
    cx.release(stretched)
    tension = cx.select(active, length, 0.)
    cx.release(active)
    cx.release(length)
    for axis in range(3):
        cx.issue('mul', tangent.cols(axis), tangent.cols(axis), tension)
    fields.update(tension=tension, force_start=tangent, force_end=cx.binary('neg', tangent))


def emit(cx, edges, nnode):
    """Keep all intermediate loads and the guarded inverse mass in SBUF."""
    fields = cx.fields
    if edges:
        _branches(cx, edges)
    cx.fields = dict(fields)
    if edges:
        cx.fields['edge_valid'] = fields['edge_enabled']
    cable_node_force.emit(cx, edges, nnode)
    cx.release(cx.fields['contribution_count'])
    total = cx.fields['node_force']
    cx.issue('add', total, total, fields['external_force'])
    support = cx.binary('fill', total, 0.)
    for axis in range(3):
        cx.issue('copy_if', support.cols(axis), total.cols(axis), fields['fixed'])
    fields.update(node_force=total, support_load=support, reaction=cx.binary('neg', support))
    free = cx.binary('lt', fields['fixed'], 1.)
    inverse = emit_recip_or(cx, fields['node_mass'], free, 0.)
    cx.release(free)
    valid = cx.temp(nnode, 1, nl.int32)
    cx.issue('fill', valid, valid, 1)
    zero = cx.binary('fill', total, 0.)
    cx.fields.update(inv_mass=inverse, external_acceleration=zero, node_valid=valid)
    cable_node_step.emit(cx)
    fields.update(position=cx.fields['position'], velocity=cx.fields['velocity'])
    for tile in (inverse, valid, zero, cx.fields['active']):
        cx.release(tile)
    cx.fields = fields


def build(edges, nnode, G=1):
    """Specialize only the directed endpoint table, node count and batch width."""
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer edges of shape (nedge, 2)')
    pairs = tuple(map(tuple, edges.tolist()))
    if nnode < 1 or any(not 0 <= node < nnode for pair in pairs for node in pair):
        raise ValueError('expected positive node count and in-range endpoints')
    inputs = BINDING.reads if pairs else _NODES
    writes = BINDING.writes if pairs else BINDING.writes[3:]
    cx = _conv.Context(G)
    for name in inputs:
        rows = len(pairs) if name in _BRANCHES else nnode
        width = 3 if name in ('position', 'velocity', 'external_force') else 1
        dtype = nl.int32 if name in ('fixed', 'edge_enabled') else nl.float32
        cx.fields[name] = cx.temp(rows, width, dtype)
    emit(cx, pairs, nnode)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in writes)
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
    def kernel(position, velocity, node_mass, external_force, dt, fixed, rest_length, stiffness, damping, edge_enabled):
        return launch((position, velocity, node_mass, external_force, dt, fixed,
                       rest_length, stiffness, damping, edge_enabled))

    @nki.jit
    def isolated(position, velocity, node_mass, external_force, dt, fixed):
        return launch((position, velocity, node_mass, external_force, dt, fixed))

    types = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:len(inputs)])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel if pairs else isolated, shapes[:len(inputs)], types, inputs, writes)


def run(position, velocity, node_mass, edges, rest_length, stiffness, damping, external_force, dt,
        fixed=False, edge_enabled=True):
    """Simulate one frame. Boolean edge_enabled broadcasts to (nenv, nedge)."""
    if position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape:
        raise ValueError('expected matching states of shape (nenv, nnode, 3)')
    if position.dtype != np.float32 or velocity.dtype != np.float32:
        raise ValueError('expected float32 states')
    nodes = position.shape[:2]
    kernel = build(edges, nodes[1])
    branches = (nodes[0], len(edges))
    fixed = np.broadcast_to(fixed, nodes)
    enabled = np.broadcast_to(edge_enabled, branches)
    if fixed.dtype != np.bool_ or enabled.dtype != np.bool_:
        raise ValueError('expected boolean fixed and edge_enabled masks')

    def real(value, shape):
        return np.broadcast_to(np.asarray(value, np.float32), shape)

    mass = real(node_mass, nodes)
    if any(not 0 <= value < np.inf or (not held and value == 0)
           for value, held in zip(mass.flat, fixed.flat, strict=True)):
        raise ValueError('expected finite nonnegative mass, positive on free nodes')
    rest, spring, damper = (real(value, branches) for value in (rest_length, stiffness, damping))
    if any(not 0 < value < np.inf for value in rest.flat):
        raise ValueError('expected finite positive rest lengths')
    if any(not 0 <= value < np.inf for array in (spring, damper) for value in array.flat):
        raise ValueError('expected finite nonnegative stiffness and damping')
    data = _Data(nodes[0], position.dtype, position, velocity, mass, real(external_force, position.shape),
                 real(dt, nodes), fixed, rest, spring, damper, enabled, np.empty_like(rest),
                 np.empty((*branches, 3), np.float32), np.empty((*branches, 3), np.float32),
                 np.empty_like(position), np.empty_like(position), np.empty_like(position))
    result = kernel.simulate(data)
    return CableNetwork(*(getattr(result, name) for name in BINDING.writes))
