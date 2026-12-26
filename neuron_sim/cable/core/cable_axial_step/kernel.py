"""Fused axial spring-damper and semi-implicit cable step."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.cable.core import cable_node_force
from neuron_sim.cable.core.cable_node_step import kernel as cable_node_step
from neuron_sim.primitives.vector_math.kernel import emit_dot3
from neuron_sim.cable.core.cable_axial_damping.kernel import _difference
from neuron_sim.cable.core.cable_axial_force.kernel import _unit_and_length
from neuron_sim.types import Binding, make_data_class


class CableAxialStep(NamedTuple):
    tension: np.ndarray
    node_force: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    edge_valid: np.ndarray
    active: np.ndarray


_NODES = ('position', 'velocity', 'inv_mass', 'external_force', 'dt', 'node_valid', 'fixed')
_EDGES = ('rest_length', 'stiffness', 'damping', 'edge_enabled')
BINDING = Binding('cable_axial_step', _NODES + _EDGES, CableAxialStep._fields)
_CableData = make_data_class(BINDING.reads + ('tension', 'node_force', 'edge_valid', 'active'))


def _delta(cx, source, starts, ends, valid):
    left = _conv.gather_static(cx, source, starts)
    right = _conv.gather_static(cx, source, ends)
    delta = _difference(cx, left, right, valid)
    cx.release(left)
    cx.release(right)
    return delta


def _axial(cx, starts, ends):
    fields = cx.fields
    enabled = cx.binary('copy', fields['edge_enabled'])
    for indices in (starts, ends):
        mask = _conv.gather_static(cx, fields['node_valid'], indices)
        cx.issue('mul', enabled, enabled, mask)
        cx.release(mask)
    tangent = _delta(cx, fields['position'], starts, ends, enabled)
    cx.release(enabled)
    magnitude = cx.binary('abs', tangent)
    finite = cx.binary('lt', magnitude, float('inf'))
    infinite = cx.binary('ge', magnitude, float('inf'))
    cx.release(magnitude)
    regular = cx.temp(len(starts), 1)
    unbounded = cx.temp(len(starts), 1)
    cx.issue('min_cols', regular, finite)
    cx.issue('sum_cols', unbounded, infinite)
    cx.release(finite)
    cx.release(infinite)
    length, defined = _unit_and_length(cx, tangent)
    cx.issue('mul', defined, defined, regular)
    cx.release(regular)
    one = cx.binary('fill', defined, 1.)
    cx.issue('copy_if', defined, one, unbounded)
    cx.release(one)
    valid = cx.temp(*defined.shape, nl.int32)
    cx.issue('copy', valid, defined)
    cx.release(defined)
    relative = _delta(cx, fields['velocity'], starts, ends, valid)
    rate = emit_dot3(cx, relative, tangent)
    cx.release(relative)
    cx.issue('mul', rate, rate, fields['damping'])
    cx.issue('sub', length, length, fields['rest_length'])
    cx.issue('mul', length, length, fields['stiffness'])
    cx.issue('add', length, length, rate)
    cx.release(rate)
    undefined = cx.binary('fill', length, float('nan'))
    cx.issue('copy_if', length, undefined, unbounded)
    cx.release(undefined)
    cx.release(unbounded)
    tension = cx.select(valid, length, 0.)
    cx.release(length)
    for axis in range(3):
        cx.issue('mul', tangent.cols(axis), tangent.cols(axis), tension)
    fields.update(tension=tension, edge_valid=valid, force_start=tangent, force_end=cx.binary('neg', tangent))


def emit(cx, edges, nnode, *, axial=None, node_step=None):
    """Consume static ordered pairs and runtime SBUF fields without overwriting inputs."""
    fields = cx.fields
    if axial is not None:
        axial(cx, edges, nnode)
    else:
        if edges:
            _axial(cx, *zip(*edges, strict=True))
        cable_node_force.emit(cx, edges, nnode)
        cx.release(fields.pop('contribution_count'))
        if edges:
            cx.release(fields.pop('force_start'))
            cx.release(fields.pop('force_end'))
    force = fields['node_force']
    for axis in range(3):
        load = cx.select(fields['node_valid'], fields['external_force'].cols(axis), 0.)
        cx.issue('add', force.cols(axis), force.cols(axis), load)
        cx.release(load)
    fixed = fields['fixed']
    immobile = cx.binary('le', fields['inv_mass'], 0.)
    pinned = cx.binary('copy', fixed)
    cx.issue('copy_if', immobile, pinned, fixed)
    cx.release(pinned)
    fields['fixed'] = immobile
    fields['external_acceleration'] = cx.binary('fill', force, 0.)
    if node_step is None:
        cable_node_step.emit(cx)
    else:
        node_step(cx, edges, nnode)
    fields['fixed'] = fixed
    cx.release(immobile)
    cx.release(fields.pop('external_acceleration'))


def build(edges, nnode, G=1):
    """Specialize connectivity, leaving all material and state fields dynamic."""
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer edges of shape (nedge, 2)')
    if nnode < 1 or np.any(edges < 0) or np.any(edges >= nnode):
        raise ValueError('node index out of range')
    pairs = tuple((int(left), int(right)) for left, right in edges)
    inputs = BINDING.reads if pairs else _NODES
    writes = BINDING.writes if pairs else ('node_force', 'position', 'velocity', 'active')
    cx = _conv.Context(G)
    types = []
    for name in inputs:
        width = 3 if name in ('position', 'velocity', 'external_force') else 1
        mask = name in ('node_valid', 'fixed', 'edge_enabled')
        types.append(np.int32 if mask else np.float32)
        cx.fields[name] = cx.temp(len(pairs) if name in _EDGES else nnode, width, nl.int32 if mask else nl.float32)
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
    def kernel(position, velocity, inv_mass, external_force, dt, node_valid, fixed,
               rest_length, stiffness, damping, edge_enabled):
        return launch((position, velocity, inv_mass, external_force, dt, node_valid, fixed,
                       rest_length, stiffness, damping, edge_enabled))

    @nki.jit
    def isolated(position, velocity, inv_mass, external_force, dt, node_valid, fixed):
        return launch((position, velocity, inv_mass, external_force, dt, node_valid, fixed))

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel if pairs else isolated, shapes[:len(inputs)], tuple(types), inputs, writes)


def pack(position, velocity, inv_mass, edges, rest_length, stiffness, damping, external_force, dt,
         edge_valid=True, node_valid=True, fixed=False):
    """Broadcast and validate raw inputs; no geometry or forces are computed here."""
    if position.ndim != 3 or position.shape[-1] != 3 or position.shape != velocity.shape:
        raise ValueError('expected matching states of shape (nenv, nnode, 3)')
    if position.dtype != np.float32 or velocity.dtype != position.dtype:
        raise ValueError('expected float32 states')
    nodes = position.shape[:2]
    segments = (nodes[0], len(edges))
    edge_valid = np.broadcast_to(edge_valid, segments)
    node_valid = np.broadcast_to(node_valid, nodes)
    fixed = np.broadcast_to(fixed, nodes)
    if any(mask.dtype != np.bool_ for mask in (edge_valid, node_valid, fixed)):
        raise ValueError('expected boolean masks')
    inv_mass = np.broadcast_to(np.asarray(inv_mass, np.float32), nodes)
    rest, spring, damper = (np.broadcast_to(np.asarray(value, np.float32), segments)
                            for value in (rest_length, stiffness, damping))
    if not np.all(np.isfinite(rest) & (rest > 0)):
        raise ValueError('rest_length must be finite and positive')
    if not all(np.all(np.isfinite(value) & (value >= 0)) for value in (spring, damper, inv_mass)):
        raise ValueError('stiffness, damping and inverse mass must be finite and nonnegative')
    external = np.broadcast_to(np.asarray(external_force, np.float32), position.shape)
    step = np.broadcast_to(np.asarray(dt, np.float32), nodes)
    return _CableData(nodes[0], position.dtype, position, velocity, inv_mass, external, step, node_valid, fixed,
                      rest, spring, damper, edge_valid, np.empty_like(rest), np.empty_like(position),
                      np.empty_like(edge_valid), np.empty_like(node_valid))


def run(position, velocity, inv_mass, edges, rest_length, stiffness, damping, external_force, dt,
        edge_valid=True, node_valid=True, fixed=False) -> CableAxialStep:
    data = pack(position, velocity, inv_mass, edges, rest_length, stiffness, damping, external_force, dt,
                edge_valid, node_valid, fixed)
    result = build(edges, position.shape[1]).simulate(data)
    return CableAxialStep(*(getattr(result, name) for name in BINDING.writes))
