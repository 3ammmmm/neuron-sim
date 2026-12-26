"""Sustained cable endpoint release and one nodal commit per frame."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.cable.core.cable_node_step import kernel as cable_node_step
from neuron_sim.primitives.vector_math.kernel import _join, _release, _scale, emit_dot3
from neuron_sim.cable.core.cable_axial_damping.kernel import _difference
from neuron_sim.cable.core.cable_axial_force.kernel import _unit_and_length
from neuron_sim.cable.core.cable_node_force import _runs
from neuron_sim.types import Binding, make_data_class


class CableRelease(NamedTuple):
    connected: np.ndarray
    overload_time: np.ndarray
    released: np.ndarray
    tension: np.ndarray
    binding_force: np.ndarray
    reaction: np.ndarray
    node_force: np.ndarray
    position: np.ndarray
    velocity: np.ndarray


_NODE = ('position', 'velocity', 'inv_mass', 'external_force', 'dt', 'node_valid', 'fixed')
_EDGE = ('rest_length', 'stiffness', 'damping', 'edge_valid')
_END = ('binding_force', 'connected', 'overload_time', 'threshold', 'duration', 'reconnect')
_MASKS = ('connected', 'reconnect', 'node_valid', 'edge_valid', 'fixed', 'released')
BINDING = Binding('cable_release', _NODE + _EDGE + _END, CableRelease._fields)
_CableData = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))


def _axial(cx, edges):
    fields = cx.fields
    starts, ends = zip(*edges, strict=True)
    nodes = cx.binary('ge', fields['node_valid'], 1.)
    enabled = cx.binary('ge', fields['edge_valid'], 1.)
    for indices in (starts, ends):
        valid = _conv.gather_static(cx, nodes, indices)
        cx.issue('mul', enabled, enabled, valid)
        cx.release(valid)
    cx.release(nodes)

    def difference(name, mask):
        start = _conv.gather_static(cx, fields[name], starts)
        end = _conv.gather_static(cx, fields[name], ends)
        delta = _difference(cx, start, end, mask)
        _release(cx, start, end)
        return delta

    tangent = difference('position', enabled)
    length, defined = _unit_and_length(cx, tangent)
    relative = difference('velocity', defined)
    rate = emit_dot3(cx, relative, tangent)
    cx.issue('mul', rate, rate, fields['damping'])
    cx.issue('sub', length, length, fields['rest_length'])
    cx.issue('mul', length, length, fields['stiffness'])
    signed = cx.select(defined, length, 0.)
    cx.issue('add', signed, signed, rate)
    _release(cx, length, defined, relative, rate)
    positive = cx.binary('ge', signed, 0.)
    fields['tension'] = cx.select(positive, signed, 0.)
    force = _scale(cx, signed, tangent)
    _release(cx, positive, signed, tangent)
    return enabled, force


def _events(cx, enabled):
    fields = cx.fields
    shape = fields['connected'].shape
    valid = _join(cx, enabled, enabled)
    tension = _join(cx, fields['tension'], fields['tension'])
    over = cx.binary('greater', tension, fields['threshold'])
    cx.release(tension)
    attached = cx.binary('ge', fields['connected'], 1.)
    reconnect = cx.binary('ge', fields['reconnect'], 1.)
    cx.issue('mul', reconnect, reconnect, valid)
    cx.issue('mul', over, over, valid)
    cx.issue('mul', over, over, attached)
    zero = cx.binary('fill', over, 0.)
    cx.issue('copy_if', over, zero, reconnect)
    cx.issue('copy_if', attached, reconnect, reconnect)
    cx.release(reconnect)
    step = cx.binary('fill', enabled, 1.)
    cx.issue('mul_rows', step, step, fields['dt'])
    elapsed = _join(cx, step, step)
    cx.release(step)
    history = fields['overload_time']
    cx.issue('add', elapsed, history, elapsed)
    pending = cx.binary('greater', fields['duration'], elapsed)
    released = cx.temp(*shape, nl.int32)
    cx.issue('greater', released, over, pending)
    cx.issue('copy_if', attached, zero, released)
    cx.issue('mul', pending, pending, over)
    timer = cx.select(pending, elapsed, 0.)
    connected = cx.temp(*shape, nl.int32)
    cx.issue('ge', connected, attached, 1.)
    fields.update(connected=connected, released=released, overload_time=cx.select(valid, timer, history))
    _release(cx, zero, pending, over, elapsed, timer)
    cx.issue('mul', attached, attached, valid)
    cx.release(valid)
    prescribed = fields['binding_force']
    applied = cx.binary('fill', prescribed, 0.)
    for col in range(6):
        cx.issue('copy_if', applied.cols(col), prescribed.cols(col), attached.cols(col // 3))
    cx.release(attached)
    fields.update(binding_force=applied, reaction=cx.binary('neg', applied))
    return applied


def emit(cx, edges, nnode):
    """Reduce axial and support loads separately, then advance the shared nodes once."""
    fields = cx.fields
    force = cx.temp(nnode, 3)
    cx.issue('fill', force, force, 0.)
    if edges:
        enabled, axial = _axial(cx, edges)
        applied = _events(cx, enabled)
        supports = cx.binary('fill', force, 0.)
        for first, length, left, right in _runs(edges):
            for side in ((0, 1) if left >= right else (1, 0)):
                node = (left, right)[side]
                total = force.rows(node, length)
                load = supports.rows(node, length)
                cx.issue('sub' if side else 'add', total, total, axial.rows(first, length))
                cx.issue('add', load, load, applied.rows(first, length).cols(3 * side, 3))
        _release(cx, enabled, axial)
    for axis in range(3):
        external = cx.select(fields['node_valid'], fields['external_force'].cols(axis), 0.)
        cx.issue('add', force.cols(axis), force.cols(axis), external)
        cx.release(external)
    if edges:
        cx.issue('add', force, force, supports)
        cx.release(supports)
    fields['node_force'] = force
    step = cx.binary('fill', fields['inv_mass'], 1.)
    cx.issue('mul_rows', step, step, fields['dt'])
    fixed = cx.binary('le', fields['inv_mass'], 0.)
    one = cx.binary('fill', fixed, 1.)
    cx.issue('copy_if', fixed, one, fields['fixed'])
    cx.release(one)
    acceleration = cx.binary('fill', force, 0.)
    cx.fields = dict(fields, dt=step, fixed=fixed, external_acceleration=acceleration)
    cable_node_step.emit(cx)
    fields.update(position=cx.fields['position'], velocity=cx.fields['velocity'])
    _release(cx, step, fixed, acceleration, cx.fields['active'])
    cx.fields = fields


def build(edges, nnode, G=1):
    """Specialize only the directed graph, node count and batch width."""
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer edges of shape (nedge, 2)')
    edges = tuple((int(start), int(end)) for start, end in edges)
    if nnode < 1 or any(not 0 <= node < nnode for pair in edges for node in pair):
        raise ValueError('invalid node count or index')
    cx = _conv.Context(G)
    reads = BINDING.reads if edges else _NODE
    writes = BINDING.writes if edges else ('node_force', 'position', 'velocity')
    for name in reads:
        rows = nnode if name in _NODE else len(edges)
        width = 3 if name in ('position', 'velocity', 'external_force') else 1
        if name in _END:
            width = 6 if name == 'binding_force' else 2
        cx.fields[name] = cx.temp(1 if name == 'dt' else rows, width, nl.int32 if name in _MASKS else nl.float32)
    emit(cx, edges, nnode)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in writes)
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
    def kernel(position, velocity, inv_mass, external_force, dt, node_valid, fixed, rest_length, stiffness,
               damping, edge_valid, binding_force, connected, overload_time, threshold, duration, reconnect):
        return launch((position, velocity, inv_mass, external_force, dt, node_valid, fixed, rest_length, stiffness,
                       damping, edge_valid, binding_force, connected, overload_time, threshold, duration, reconnect))

    @nki.jit
    def isolated(position, velocity, inv_mass, external_force, dt, node_valid, fixed):
        return launch((position, velocity, inv_mass, external_force, dt, node_valid, fixed))

    types = tuple(np.int32 if name in _MASKS else np.float32 for name in reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel if edges else isolated, shapes[:len(reads)], types, reads, writes)


def pack(position, velocity, inv_mass, edges, rest_length, stiffness, damping, external_force, dt,
         binding_force, connected, overload_time, threshold, duration, reconnect=False,
         edge_valid=True, node_valid=True, fixed=False):
    """Validate and broadcast the inputs without evaluating any physics."""
    inputs = locals()
    if position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape:
        raise ValueError('expected matching (nenv, nnode, 3) states')
    if position.dtype != np.float32 or velocity.dtype != position.dtype:
        raise ValueError('expected float32 states')
    nenv, nnode = position.shape[:2]
    edge_shape = (nenv, len(edges))
    arrays = {}
    for name in BINDING.reads:
        shape = (nenv, nnode) if name in _NODE else edge_shape
        if name in ('position', 'velocity', 'external_force'):
            shape = position.shape
        elif name == 'dt':
            shape = (nenv, 1)
        elif name in _END:
            shape = (*edge_shape, 2, 3) if name == 'binding_force' else (*edge_shape, 2)
        value = np.asarray(inputs[name], dtype=None if name in _MASKS else np.float32)
        if name in _MASKS and value.dtype != np.bool_:
            raise ValueError(f'expected boolean {name}')
        if name in ('inv_mass', 'rest_length', 'stiffness', 'damping', 'dt', 'overload_time', 'threshold', 'duration'):
            if any(not 0 <= item < np.inf or (name == 'rest_length' and item == 0) for item in value.flat):
                raise ValueError(f'invalid {name}')
        arrays[name] = np.broadcast_to(value, shape)
    return _CableData(nenv, position.dtype, **arrays, released=np.empty((*edge_shape, 2), bool),
                      tension=np.empty(edge_shape, np.float32), reaction=np.empty_like(arrays['binding_force']),
                      node_force=np.empty_like(position))


def run(position, velocity, inv_mass, edges, rest_length, stiffness, damping, external_force, dt,
        binding_force, connected, overload_time, threshold, duration, reconnect=False,
        edge_valid=True, node_valid=True, fixed=False) -> CableRelease:
    data = pack(**locals())
    result = build(edges, position.shape[1]).simulate(data)
    return CableRelease(*(getattr(result, name) for name in BINDING.writes))
