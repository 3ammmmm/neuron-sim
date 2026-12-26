"""Material-frame transverse loads and ordered cable endpoint reduction."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.cable.core.cable_node_force import _runs
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding, make_data_class


class CableShear(NamedTuple):
    strain: np.ndarray
    rate: np.ndarray
    elastic_force: np.ndarray
    damping_force: np.ndarray
    force_start: np.ndarray
    force_end: np.ndarray
    torque_start: np.ndarray
    torque_end: np.ndarray
    node_force: np.ndarray
    node_torque: np.ndarray
    energy: np.ndarray
    dissipation: np.ndarray
    edge_valid: np.ndarray


BINDING = Binding('cable_shear', ('position', 'velocity', 'quat', 'omega', 'rest_length', 'stiffness',
                                  'damping', 'enabled'), CableShear._fields)
_Data = make_data_class(BINDING.reads + BINDING.writes)


def _frame(cx, delta):
    quat = cx.fields['quat']
    length = cx.fields['rest_length']
    squared = cx.temp(*length.shape)
    _math._products(cx, squared, ((quat.cols(col), quat.cols(col)) for col in range(4)))
    magnitude = cx.binary('abs', delta)
    span = cx.temp(*length.shape)
    cx.issue('sum_cols', span, magnitude)
    cx.release(magnitude)
    zero = cx.binary('fill', length, 0.)
    mask = cx.binary('greater', span, zero)
    cx.release(span)
    for value in (squared, length):
        positive = cx.binary('greater', value, zero)
        finite = cx.binary('lt', value, float('inf'))
        cx.issue('mul', mask, mask, positive)
        cx.issue('mul', mask, mask, finite)
        _math._release(cx, positive, finite)
    enabled = cx.select(cx.fields['enabled'], mask, 0.)
    valid = cx.temp(*length.shape, nl.int32)
    cx.issue('greater', valid, enabled, zero)
    _math._release(cx, mask, enabled, zero)
    safe = cx.select(valid, squared, 1.)
    cx.release(squared)
    inverse = emit_rsqrt(cx, safe)
    cx.release(safe)
    unit = cx.temp(*quat.shape)
    for col in range(4):
        component = cx.select(valid, quat.cols(col), 0.)
        cx.issue('mul', unit.cols(col), component, inverse)
        cx.release(component)
    cx.release(inverse)
    matrix = _math.emit_quat_to_mat(cx, unit)
    cx.release(unit)
    cx.fields['edge_valid'] = valid
    return matrix


def _response(cx, matrix, vector, inverse, modulus, length):
    local = cx.temp(vector.shape[0], 2)
    for axis in range(2):
        target = local.cols(axis)
        _math._products(cx, target, ((matrix.cols(3 * row + axis), vector.cols(row)) for row in range(3)))
        projection = cx.select(cx.fields['edge_valid'], target, 0.)
        cx.issue('mul', target, projection, inverse)
        cx.release(projection)
    load = cx.binary('mul', local, modulus)
    world = cx.temp(*vector.shape)
    for row in range(3):
        _math._products(cx, world.cols(row), ((matrix.cols(3 * row + axis), load.cols(axis)) for axis in range(2)))
    work = cx.temp(*length.shape)
    _math._products(cx, work, ((load.cols(axis), local.cols(axis)) for axis in range(2)))
    cx.issue('mul', work, work, length)
    cx.release(load)
    return local, world, work


def emit(cx, edges, nnode):
    fields = cx.fields
    for name in ('node_force', 'node_torque'):
        total = cx.temp(nnode, 3)
        cx.issue('fill', total, total, 0.)
        fields[name] = total
    if not edges:
        return
    start, end = zip(*edges, strict=True)

    def pair(name, op):
        left = _conv.gather_static(cx, fields[name], start)
        right = _conv.gather_static(cx, fields[name], end)
        cx.issue(op, right, right, left)
        cx.release(left)
        return right

    delta = pair('position', 'sub')
    matrix = _frame(cx, delta)
    spin = pair('omega', 'add')
    cx.issue('scale', spin, spin, 0.5)
    transport = _math.emit_cross(cx, spin, delta)
    cx.release(spin)
    relative = pair('velocity', 'sub')
    cx.issue('sub', relative, relative, transport)
    cx.release(transport)
    valid = fields['edge_valid']
    length = cx.select(valid, fields['rest_length'], 0.)
    inverse = emit_recip_or(cx, length, valid, 0.)
    half = cx.binary('scale', length, 0.5)
    fields['strain'], fields['elastic_force'], fields['energy'] = _response(
        cx, matrix, delta, inverse, fields['stiffness'], half)
    cx.release(half)
    fields['rate'], fields['damping_force'], fields['dissipation'] = _response(
        cx, matrix, relative, inverse, fields['damping'], length)
    _math._release(cx, matrix, relative, inverse, length)
    force = cx.binary('add', fields['elastic_force'], fields['damping_force'])
    torque = _math.emit_cross(cx, delta, force)
    cx.release(delta)
    cx.issue('scale', torque, torque, 0.5)
    fields.update(force_start=force, force_end=cx.binary('neg', force), torque_start=torque, torque_end=torque)
    for first, count, left, right in _runs(edges):
        endpoints = ((left, 'start'), (right, 'end'))
        for node, side in (endpoints if left >= right else endpoints[::-1]):
            for kind in ('force', 'torque'):
                total = fields['node_' + kind].rows(node, count)
                cx.issue('add', total, total, fields[kind + '_' + side].rows(first, count))


def build(nnode, edges, G=1):
    if edges.ndim != 2 or edges.shape[1] != 2 or not np.issubdtype(edges.dtype, np.integer):
        raise ValueError('expected integer edges of shape (nedge, 2)')
    edges = tuple(map(tuple, edges.tolist()))
    if nnode < 0 or any(not 0 <= node < nnode for pair in edges for node in pair):
        raise ValueError('node index out of range')
    cx = _conv.Context(G)
    count = len(edges)
    inputs = BINDING.reads if count else ()
    for name, width in zip(inputs, (3, 3, 4, 3, 1, 2, 2, 1), strict=False):
        rows = nnode if name in ('position', 'velocity', 'omega') else count
        cx.fields[name] = cx.temp(rows, width, nl.int32 if name == 'enabled' else nl.float32)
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
    def kernel(position, velocity, quat, omega, rest_length, stiffness, damping, enabled):
        return launch((position, velocity, quat, omega, rest_length, stiffness, damping, enabled))

    @nki.jit
    def isolated():
        return launch(())

    types = (np.float32,) * 7 + (np.int32,) if count else ()
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel if count else isolated, shapes[:len(inputs)], types, inputs, writes)


def prepare(position, edges, velocity, quat, omega, rest_length, stiffness, damping, edge_valid=True):
    nenv, nnode, width = position.shape
    if width != 3 or position.dtype != np.float32:
        raise ValueError('expected float32 position (nenv, nnode, 3)')
    shape = (nenv, len(edges))
    mask = np.broadcast_to(edge_valid, shape)
    if mask.dtype != np.bool_:
        raise ValueError('expected boolean edge mask')

    def pack(value, target):
        return np.broadcast_to(np.asarray(value, np.float32), target)

    return _Data(nenv, position.dtype, position, pack(velocity, position.shape), pack(quat, (*shape, 4)),
                 pack(omega, position.shape), pack(rest_length, shape), pack(stiffness, (*shape, 2)),
                 pack(damping, (*shape, 2)), mask, *(np.empty((*shape, 2), np.float32) for _ in range(2)),
                 *(np.empty((*shape, 3), np.float32) for _ in range(6)), np.empty_like(position),
                 np.empty_like(position), np.empty(shape, np.float32), np.empty(shape, np.float32),
                 np.empty(shape, bool))


def run(position, edges, velocity, quat, omega, rest_length, stiffness, damping, edge_valid=True) -> CableShear:
    data = prepare(position, edges, velocity, quat, omega, rest_length, stiffness, damping, edge_valid)
    result = build(position.shape[1], edges).simulate(data)
    return CableShear(*(getattr(result, name) for name in BINDING.writes))
