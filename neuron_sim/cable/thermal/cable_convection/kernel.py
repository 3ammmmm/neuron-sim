"""Forced convection and one thermal step on a static cable graph."""

from math import tau
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import emit_cross, emit_dot3
from neuron_sim.cable.core.cable_bending_geometry.kernel import _normalize, _rescale
from neuron_sim.cable.core.cable_node_force import _runs
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding, make_data_class


class CableConvection(NamedTuple):
    valid: np.ndarray
    area: np.ndarray
    axial_speed: np.ndarray
    transverse_speed: np.ndarray
    endpoint_power: np.ndarray
    node_heat: np.ndarray
    external_heat: np.ndarray
    boundary_heat: np.ndarray
    temperature: np.ndarray


_VECTORS = ('position', 'velocity', 'flow')
_SEGMENTS = ('radius', 'axial_transfer', 'transverse_transfer')
BINDING = Binding('cable_convection', _VECTORS + ('radius', 'temperature', 'ambient_temperature', 'heat_capacity',
                                                'axial_transfer', 'transverse_transfer', 'dt', 'fixed'),
                  CableConvection._fields)
_CableData = make_data_class(BINDING.reads + BINDING.writes[:-1])


def _geometry(cx, starts, ends):
    position, radius = cx.fields['position'], cx.fields['radius']
    tangent = _conv.gather_static(cx, position, ends)
    origin = _conv.gather_static(cx, position, starts)
    cx.issue('sub', tangent, tangent, origin)
    cx.release(origin)
    undo = _rescale(cx, tangent)
    length, nonzero = _normalize(cx, tangent, 0.)
    cx.issue('mul', length, length, undo)
    cx.release(undo)
    area = cx.binary('scale', radius, tau)
    cx.issue('mul', area, area, length)
    cx.release(length)
    zero = cx.binary('fill', radius, 0.)
    disabled = cx.binary('le', radius, 0.)
    for axis in range(3):
        cx.issue('copy_if', tangent.cols(axis), zero, disabled)
    cx.issue('copy_if', nonzero, zero, disabled)
    valid = cx.temp(len(starts), 1, nl.int32)
    cx.issue('copy', valid, nonzero)
    for tile in (zero, disabled, nonzero):
        cx.release(tile)
    cx.fields.update(valid=valid, area=area)
    return tangent


def _speeds(cx, tangent, endpoints):
    fields = cx.fields
    relative = cx.binary('sub', fields['velocity'], fields['flow'])
    axial, transverse = (cx.temp(tangent.shape[0], 2) for _ in range(2))
    for side, nodes in enumerate(endpoints):
        motion = _conv.gather_static(cx, relative, nodes)
        projection = emit_dot3(cx, tangent, motion)
        cx.issue('abs', axial.cols(side), projection)
        cx.release(projection)
        cross = emit_cross(cx, tangent, motion)
        cx.release(motion)
        square = emit_dot3(cx, cross, cross)
        cx.release(cross)
        cx.issue('copy', transverse.cols(side), square)
        cx.release(square)
    cx.release(relative)
    zero = cx.binary('le', transverse, 0.)
    safe = cx.binary('fill', transverse, 1.)
    cx.issue('copy_if', transverse, safe, zero)
    inverse = emit_rsqrt(cx, transverse)
    cx.issue('mul', transverse, transverse, inverse)
    cx.issue('fill', safe, safe, 0.)
    cx.issue('copy_if', transverse, safe, zero)
    for tile in (zero, safe, inverse):
        cx.release(tile)
    fields.update(axial_speed=axial, transverse_speed=transverse)


def _integrate(cx, endpoints):
    fields = cx.fields
    difference = cx.binary('sub', fields['ambient_temperature'], fields['temperature'])
    transfer, delta = (cx.temp(*fields['axial_speed'].shape) for _ in range(2))
    for side, nodes in enumerate(endpoints):
        sample = _conv.gather_static(cx, difference, nodes)
        cx.issue('copy', delta.cols(side), sample)
        cx.release(sample)
        target = transfer.cols(side)
        cx.issue('mul', target, fields['axial_speed'].cols(side), fields['axial_transfer'])
        term = cx.binary('mul', fields['transverse_speed'].cols(side), fields['transverse_transfer'])
        cx.issue('add', target, target, term)
        cx.release(term)
    cx.release(difference)
    common = cx.binary('add', transfer.cols(0), transfer.cols(1))
    total = cx.binary('add', delta.cols(0), delta.cols(1))
    cx.issue('mul', common, common, total)
    cx.release(total)
    power = cx.binary('scale', transfer, 2.)
    cx.release(transfer)
    cx.issue('mul', power, power, delta)
    cx.release(delta)
    for side in range(2):
        part = power.cols(side)
        cx.issue('add', part, common, part)
        cx.issue('mul', part, fields['area'], part)
    cx.release(common)
    cx.issue('scale', power, power, 1. / 12.)
    fields['endpoint_power'] = power


def _commit(cx, endpoints):
    fields = cx.fields
    power, dt = fields['endpoint_power'], fields['dt']
    external = cx.binary('add', power.cols(0), power.cols(1))
    cx.issue('mul_rows', external, external, dt)
    cx.issue('neg', external, external)
    heat = cx.binary('fill', fields['temperature'], 0.)
    shares = [cx.binary('mul_rows', power.cols(side), dt) for side in range(2)]
    for first, count, left, right in _runs(tuple(zip(*endpoints, strict=True))):
        groups = ((left, shares[0]), (right, shares[1]))
        for node, share in (groups if left >= right else groups[::-1]):
            target = heat.rows(node, count)
            cx.issue('add', target, target, share.rows(first, count))
    for share in shares:
        cx.release(share)
    capacity = fields['heat_capacity']
    held = cx.binary('le', capacity, 0.)
    one = cx.binary('fill', capacity, 1.)
    cx.issue('copy_if', held, one, fields['fixed'])
    boundary = cx.select(held, heat, 0.)
    magnitude = cx.binary('abs', heat)
    inactive = cx.binary('le', magnitude, 0.)
    cx.release(magnitude)
    cx.issue('copy_if', inactive, one, held)
    cx.release(held)
    safe = cx.select(inactive, one, capacity)
    cx.release(one)
    updated = emit_div(cx, heat, safe)
    cx.release(safe)
    cx.issue('add', updated, fields['temperature'], updated)
    cx.issue('copy_if', updated, fields['temperature'], inactive)
    cx.release(inactive)
    fields.update(node_heat=heat, external_heat=external, boundary_heat=boundary, temperature=updated)


def emit(cx, starts, ends):
    """Compute current geometry and all endpoint contributions before committing nodes."""
    if not starts:
        for name in ('node_heat', 'boundary_heat'):
            cx.fields[name] = cx.binary('fill', cx.fields['temperature'], 0.)
        return
    tangent = _geometry(cx, starts, ends)
    endpoints = starts, ends
    _speeds(cx, tangent, endpoints)
    cx.release(tangent)
    _integrate(cx, endpoints)
    _commit(cx, endpoints)


def build(nnode, edges, G=1):
    """Only connectivity, node count and batch width are static."""
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer edges (edge, 2)')
    starts, ends = edges.T.tolist()
    if any(node < 0 or node >= nnode for node in starts + ends):
        raise IndexError('node index out of range')
    cx = _conv.Context(G)
    reads = BINDING.reads if starts else ('temperature',)
    for name in reads:
        rows = len(starts) if name in _SEGMENTS else (1 if name == 'dt' else nnode)
        cx.fields[name] = cx.temp(rows, 3 if name in _VECTORS else 1, nl.int32 if name == 'fixed' else nl.float32)
    emit(cx, starts, ends)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    writes = tuple(name for name in BINDING.writes if name in cx.fields)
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
    def kernel(position, velocity, flow, radius, temperature, ambient_temperature, heat_capacity,
               axial_transfer, transverse_transfer, dt, fixed):
        return launch((position, velocity, flow, radius, temperature, ambient_temperature, heat_capacity,
                       axial_transfer, transverse_transfer, dt, fixed))

    @nki.jit
    def isolated(temperature):
        return launch((temperature,))

    types = tuple(np.int32 if name == 'fixed' else np.float32 for name in reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel if starts else isolated, shapes[:len(reads)], types, reads, writes)


def _pack(position, velocity, edges, flow, radius, temperature, ambient_temperature,
          heat_capacity, axial_transfer, transverse_transfer, dt, fixed=False):
    if position.ndim != 3 or position.shape[-1] != 3 or position.dtype != np.float32:
        raise ValueError('expected float32 positions (env, node, 3)')
    nodes = position.shape[:2]
    if velocity.shape != position.shape or temperature.shape != nodes:
        raise ValueError('inconsistent nodal shapes')
    if velocity.dtype != position.dtype or temperature.dtype != position.dtype:
        raise TypeError('expected matching float32 states')
    segments = (nodes[0], len(edges))

    def field(value, shape, nonnegative=False):
        array = np.broadcast_to(np.asarray(value, np.float32), shape)
        if not np.isfinite(array).all() or (nonnegative and (array < 0).any()):
            raise ValueError('nonfinite input or negative physical parameter')
        return array

    for state in (position, velocity, temperature):
        field(state, state.shape)
    return _CableData(nodes[0], np.float32, position, velocity, field(flow, position.shape),
                      field(radius, segments, True), temperature, field(ambient_temperature, nodes),
                      field(heat_capacity, nodes, True), field(axial_transfer, segments, True),
                      field(transverse_transfer, segments, True), np.broadcast_to(field(dt, (), True), nodes[:1]),
                      np.broadcast_to(np.asarray(fixed, bool), nodes), np.empty(segments, bool),
                      np.empty(segments, np.float32), *(np.empty((*segments, 2), np.float32) for _ in range(3)),
                      np.empty_like(temperature), np.empty(segments, np.float32), np.empty_like(temperature))


def run(position, velocity, edges, flow, radius, temperature, ambient_temperature,
        heat_capacity, axial_transfer, transverse_transfer, dt, fixed=False) -> CableConvection:
    """Run the float32 batch in NKI simulation, returning fields in the reference's order."""
    data = _pack(position, velocity, edges, flow, radius, temperature, ambient_temperature,
                 heat_capacity, axial_transfer, transverse_transfer, dt, fixed)
    kernel = build(position.shape[1], edges)
    if position.size:
        data = kernel.simulate(data)
    return CableConvection(*(getattr(data, name) for name in BINDING.writes))
