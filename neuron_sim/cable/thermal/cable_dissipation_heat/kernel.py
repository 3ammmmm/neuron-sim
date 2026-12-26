"""Explicit cable heating with static connectivity and dynamic float32 state."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import emit_dot3
from neuron_sim.cable.core.cable_bending_geometry.kernel import _normalize, _rescale
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding, make_data_class


class CableDissipationHeat(NamedTuple):
    extension_rate: np.ndarray
    elastic_power: np.ndarray
    dissipation_power: np.ndarray
    edge_heat: np.ndarray
    node_heat: np.ndarray
    temperature: np.ndarray
    reference_length: np.ndarray


_MATERIAL = ('rest_length', 'stiffness', 'damping', 'expansion')
_THERMAL = ('temperature', 'reference_temperature', 'heat_capacity')
BINDING = Binding('cable_dissipation_heat', ('position', 'velocity') + _MATERIAL + _THERMAL + ('dt', 'fixed'),
                  CableDissipationHeat._fields)
_CableData = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))


def _difference(cx, values, starts, ends):
    delta = _conv.gather_static(cx, values, ends)
    origin = _conv.gather_static(cx, values, starts)
    cx.issue('sub', delta, delta, origin)
    cx.release(origin)
    return delta


def _thermal_length(cx, temperature, coefficient, starts, ends):
    change = cx.binary('sub', temperature, cx.fields['reference_temperature'])
    length = _conv.gather_static(cx, change, starts)
    other = _conv.gather_static(cx, change, ends)
    cx.release(change)
    cx.issue('add', length, length, other)
    cx.release(other)
    cx.issue('scale', length, length, 0.5)
    cx.issue('mul', length, coefficient, length)
    cx.issue('add', length, cx.fields['rest_length'], length)
    return length


def emit(cx, starts, ends):
    fields = cx.fields
    tangent = _difference(cx, fields['position'], starts, ends)
    undo = _rescale(cx, tangent)
    length, valid = _normalize(cx, tangent, 0.)
    cx.release(valid)
    cx.issue('mul', length, length, undo)
    cx.release(undo)

    velocity = cx.binary('copy', fields['velocity'])
    zero = cx.binary('fill', velocity.cols(0), 0.)
    for axis in range(3):
        cx.issue('copy_if', velocity.cols(axis), zero, fields['fixed'])
    cx.release(zero)
    relative = _difference(cx, velocity, starts, ends)
    cx.release(velocity)
    rate = emit_dot3(cx, relative, tangent)
    cx.release(relative)
    cx.release(tangent)

    coefficient = cx.binary('mul', fields['rest_length'], fields['expansion'])
    frozen = _thermal_length(cx, fields['temperature'], coefficient, starts, ends)
    cx.issue('sub', length, length, frozen)
    cx.issue('mul', length, fields['stiffness'], length)
    cx.issue('mul', length, length, rate)
    power = cx.binary('mul', fields['damping'], rate)
    cx.issue('mul', power, power, rate)
    heat = cx.binary('mul_rows', power, fields['dt'])
    share = cx.binary('scale', heat, 0.5)
    total = cx.binary('fill', fields['temperature'], 0.)
    for endpoints in (starts, ends):
        _conv.scatter_add_static(cx, total, endpoints, share)
    cx.release(share)
    updated = emit_div(cx, total, fields['heat_capacity'])
    cx.issue('add', updated, fields['temperature'], updated)
    committed = _thermal_length(cx, updated, coefficient, starts, ends)
    cx.release(coefficient)
    invalid = cx.binary('le', frozen, 0.)
    cx.issue('copy_if', committed, frozen, invalid)
    cx.release(invalid)
    cx.release(frozen)
    fields.update(extension_rate=rate, elastic_power=length, dissipation_power=power, edge_heat=heat,
                  node_heat=total, temperature=updated, reference_length=committed)


def build(nnode, edges, G=1):
    """Bake only node count and directed edge indices into the program."""
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer edges of shape (nedge, 2)')
    if nnode < 0 or any(not 0 <= node < nnode for node in edges.flat):
        raise ValueError('node index out of range')
    cx = _conv.Context(G)
    inputs = BINDING.reads if len(edges) else ('temperature',)
    writes = BINDING.writes if len(edges) else ('node_heat', 'temperature')
    for name in inputs:
        rows = len(edges) if name in _MATERIAL else (1 if name == 'dt' else nnode)
        width = 3 if name in ('position', 'velocity') else 1
        cx.fields[name] = cx.temp(rows, width, nl.int32 if name == 'fixed' else nl.float32)
    if len(edges):
        emit(cx, *edges.T.tolist())
    else:
        cx.fields['node_heat'] = cx.binary('fill', cx.fields['temperature'], 0.)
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
    def kernel(position, velocity, rest_length, stiffness, damping, expansion, temperature,
               reference_temperature, heat_capacity, dt, fixed):
        return launch((position, velocity, rest_length, stiffness, damping, expansion, temperature,
                       reference_temperature, heat_capacity, dt, fixed))

    @nki.jit
    def isolated(temperature):
        return launch((temperature,))

    types = tuple(np.int32 if name == 'fixed' else np.float32 for name in inputs)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel if len(edges) else isolated, shapes[:len(inputs)], types, inputs, writes)


def run(position, velocity, edges, rest_length, stiffness, damping, expansion,
        temperature, reference_temperature, heat_capacity, dt, fixed=False) -> CableDissipationHeat:
    """Advance temperature only; feed it back alongside the original rest lengths."""
    if position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape:
        raise ValueError('expected matching states of shape (nenv, nnode, 3)')
    if position.dtype != np.float32 or velocity.dtype != np.float32:
        raise ValueError('expected float32 states')
    nenv, nnode = position.shape[:2]
    kernel = build(nnode, edges)
    nodes, segments = (nenv, nnode), (nenv, len(edges))
    fixed = np.broadcast_to(fixed, nodes)
    if fixed.dtype != np.bool_:
        raise ValueError('expected boolean fixed mask')
    values = (rest_length, stiffness, damping, expansion, temperature, reference_temperature, heat_capacity, dt)
    fields = {}
    for name, value in zip(_MATERIAL + _THERMAL + ('dt',), values, strict=True):
        shape = segments if name in _MATERIAL else ((nenv, 1) if name == 'dt' else nodes)
        field = np.broadcast_to(np.asarray(value, np.float32), shape)
        if not np.isfinite(field).all():
            raise ValueError(f'expected finite {name}')
        if name in ('rest_length', 'heat_capacity') and not (field > 0).all():
            raise ValueError(f'expected positive {name}')
        if name in ('stiffness', 'damping', 'dt') and not (field >= 0).all():
            raise ValueError(f'expected nonnegative {name}')
        fields[name] = field
    for name in BINDING.writes:
        if name != 'temperature':
            fields[name] = np.empty(nodes if name == 'node_heat' else segments, np.float32)
    data = _CableData(nenv, np.float32, position=position, velocity=velocity, fixed=fixed, **fields)
    result = kernel.simulate(data) if position.size else data
    if not np.isfinite(result.reference_length).all() or not (result.reference_length > 0).all():
        raise ValueError('expected finite positive thermal reference length')
    return CableDissipationHeat(*(getattr(result, name) for name in BINDING.writes))
