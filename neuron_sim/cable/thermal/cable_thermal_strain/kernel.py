"""Thermal cable loads with static connectivity and runtime temperature history."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import emit_dot3
from neuron_sim.cable.core.cable_axial_force.kernel import _unit_and_length
from neuron_sim.cable.core.cable_node_force import _runs
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding, make_data_class


class CableThermalStrain(NamedTuple):
    thermal_extension: np.ndarray
    reference_length: np.ndarray
    reference_rate: np.ndarray
    extension: np.ndarray
    extension_rate: np.ndarray
    tension: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray


_MATERIAL = ('rest_length', 'stiffness', 'damping', 'expansion')
_TEMPERATURE = ('temperature', 'previous_temperature', 'reference_temperature')
_MASKS = ('fixed', 'tension_only')
BINDING = Binding('cable_thermal_strain', ('position', 'velocity', *_MATERIAL, *_TEMPERATURE, 'dt', *_MASKS),
                  CableThermalStrain._fields)
_CableData = make_data_class(BINDING.reads + BINDING.writes)


def _endpoints(cx, nodes, starts, ends, op):
    left = _conv.gather_static(cx, nodes, starts)
    right = _conv.gather_static(cx, nodes, ends)
    cx.issue(op, right, right, left)
    cx.release(left)
    return right


def _thermal(cx, starts, ends):
    fields = cx.fields
    coefficient = cx.binary('mul', fields['rest_length'], fields['expansion'])
    changes = (('reference_temperature', 'thermal_extension'), ('previous_temperature', 'reference_rate'))
    for baseline, output in changes:
        change = cx.binary('sub', fields['temperature'], fields[baseline])
        mean = _endpoints(cx, change, starts, ends, 'add')
        cx.release(change)
        cx.issue('scale', mean, mean, 0.5)
        cx.issue('mul', mean, mean, coefficient)
        fields[output] = mean
    cx.release(coefficient)
    fields['reference_length'] = cx.binary('add', fields['rest_length'], fields['thermal_extension'])
    inverse = emit_recip(cx, fields['dt'], seed=lambda ctx, value: ctx.binary('recip_exact', value), steps=0)
    cx.issue('mul_rows', fields['reference_rate'], fields['reference_rate'], inverse)
    cx.release(inverse)


def _tension(cx, valid):
    fields = cx.fields
    signed = cx.binary('mul', fields['stiffness'], fields['extension'])
    viscous = cx.binary('mul', fields['damping'], fields['extension_rate'])
    cx.issue('add', signed, signed, viscous)
    cx.release(viscous)
    taut = cx.binary('ge', fields['extension'], 0.)
    nonpositive = cx.binary('le', signed, 0.)
    zero = cx.binary('fill', signed, 0.)
    cx.issue('copy_if', taut, zero, nonpositive)
    cx.release(nonpositive)
    unilateral = cx.select(taut, signed, zero)
    cx.release(taut)
    cx.issue('copy_if', signed, unilateral, fields['tension_only'])
    cx.release(unilateral)
    cx.issue('copy_if', zero, signed, valid)
    cx.release(signed)
    return zero


def emit(cx, edges):
    fields = cx.fields
    starts, ends = zip(*edges, strict=True)
    _thermal(cx, starts, ends)
    tangent = _endpoints(cx, fields['position'], starts, ends, 'sub')
    length, valid = _unit_and_length(cx, tangent)
    fields['extension'] = cx.binary('sub', length, fields['reference_length'])
    cx.release(length)
    speed = cx.binary('copy', fields['velocity'])
    zero = cx.binary('fill', speed.cols(0), 0.)
    for axis in range(3):
        cx.issue('copy_if', speed.cols(axis), zero, fields['fixed'])
    cx.release(zero)
    relative = _endpoints(cx, speed, starts, ends, 'sub')
    cx.release(speed)
    rate = emit_dot3(cx, relative, tangent)
    cx.release(relative)
    cx.issue('sub', rate, rate, fields['reference_rate'])
    fields['extension_rate'] = cx.select(valid, rate, 0.)
    cx.release(rate)
    fields['tension'] = _tension(cx, valid)
    cx.release(valid)
    for axis in range(3):
        cx.issue('mul', tangent.cols(axis), tangent.cols(axis), fields['tension'])
    force = cx.binary('fill', fields['position'], 0.)
    for first, count, left, right in _runs(edges):
        endpoints = ((left, 'add'), (right, 'sub'))
        for node, op in (endpoints if left >= right else endpoints[::-1]):
            total = force.rows(node, count)
            cx.issue(op, total, total, tangent.rows(first, count))
    cx.release(tangent)
    reaction = cx.binary('fill', force, 0.)
    opposite = cx.binary('neg', force)
    for axis in range(3):
        cx.issue('copy_if', reaction.cols(axis), opposite.cols(axis), fields['fixed'])
    cx.release(opposite)
    fields.update(node_force=force, reaction=reaction)


def build(edges, nnode, G=1):
    """Specialize only the nonempty directed graph and batch width."""
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in 'iu' or not len(edges):
        raise ValueError('expected nonempty integer edges of shape (nedge, 2)')
    edges = tuple((int(left), int(right)) for left, right in edges)
    if any(not 0 <= node < nnode for pair in edges for node in pair):
        raise ValueError('node index out of range')
    cx = _conv.Context(G)
    for name in BINDING.reads:
        rows = len(edges) if name in (*_MATERIAL, 'tension_only') else (1 if name == 'dt' else nnode)
        width = 3 if name in ('position', 'velocity') else 1
        cx.fields[name] = cx.temp(rows, width, nl.int32 if name in _MASKS else nl.float32)
    emit(cx, edges)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(position, velocity, rest_length, stiffness, damping, expansion, temperature, previous_temperature,
               reference_temperature, dt, fixed, tension_only):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (position, velocity, rest_length, stiffness, damping, expansion, temperature, previous_temperature,
                  reference_temperature, dt, fixed, tension_only)
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(BINDING.reads)], (np.float32,) * 10 + (np.int32,) * 2)


def run(position, velocity, edges, rest_length, stiffness, damping, expansion,
        temperature, previous_temperature, reference_temperature, dt,
        fixed=False, tension_only=True) -> CableThermalStrain:
    """Simulate one frame; pass the last actual node temperatures as previous_temperature."""
    if position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape:
        raise ValueError('expected matching states of shape (nenv, nnode, 3)')
    dtype = position.dtype
    if dtype != np.float32 or velocity.dtype != dtype:
        raise ValueError('expected matching float32 states')
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer edges of shape (nedge, 2)')
    nenv, nnode = position.shape[:2]
    edge_shape = (nenv, len(edges))
    fixed = np.broadcast_to(fixed, (nenv, nnode))
    tension_only = np.broadcast_to(tension_only, edge_shape)
    if fixed.dtype != np.bool_ or tension_only.dtype != np.bool_:
        raise ValueError('expected boolean masks')
    materials = tuple(np.broadcast_to(np.asarray(value, dtype=dtype), edge_shape)
                      for value in (rest_length, stiffness, damping, expansion))
    temperatures = tuple(np.broadcast_to(np.asarray(value, dtype=dtype), (nenv, nnode))
                         for value in (temperature, previous_temperature, reference_temperature))
    dt = np.broadcast_to(np.asarray(dt, dtype=dtype), (nenv, 1))
    if not all(np.isfinite(value).all() for value in (*materials, *temperatures, dt)):
        raise ValueError('expected finite material parameters, temperatures and timestep')
    if any(value <= 0 for field in (dt, materials[0]) for value in field.flat) or any(
            value < 0 for field in materials[1:3] for value in field.flat):
        raise ValueError('expected positive dt and rest length, nonnegative stiffness and damping')
    outputs = [np.empty(edge_shape, dtype) for _ in range(6)]
    data = _CableData(nenv, dtype, position, velocity, *materials, *temperatures, dt, fixed, tension_only,
                      *outputs, np.zeros_like(position), np.zeros_like(position))
    result = build(edges, nnode).simulate(data) if len(edges) else data
    if any(value <= 0 for value in result.reference_length.flat):
        raise ValueError('thermal reference length must be positive')
    return CableThermalStrain(*(getattr(result, name) for name in BINDING.writes))
