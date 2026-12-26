"""Irreversible cable work and explicit thermal feedback on static edges."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.cable.core.cable_axial_force.kernel import _unit_and_length
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding, make_data_class


class CablePlasticHeat(NamedTuple):
    trial_tension: np.ndarray
    yielded: np.ndarray
    tension: np.ndarray
    plastic_stretch: np.ndarray
    plastic_increment: np.ndarray
    elastic_energy: np.ndarray
    viscous_work: np.ndarray
    plastic_work: np.ndarray
    edge_heat: np.ndarray
    node_heat: np.ndarray
    thermostat_heat: np.ndarray
    temperature: np.ndarray
    next_reference_length: np.ndarray
    next_rest_length: np.ndarray


BINDING = Binding('cable_plastic_heat', (
    'position', 'reference_length', 'stiffness', 'yield_tension', 'hardening', 'plastic_stretch',
    'temperature', 'heat_capacity', 'heat_fraction', 'expansion', 'reference_temperature',
    'fixed_temperature', 'valid', 'damping', 'extension_rate', 'dt'), CablePlasticHeat._fields)
_NODES = {'position', 'temperature', 'heat_capacity', 'reference_temperature', 'fixed_temperature',
          'node_heat', 'thermostat_heat'}
_MASKS = {'fixed_temperature', 'valid', 'yielded'}
_CableData = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))


def _thermal_length(cx, endpoints, state, coefficient):
    fields = cx.fields
    change = cx.binary('sub', state, fields['reference_temperature'])
    start, end = (_conv.gather_static(cx, change, indices) for indices in endpoints)
    cx.release(change)
    cx.issue('add', start, start, end)
    cx.release(end)
    cx.issue('scale', start, start, 0.5)
    cx.issue('mul', start, coefficient, start)
    cx.issue('add', start, fields['reference_length'], start)
    return start


def _stretch(cx, length, reference, history, mask):
    rest = cx.binary('add', reference, history)
    taut = cx.binary('greater', length, rest)
    cx.issue('sub', rest, length, rest)
    positive = cx.select(taut, rest, 0.)
    cx.release(rest)
    cx.release(taut)
    result = cx.select(mask, positive, 0.)
    cx.release(positive)
    return result


def _mechanics(cx, endpoints, reference):
    fields = cx.fields
    start, end = (_conv.gather_static(cx, fields['position'], indices) for indices in endpoints)
    cx.issue('sub', end, end, start)
    cx.release(start)
    length, defined = _unit_and_length(cx, end)
    cx.release(end)
    cx.release(defined)
    history, stiffness = fields['plastic_stretch'], fields['stiffness']
    hardening, threshold = fields['hardening'], fields['yield_tension']
    trial = _stretch(cx, length, reference, history, fields['valid'])
    cx.issue('mul', trial, stiffness, trial)
    limit = cx.binary('mul', hardening, history)
    cx.issue('add', limit, threshold, limit)
    yielded = cx.temp(*trial.shape, nl.int32)
    cx.issue('greater', yielded, trial, limit)
    cx.issue('sub', limit, trial, limit)
    denominator = cx.binary('add', stiffness, hardening)
    safe = cx.select(yielded, denominator, 1.)
    cx.release(denominator)
    flow = emit_div(cx, limit, safe)
    cx.release(limit)
    cx.release(safe)
    updated = cx.binary('add', history, flow)
    cx.release(flow)
    updated_masked = cx.select(yielded, updated, history)
    cx.release(updated)
    increment = cx.binary('sub', updated_masked, history)
    strength = cx.binary('add', threshold, hardening)
    zero = cx.binary('fill', trial, 0.)
    active = cx.binary('greater', strength, zero)
    cx.release(strength)
    disabled = cx.binary('le', stiffness, 0.)
    cx.issue('copy_if', active, zero, disabled)
    cx.release(disabled)
    enabled = cx.select(fields['valid'], active, 0.)
    cx.release(active)
    elastic = _stretch(cx, length, reference, updated_masked, enabled)
    cx.release(enabled)
    cx.release(length)
    tension = cx.binary('mul', stiffness, elastic)
    energy = cx.binary('scale', tension, 0.5)
    cx.issue('mul', energy, energy, elastic)
    taut = cx.binary('greater', elastic, zero)
    cx.release(zero)
    cx.release(elastic)
    viscous = cx.binary('mul', fields['damping'], fields['extension_rate'])
    cx.issue('mul', viscous, viscous, fields['extension_rate'])
    cx.issue('mul', viscous, viscous, fields['dt'])
    fields['viscous_work'] = cx.select(taut, viscous, 0.)
    cx.release(viscous)
    cx.release(taut)
    work = cx.binary('mul', tension, increment)
    fields.update(trial_tension=trial, yielded=yielded, plastic_stretch=updated_masked, plastic_increment=increment,
                  tension=tension, elastic_energy=energy, plastic_work=work,
                  edge_heat=cx.binary('mul', fields['heat_fraction'], work))


def emit(cx, endpoints):
    """Accumulate all start shares before end shares, then update each node once."""
    fields = cx.fields
    coefficient = cx.binary('mul', fields['reference_length'], fields['expansion'])
    state, capacity, fixed = fields['temperature'], fields['heat_capacity'], fields['fixed_temperature']
    reference = _thermal_length(cx, endpoints, state, coefficient)
    _mechanics(cx, endpoints, reference)
    cx.release(reference)
    capacities = tuple(_conv.gather_static(cx, capacity, indices) for indices in endpoints)
    total = cx.binary('add', *capacities)
    rise = emit_div(cx, fields['edge_heat'], total)
    cx.release(total)
    received = cx.binary('fill', state, 0.)
    for indices, share in zip(endpoints, capacities, strict=True):
        cx.issue('mul', share, rise, share)
        _conv.scatter_add_static(cx, received, indices, share)
        cx.release(share)
    cx.release(rise)
    removed = cx.select(fixed, received, 0.)
    updated = emit_div(cx, received, capacity)
    cx.issue('add', updated, state, updated)
    cold = cx.binary('le', received, 0.)
    cx.issue('copy_if', updated, state, cold)
    cx.issue('copy_if', updated, state, fixed)
    cx.release(cold)
    reference = _thermal_length(cx, endpoints, updated, coefficient)
    cx.release(coefficient)
    fields.update(node_heat=received, thermostat_heat=removed, temperature=updated, next_reference_length=reference,
                  next_rest_length=cx.binary('add', reference, fields['plastic_stretch']))


def build(edges, nnode, G=1):
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer edges of shape (nedge, 2)')
    if nnode < 0 or any(not 0 <= node < nnode for node in edges.flat):
        raise ValueError('node index out of range')
    cx = _conv.Context(G)
    reads = BINDING.reads if len(edges) else ('temperature',) if nnode else ()
    writes = BINDING.writes if len(edges) else ('node_heat', 'thermostat_heat', 'temperature') if nnode else ()
    for name in reads:
        rows = nnode if name in _NODES else len(edges)
        cx.fields[name] = cx.temp(rows, 3 if name == 'position' else 1, nl.int32 if name in _MASKS else nl.float32)
    if len(edges):
        emit(cx, tuple(tuple(map(int, column)) for column in edges.T))
    elif nnode:
        for name in ('node_heat', 'thermostat_heat'):
            cx.fields[name] = cx.binary('fill', cx.fields['temperature'], 0.)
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
    def kernel(position, reference_length, stiffness, yield_tension, hardening, plastic_stretch, temperature,
               heat_capacity, heat_fraction, expansion, reference_temperature, fixed_temperature, valid,
               damping, extension_rate, dt):
        return launch((position, reference_length, stiffness, yield_tension, hardening, plastic_stretch, temperature,
                       heat_capacity, heat_fraction, expansion, reference_temperature, fixed_temperature, valid,
                       damping, extension_rate, dt))

    @nki.jit
    def isolated(temperature):
        return launch((temperature,))

    @nki.jit
    def empty():
        return launch(())

    function = kernel if len(edges) else isolated if nnode else empty
    types = tuple(np.int32 if name in _MASKS else np.float32 for name in reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        function, shapes[:len(types)], types, reads, writes)


def _pack(position, nedge, inputs):
    if position.ndim != 3 or position.shape[-1] != 3 or position.dtype != np.float32:
        raise ValueError('expected float32 positions of shape (nenv, nnode, 3)')
    values = {'position': position}
    for name in (*BINDING.reads[1:], *BINDING.writes):
        if name in values:
            continue
        shape = position.shape[:2] if name in _NODES else (len(position), nedge)
        if name not in BINDING.reads:
            values[name] = np.empty(shape, bool if name in _MASKS else np.float32)
            continue
        value = np.broadcast_to(np.asarray(inputs[name], None if name in _MASKS else np.float32), shape)
        if name in _MASKS:
            if value.dtype != np.bool_:
                raise ValueError('expected boolean masks')
        elif not np.isfinite(value).all():
            raise ValueError('expected finite material and state fields')
        elif name in ('heat_capacity', 'reference_length') and (value <= 0).any():
            raise ValueError('expected positive capacity and length')
        elif name in ('stiffness', 'yield_tension', 'hardening', 'plastic_stretch', 'damping', 'dt') and (
                value < 0).any():
            raise ValueError('expected nonnegative material, history and timestep')
        elif name == 'heat_fraction' and ((value < 0) | (value > 1)).any():
            raise ValueError('expected heat fraction in [0, 1]')
        values[name] = value
    return _CableData(len(position), position.dtype, **values)


def run(position, edges, reference_length, stiffness, yield_tension, hardening, plastic_stretch,
        temperature, heat_capacity, heat_fraction, expansion, reference_temperature, *,
        fixed_temperature=False, valid=True, damping=0, extension_rate=0, dt=1):
    data = _pack(position, len(edges), locals())
    result = build(edges, position.shape[1]).simulate(data)
    return CablePlasticHeat(*(getattr(result, name) for name in BINDING.writes))
