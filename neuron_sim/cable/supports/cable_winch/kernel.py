"""Fused bounded drum motion, unilateral projection and signed drive work."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.cable.core.cable_tension_limit import kernel as cable_tension_limit
from neuron_sim.types import Binding, make_data_class


class CableWinch(NamedTuple):
    length: np.ndarray
    actual_change: np.ndarray
    tension: np.ndarray
    work: np.ndarray
    reaction: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    no_response: np.ndarray


BINDING = Binding('cable_winch', ('initial_position', 'initial_velocity', 'inv_mass', 'initial_length', 'speed',
                                  'min_length', 'max_length', 'external_force', 'dt'), CableWinch._fields)
_CableData = make_data_class(BINDING.reads + BINDING.writes)


def emit(cx, edges, iterations):
    fields = cx.fields
    old, lower, upper = fields['initial_length'], fields['min_length'], fields['max_length']
    length = cx.binary('mul_rows', fields['speed'], fields['dt'])
    cx.issue('add', length, old, length)
    clipped = cx.binary('greater', lower, length)
    cx.issue('copy_if', length, lower, clipped)
    cx.issue('greater', clipped, length, upper)
    cx.issue('copy_if', length, upper, clipped)
    cx.release(clipped)
    fields['length'] = length
    change = fields['actual_change'] = cx.binary('sub', length, old)

    fields['max_length'] = length
    cable_tension_limit.emit(cx, edges, iterations)
    fields['max_length'] = upper
    cx.release(fields.pop('predicted_position'))
    work = fields['work'] = cx.binary('neg', fields['tension'])
    cx.issue('mul', work, work, change)

    weights = fields['inv_mass']
    totals = cx.temp(*length.shape) if edges else cx.binary('fill', length, 0.)
    for index, (start, end) in enumerate(edges):
        cx.issue('add', totals.rows(index, 1), weights.rows(start, 1), weights.rows(end, 1))
    mask = fields['no_response'] = cx.temp(*length.shape, dtype=nl.int32)
    cx.issue('le', mask, totals, 0.)
    cx.release(totals)


def build(nnode, edges, iterations, G=1):
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer (nedge, 2) edges')
    if nnode < 0 or any(not 0 <= node < nnode for node in edges.flat):
        raise ValueError('node index out of range')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    cx = _conv.Context(G)
    vector = (nnode, 3)
    edge = (max(1, len(edges)), 1)
    sizes = (vector, vector, (nnode, 1), edge, edge, edge, edge, vector, (1, 1))
    for name, size in zip(BINDING.reads, sizes, strict=True):
        cx.fields[name] = cx.temp(*size)
    emit(cx, edges.tolist(), int(iterations))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(sizes) + len(outputs)

    @nki.jit
    def kernel(initial_position, initial_velocity, inv_mass, initial_length, speed, min_length, max_length,
               external_force, dt):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (initial_position, initial_velocity, inv_mass, initial_length, speed, min_length, max_length,
                  external_force, dt)
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.slot_bytes, kernel, shapes[:len(sizes)])


def prepare(position, velocity, inv_mass, edges, length, speed, min_length, max_length, external_force, dt, iterations):
    if position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape:
        raise ValueError('expected matching (nenv, nnode, 3) states')
    if position.dtype != np.float32 or velocity.dtype != position.dtype:
        raise ValueError('expected float32 states')
    nenv, nnode = position.shape[:2]
    kernel = build(nnode, edges, iterations)
    step = np.asarray(dt, np.float32)
    if step.ndim or not 0 < step < np.inf:
        raise ValueError('expected finite positive scalar dt')
    weights = np.broadcast_to(np.asarray(inv_mass, np.float32), (nenv, nnode))
    if any(not 0 <= value < np.inf for value in weights.flat):
        raise ValueError('expected finite nonnegative inverse masses')
    drum = tuple(np.broadcast_to(np.asarray(value, np.float32), (nenv, len(edges)))
                 for value in (length, speed, min_length, max_length))
    old, _, lower, upper = drum
    if not all(np.isfinite(value).all() for value in drum) or ((lower < 0) | (old < lower) | (old > upper)).any():
        raise ValueError('expected finite drum inputs and 0 <= min_length <= length <= max_length')
    if not len(edges):
        drum = (np.zeros((nenv, 1), np.float32),) * 4
    force = np.broadcast_to(np.asarray(external_force, np.float32), position.shape)
    data = _CableData(nenv, position.dtype, position, velocity, weights, *drum, force, np.broadcast_to(step, (nenv,)),
                      *(np.empty_like(drum[0]) for _ in range(4)), *(np.empty_like(position) for _ in range(3)),
                      np.empty_like(drum[0], dtype=bool))
    return kernel, data


def run(position, velocity, inv_mass, edges, length, speed, min_length, max_length, external_force, dt, iterations):
    kernel, data = prepare(position, velocity, inv_mass, edges, length, speed, min_length, max_length,
                           external_force, dt, iterations)
    result = kernel.simulate(data) if position.size else data
    return CableWinch(*(value[:, :len(edges)] if value.ndim == 2 else value
                        for value in (getattr(result, name) for name in BINDING.writes)))
