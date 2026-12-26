"""Ordered PBD velocity projection on resident float32 particle tiles."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_distance.kernel import _normalize
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding

BINDING = Binding('pbd_velocity_tangent',
                  ('position', 'velocity', 'inv_mass', 'valid', 'constraint_valid', 'length_rate', 'side'),
                  ('projected', 'impulse', 'solvable', 'residual'))


class VelocityTangent(NamedTuple):
    velocity: np.ndarray
    impulse: np.ndarray
    valid: np.ndarray
    residual: np.ndarray


def _vectors(cx, source, mask, dst):
    cx.issue('fill', dst, dst, 0.)
    for axis in range(3):
        cx.issue('copy_if', dst.cols(axis), source.cols(axis), mask)


def _geometry(cx, pairs, weight):
    fields = cx.fields
    points = cx.temp(*fields['position'].shape)
    _vectors(cx, fields['position'], fields['valid'], points)
    first, second = pairs.T
    start = conv.gather_static(cx, points, first)
    edge = conv.gather_static(cx, points, second)
    cx.release(points)
    cx.issue('sub', edge, edge, start)
    cx.release(start)
    normal = cx.binary('copy', edge)
    length = _normalize(cx, normal)
    total = conv.gather_static(cx, weight, first)
    other = conv.gather_static(cx, weight, second)
    cx.issue('add', total, total, other)
    cx.release(other)
    zero = cx.binary('fill', length, 0.)
    active = cx.binary('greater', length, zero)
    movable = cx.binary('greater', total, zero)
    cx.release(zero)
    cx.issue('mul', active, active, movable)
    cx.release(movable)
    for indices in (first, second):
        enabled = conv.gather_static(cx, fields['valid'], indices)
        cx.issue('mul', active, active, enabled)
        cx.release(enabled)
    cx.issue('mul', active, active, fields['constraint_valid'])
    cx.issue('copy', fields['solvable'], active)
    inverse_length = emit_recip_or(cx, length, active, 0.)
    inverse_mass_sum = emit_recip_or(cx, total, active, 0.)
    cx.release(length)
    cx.release(total)
    target = cx.select(active, fields['length_rate'], 0.)
    cx.release(active)
    return edge, normal, inverse_length, inverse_mass_sum, target


def _commit(cx, speed, weight, step, normal):
    change = cx.temp(1, 3)
    for axis in range(3):
        component = change.cols(axis)
        cx.issue('mul', component, normal.cols(axis), step)
        cx.issue('mul', component, component, weight)
    nonzero = cx.binary('mask_bits', change, 0x7fffffff)
    cx.issue('add', change, speed, change)
    cx.issue('copy_if', speed, change, nonzero)
    cx.release(nonzero)
    cx.release(change)


def emit(cx, model, constants):
    _, pairs, iterations = model
    fields = cx.fields
    weight = cx.select(fields['valid'], fields['inv_mass'], 0.)
    zero = cx.binary('fill', weight, 0.)
    moving = cx.binary('greater', weight, zero)
    cx.release(zero)
    speed = fields['projected']
    _vectors(cx, fields['velocity'], moving, speed)
    cx.release(moving)
    if not len(pairs):
        cx.release(weight)
        return

    geometry = _geometry(cx, pairs, weight)
    edge, normal, inverse_length, inverse_mass_sum, target = geometry
    side = cx.binary('copy', fields['side'])
    impulse = fields['impulse']
    cx.issue('fill', impulse, impulse, 0.)
    relative = cx.temp(1, 3)
    gate = cx.temp(1, 1)
    raw = cx.temp(1, 1)
    for sweep in range(iterations + 1):
        for row, (left, right) in enumerate(pairs.tolist()):
            before, after = speed.rows(left, 1), speed.rows(right, 1)
            error = fields['residual'].rows(row, 1)
            cx.issue('sub', relative, after, before)
            cx.issue('mul', relative, relative, edge.rows(row, 1))
            cx.issue('sum_cols', raw, relative)
            cx.issue('mul', raw, raw, inverse_length.rows(row, 1))
            cx.issue('sub', raw, raw, target.rows(row, 1))
            cx.issue('mul', gate, raw, side.rows(row, 1))
            cx.issue('ge', gate, gate, 0.)
            cx.issue('mul', gate, gate, fields['solvable'].rows(row, 1))
            cx.issue('fill', error, error, 0.)
            cx.issue('copy_if', error, raw, gate)
            if sweep == iterations:
                continue
            step = cx.binary('mul', error, inverse_mass_sum.rows(row, 1))
            _commit(cx, before, weight.rows(left, 1), step, normal.rows(row, 1))
            cx.issue('neg', step, step)
            accumulated = impulse.rows(row, 1)
            cx.issue('add', accumulated, accumulated, step)
            _commit(cx, after, weight.rows(right, 1), step, normal.rows(row, 1))
            cx.release(step)
    for tile in (*geometry, weight, side, relative, gate, raw):
        cx.release(tile)


def build(m, G=1):
    """Specialize only particle count, ordered endpoint pairs and sweep count."""
    particles, pairs, iterations = m
    if pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype.kind not in 'iu':
        raise ValueError('expected integer endpoint pairs')
    if any(not 0 <= index < particles for index in pairs.flat):
        raise ValueError('particle index out of range')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    reads = BINDING.reads if len(pairs) else BINDING.reads[:4]
    writes = BINDING.writes if len(pairs) else BINDING.writes[:1]
    cx = conv.Context(G)
    for name in (*reads, *writes):
        rows = particles if name in (*reads[:4], 'projected') else len(pairs)
        width = 3 if name in ('position', 'velocity', 'projected') else 1
        dtype = nl.int32 if name in ('valid', 'constraint_valid', 'side', 'solvable') else nl.float32
        cx.fields[name] = cx.temp(rows, width, dtype)
    emit(cx, m, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    inputs = len(reads)
    outputs = tuple(cx.fields[name].slot for name in writes)
    cx.instructions['DMA'] += inputs + len(outputs)

    @nki.jit
    def tangent_kernel(position, velocity, inv_mass, valid, constraint_valid=None, length_rate=None, side=None):
        args = (position, velocity, inv_mass, valid, constraint_valid, length_rate, side)
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(inputs):
            nisa.dma_copy(dst=slots[index], src=args[index])
        conv.execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm) for index in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        if len(outputs) == 1:
            return result[0]
        return result[0], result[1], result[2], result[3]

    types = (np.float32, np.float32, np.float32, np.int32, np.int32, np.float32, np.int32)
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       tangent_kernel, shapes[:inputs], types[:inputs], input_names=reads, output_names=writes)


def prepare(position, velocity, inv_mass, endpoints, valid, constraint_valid, length_rate, side, iterations):
    if any(array.dtype != np.float32 for array in (position, velocity, inv_mass, length_rate)):
        raise TypeError('expected float32 inputs')
    if position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape:
        raise ValueError('expected matching (E,P,3) vectors')
    if inv_mass.shape != position.shape[:2] or valid.shape != inv_mass.shape or valid.dtype != np.bool_:
        raise ValueError('expected (E,P) inverse masses and boolean validity')
    shape = (len(position), len(endpoints))
    if any(array.shape != shape for array in (constraint_valid, length_rate, side)):
        raise ValueError('expected (E,C) constraint arrays')
    if constraint_valid.dtype != np.bool_ or side.dtype.kind not in 'iu':
        raise ValueError('expected boolean activity and integer sides')
    data = SimpleNamespace(nenv=len(position), position=position, velocity=velocity, inv_mass=inv_mass,
                           valid=valid, constraint_valid=constraint_valid, length_rate=length_rate, side=side)
    return (position.shape[1], endpoints, iterations), data


def pbd_velocity_tangent(position, velocity, inv_mass, endpoints, valid, constraint_valid,
                         length_rate, side, iterations):
    model, data = prepare(position, velocity, inv_mass, endpoints, valid, constraint_valid,
                          length_rate, side, iterations)
    kernel = build(model)
    first, second = endpoints.T
    checked = constraint_valid & valid[:, first] & valid[:, second]
    if (inv_mass[valid] < 0).any() or not all(np.isfinite(array).all() for array in (
            position[valid], velocity[valid & (inv_mass > 0)], inv_mass[valid], length_rate[checked])):
        raise ValueError('expected finite active inputs and nonnegative inverse masses')
    if ((side[checked] < -1) | (side[checked] > 1)).any():
        raise ValueError('expected side -1, 0 or 1')
    result = VelocityTangent(np.empty_like(velocity), np.empty_like(length_rate), np.empty_like(constraint_valid),
                             np.empty_like(length_rate))
    for batch, args in enumerate(kernel.batches(data)):
        outputs = kernel.simulate_batch(*args)
        start = batch * 128
        for dest, src in zip(result[:len(kernel.output_names)], outputs if len(endpoints) else (outputs,), strict=True):
            chunk = dest[start:start + 128]
            chunk[:] = src[:len(chunk)].reshape(chunk.shape)
    return result
