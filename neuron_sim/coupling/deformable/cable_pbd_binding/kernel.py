"""Ordered cable/triangle XPBD projection on a joint node tile."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_predict import kernel as pbd_predict
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.types import Binding


class Nodes(NamedTuple):
    position: np.ndarray
    velocity: np.ndarray
    inv_mass: np.ndarray
    force: np.ndarray
    valid: np.ndarray


class Side(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    reaction: np.ndarray
    anchor: np.ndarray


class CablePbdBinding(NamedTuple):
    cable: Side
    pbd: Side
    multiplier: np.ndarray
    no_response: np.ndarray


BINDING = Binding('cable_pbd_binding', (*Nodes._fields, 'fraction', 'weights', 'compliance', 'constraint_valid',
                                      'timestep'),
                  ('predicted_position', 'projected_position', 'recovered_velocity', 'reaction',
                   'cable_anchor', 'pbd_anchor', 'multiplier', 'no_response'))


def _xyz(cx, scalar):
    vector = cx.temp(scalar.shape[0], 3)
    for axis in range(3):
        cx.issue('copy', vector.cols(axis), scalar)
    return vector


def _accumulate(cx, target, weight, value):
    product = cx.binary('mul', weight, value)
    cx.issue('add', target, target, product)
    cx.release(product)


def _project(cx, indices, iterations, inv_dt2, load):
    fields = cx.fields
    position, multiplier = fields['projected_position'], fields['multiplier']
    active = cx.binary('copy', fields['constraint_valid'])
    for column in indices.T:
        valid = conv.gather_static(cx, fields['valid'], column)
        cx.issue('mul', active, active, valid)
        cx.release(valid)
    fraction = cx.select(active, fields['fraction'], 0.)
    first = cx.binary('sub', active, fraction)
    coefficients = [first, fraction]
    for axis in range(3):
        weight = cx.select(active, fields['weights'].cols(axis), 0.)
        cx.issue('neg', weight, weight)
        coefficients.append(weight)

    response = cx.binary('fill', active, 0.)
    gradient, mobility = [], []
    for column, coeff in zip(indices.T, coefficients, strict=True):
        mass = conv.gather_static(cx, fields['inv_mass'], column)
        moving = cx.select(active, mass, 0.)
        cx.release(mass)
        cx.issue('mul', moving, moving, coeff)
        _accumulate(cx, response, coeff, moving)
        gradient.append(_xyz(cx, coeff))
        mobility.append(_xyz(cx, moving))
        cx.release(moving)
        cx.release(coeff)
    cx.release(active)
    cx.issue('le', fields['no_response'], response, 0.)
    zero = cx.binary('fill', response, 0.)
    solve = cx.binary('greater', response, zero)
    cx.release(zero)
    alpha = cx.select(solve, fields['compliance'], 0.)
    cx.issue('mul_rows', alpha, alpha, inv_dt2.cols(0))
    cx.issue('add', response, response, alpha)
    inverse = emit_recip_or(cx, response, solve, 0.)
    cx.issue('neg', inverse, inverse)
    factor, soft = _xyz(cx, inverse), _xyz(cx, alpha)
    for tile in (inverse, response, solve, alpha):
        cx.release(tile)

    for _ in range(iterations):
        for row, ends in enumerate(indices):
            current = multiplier.rows(row, 1)
            change = cx.binary('fill', current, 0.)
            for node, coeff in zip(ends, gradient, strict=True):
                _accumulate(cx, change, coeff.rows(row, 1), position.rows(int(node), 1))
            _accumulate(cx, change, soft.rows(row, 1), current)
            cx.issue('mul', change, change, factor.rows(row, 1))
            cx.issue('add', current, current, change)
            for node, scale in zip(ends, mobility, strict=True):
                _accumulate(cx, position.rows(int(node), 1), scale.rows(row, 1), change)
            cx.release(change)
    for tile in (*mobility, soft, factor):
        cx.release(tile)

    for row, ends in enumerate(indices):
        for slot, node in enumerate(ends):
            coeff = gradient[slot].rows(row, 1)
            _accumulate(cx, load.rows(int(node), 1), coeff, multiplier.rows(row, 1))
            anchor = fields['cable_anchor' if slot < 2 else 'pbd_anchor']
            _accumulate(cx, anchor.rows(row, 1), coeff, position.rows(int(node), 1))
    anchor = fields['pbd_anchor']
    zero = cx.binary('fill', anchor, 0.)
    cx.issue('sub', anchor, zero, anchor)
    cx.release(zero)
    for tile in gradient:
        cx.release(tile)


def emit(cx, model, constants):
    indices, iterations = model
    fields = cx.fields
    count = fields['position'].shape[0]
    dynamic, fixed = (cx.temp(count, 1, nl.int32) for _ in range(2))
    original, speed = (cx.temp(count, 3) for _ in range(2))
    gravity = cx.binary('fill', fields['timestep'], 0.)
    cx.fields = dict(fields, original_position=original, predicted_velocity=speed, gravity=gravity,
                     dynamic=dynamic, fixed=fixed)
    pbd_predict.emit(cx, count, ())
    cx.fields = fields
    cx.release(speed)
    cx.release(gravity)
    projected = fields['projected_position']
    cx.issue('copy', projected, fields['predicted_position'])
    load = cx.binary('fill', projected, 0.)
    dt = fields['timestep']
    square = cx.binary('mul', dt, dt)
    inv_dt2 = emit_recip(cx, square)
    cx.release(square)
    for name in ('cable_anchor', 'pbd_anchor', 'multiplier', 'no_response'):
        cx.issue('fill', fields[name], fields[name], 0)
    if len(indices):
        _project(cx, indices, iterations, inv_dt2, load)
    for axis in range(3):
        cx.issue('copy_if', projected.cols(axis), original.cols(axis), fixed)
    inv_dt = emit_recip(cx, dt)
    velocity = cx.binary('sub', projected, original)
    cx.issue('mul_rows', velocity, velocity, inv_dt)
    cx.issue('mul_rows', load, load, inv_dt2)
    reaction = cx.binary('neg', fields['force'])
    cx.issue('sub', reaction, reaction, load)
    for name, source, mask in (('recovered_velocity', velocity, dynamic), ('reaction', reaction, fixed)):
        target = fields[name]
        cx.issue('fill', target, target, 0.)
        for axis in range(3):
            cx.issue('copy_if', target.cols(axis), source.cols(axis), mask)
    for tile in (dynamic, fixed, original, inv_dt, inv_dt2, velocity, reaction, load):
        cx.release(tile)


def build(bindings, ncable, npbd, iterations, G=1):
    """Specialize only topology, node counts and sweep count."""
    rows = np.asarray(bindings)
    if rows.ndim != 2 or rows.shape[1] != 5 or rows.dtype.kind not in 'iu':
        raise ValueError('expected integer (C, 5) bindings')
    if (rows < 0).any() or (rows[:, :2] >= ncable).any() or (rows[:, 2:] >= npbd).any():
        raise ValueError('binding index out of range')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    indices = rows.astype(np.int64)
    indices[:, 2:] += ncable
    cx = conv.Context(G)
    node_fields = (*Nodes._fields, *BINDING.writes[:4])
    for name in (*BINDING.reads, *BINDING.writes):
        count = ncable + npbd if name in node_fields else 1 if name == 'timestep' else len(rows)
        mask = name in ('valid', 'constraint_valid', 'no_response')
        width = 1 if mask or name in ('inv_mass', 'fraction', 'compliance') else 3
        cx.fields[name] = cx.temp(max(1, count), width, nl.int32 if mask else nl.float32)
    emit(cx, (indices, iterations), ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    inputs = len(BINDING.reads)
    cx.instructions['DMA'] += inputs + len(outputs)

    @nki.jit
    def binding_kernel(position, velocity, inv_mass, force, valid, fraction, weights, compliance, constraint_valid, dt):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((position, velocity, inv_mass, force, valid, fraction, weights, compliance,
                                       constraint_valid, dt)):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    types = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:inputs])
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       binding_kernel, shapes[:inputs], types)


def execute(kernel, cable, pbd, fraction, weights, compliance, constraint_valid, dt, launch=None):
    """Pack nodes in local side order and unpack the eight joint HBM outputs."""
    count, rows = fraction.shape
    split = cable.position.shape[1]
    total = split + pbd.position.shape[1]
    dt = np.asarray(dt, np.float32)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    data = SimpleNamespace(nenv=count, timestep=np.broadcast_to(dt, (count, 3)))
    for name in Nodes._fields:
        setattr(data, name, np.concatenate((getattr(cable, name), getattr(pbd, name)), axis=1))
    for name, field in zip(BINDING.reads[5:9], (fraction, weights, compliance, constraint_valid), strict=True):
        setattr(data, name, field)
    for name, shape, dtype in zip(kernel.reads[:-1], kernel.shapes[:-1], kernel.dtypes[:-1], strict=True):
        field = getattr(data, name)
        expected = np.bool_ if dtype == np.int32 else np.float32
        if field.dtype != expected:
            raise TypeError(f'expected {expected} for {name}')
        size = total if name in Nodes._fields else rows
        if field.shape != (count, size, *((3,) if shape[-1] == 3 else ())) or max(size, 1) != shape[2]:
            raise ValueError(f'invalid shape for {name}')
        if not size:
            setattr(data, name, np.zeros((count, 1, *field.shape[2:]), expected))
    launch = kernel.simulate_batch if launch is None else launch
    batches = [launch(*args) for args in kernel.batches(data)]
    if not batches:
        def side(nodes):
            return Side(*(nodes.position.copy() for _ in range(4)), weights.copy())

        return CablePbdBinding(side(cable), side(pbd), weights.copy(), constraint_valid.copy())
    outputs = [np.concatenate(parts).reshape(-1, *parts[0].shape[2:])[:count]
               for parts in zip(*batches, strict=True)]
    cable_side = Side(*(field[:, :split] for field in outputs[:4]), outputs[4][:, :rows])
    pbd_side = Side(*(field[:, split:total] for field in outputs[:4]), outputs[5][:, :rows])
    return CablePbdBinding(cable_side, pbd_side, outputs[6][:, :rows], outputs[7][:, :rows, 0].astype(bool))


def run(cable, pbd, bindings, fraction, weights, compliance, constraint_valid, dt, iterations):
    kernel = build(bindings, cable.position.shape[1], pbd.position.shape[1], iterations)
    return execute(kernel, cable, pbd, fraction, weights, compliance, constraint_valid, dt)
