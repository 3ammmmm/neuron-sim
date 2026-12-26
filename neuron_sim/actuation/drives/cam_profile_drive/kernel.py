"""Periodic Hermite cam with runtime knot tables and signed load transmission."""

from collections import namedtuple
from math import prod
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('cam_profile_drive',
                  ('qpos', 'qvel', 'qacc', 'load_force', 'angle', 'lift', 'slope',
                   'drive_efficiency', 'regen_efficiency'),
                  ('interval', 'actuator_length', 'actuator_moment', 'curvature', 'actuator_velocity',
                   'actuator_acceleration', 'drive_torque'))
CamResult = namedtuple('CamResult', BINDING.writes)
_Data = make_data_class(BINDING.reads + BINDING.writes)


class CamSpec(NamedTuple):
    rows: int
    knots: int


def bind(qpos, qvel, qacc, load_force, angle, lift, slope, drive_efficiency=1, regen_efficiency=1):
    """Pack shared tables; physical batches may also carry distinct profiles per lane."""
    state = tuple(map(np.asarray, (qpos, qvel, qacc, load_force)))
    shape = state[0].shape
    if not shape or any(value.dtype != np.float32 or value.shape != shape or not np.isfinite(value).all()
                        for value in state):
        raise ValueError('expected matching finite batched float32 states')
    tables = tuple(map(np.asarray, (angle, lift, slope)))
    knots = tables[0].size
    if knots < 2 or any(table.shape != (knots,) or table.dtype.kind not in 'fiu' for table in tables):
        raise ValueError('expected three real knot vectors of equal length')
    if tables[0][0] != 0 or any(table[0] != table[-1] for table in tables[1:]):
        raise ValueError('profile must start at zero and close in lift and slope')
    tables = tuple(table.astype(np.float32, copy=False) for table in tables)
    if not state[0].size and (not all(np.isfinite(table).all() for table in tables)
                              or not (tables[0][1:] > tables[0][:-1]).all()):
        raise ValueError('invalid periodic profile')
    profiles = [np.broadcast_to(table, (*shape, knots)) for table in tables]
    efficiencies = []
    for value in map(np.asarray, (drive_efficiency, regen_efficiency)):
        if value.dtype.kind not in 'fiu' or not ((value > 0) & (value <= 1)).all():
            raise ValueError('expected efficiency in (0, 1]')
        field = value.astype(np.float32, copy=False)
        if (field == 0).any():
            raise ValueError('efficiency underflows float32')
        efficiencies.append(np.broadcast_to(field, shape))
    outputs = [np.empty(shape, np.int32)] + [np.empty(shape, np.float32) for _ in range(6)]
    return CamSpec(prod(shape[1:]), knots), _Data(shape[0], np.float32, *state, *profiles, *efficiencies, *outputs)


def _valid_profile(cx, tables, knots):
    op = cx.binary
    angle, lift, slope = tables
    valid = op('le', op('abs', angle.cols(0)), 0.)
    reduced = cx.temp(*valid.shape)
    for table in tables:
        exponent = op('mask_bits', table, 0x7f800000)
        finite = op('le', exponent, 2.**127)
        cx.issue('min_cols', reduced, finite)
        cx.issue('mul', valid, valid, reduced)
        cx.release(exponent)
        cx.release(finite)
    for table in (lift, slope):
        gap = op('sub', table.cols(0), table.cols(knots - 1))
        cx.issue('mul', valid, valid, op('le', op('abs', gap), 0.))
    ordered = op('greater', angle.cols(1, knots - 1), angle.cols(0, knots - 1))
    cx.issue('min_cols', reduced, ordered)
    cx.issue('mul', valid, valid, reduced)
    cx.release(ordered)
    return valid


def _phase(cx, position, period):
    """Binary long division over the float32 exponent span, without a rounded turn count."""
    op = cx.binary
    residual = op('abs', position)

    def scaled(base, bit, value):
        fits = op('lt', base, 2.**(128 - bit))
        cx.issue('mul', value, base, fits)
        cx.issue('scale', value, value, 2.**bit)
        cx.release(fits)

    rows = position.shape[0]
    low, middle, high, shifted = (cx.temp(rows, 16) for _ in range(4))
    cx.issue('copy', low.cols(0), period)
    for width in (1, 2, 4, 8):
        scaled(low.cols(0, width), width, low.cols(width, width))
    scaled(low, 96, middle)
    scaled(middle, 96, high)
    difference, take = cx.temp(rows, 1), cx.temp(rows, 1)
    for shift in reversed(range(0, 277, 16)):
        group, bit = divmod(shift, 96)
        multiples = (low, middle, high)[group]
        if bit:
            scaled(multiples, bit, shifted)
            multiples = shifted
        for column in reversed(range(min(16, 277 - shift))):
            cx.issue('sub', difference, residual, multiples.cols(column))
            cx.issue('ge', take, difference, 0.)
            cx.issue('copy_if', residual, difference, take)
    for tile in (low, middle, high, shifted, difference, take):
        cx.release(tile)
    negative = op('lt', position, 0.)
    wrap = op('mul', negative, op('greater', residual, op('fill', residual, 0.)))
    return cx.select(wrap, op('sub', period, residual), residual)


def _divide(cx, numerator, denominator):
    return emit_div(cx, numerator, denominator, seed=lambda ctx, value: ctx.binary('recip_exact', value), steps=0)


def emit(cx, model, constants=None):
    """Write the seven resident fields; interval -1 isolates invalid physical lanes."""
    fields, op = cx.fields, cx.binary
    borrowed = set(range(len(cx.shapes))) - cx.free
    position, speed, accel, load, angle, lift, slope, drive, regen = (fields[name] for name in BINDING.reads)
    tables = angle, lift, slope
    valid = _valid_profile(cx, tables, model.knots)
    period = cx.select(valid, angle.cols(model.knots - 1), 1.)
    phase = _phase(cx, position, period)
    index = op('fill', phase, 0.)
    ends = [op('copy', table.cols(side)) for table in tables for side in range(2)]
    for knot in range(1, model.knots - 1):
        beyond = op('greater', angle.cols(knot), phase)
        take = op('le', beyond, 0.)
        cx.issue('add', index, index, take)
        for column, dst in enumerate(ends):
            cx.issue('copy_if', dst, tables[column // 2].cols(knot + column % 2), take)
        cx.release(beyond)
        cx.release(take)
    left, right, start, end, first, last = [cx.select(valid, tile, 0.) for tile in ends]
    width = cx.select(valid, op('sub', right, left), 1.)
    fraction = _divide(cx, op('sub', phase, left), width)
    one = op('fill', phase, 1.)
    complement = op('sub', one, fraction)
    blend = op('mul', fraction, complement)
    twice = op('scale', fraction, 2.)
    delta = op('sub', end, start)
    rise = op('mul', op('mul', delta, op('mul', fraction, fraction)), op('sub', op('fill', phase, 3.), twice))
    tangent = op('sub', op('mul', complement, first), op('mul', fraction, last))
    length = op('add', op('add', start, rise), op('mul', op('mul', width, blend), tangent))
    correction = op('sub', op('scale', _divide(cx, delta, width), 6.), op('scale', op('add', first, last), 3.))
    linear = op('add', op('mul', complement, first), op('mul', fraction, last))
    moment = op('add', linear, op('mul', blend, correction))
    curvature = _divide(cx, op('add', op('sub', last, first), op('mul', op('sub', one, twice), correction)), width)
    velocity = op('mul', moment, speed)
    acceleration = op('add', op('mul', curvature, op('mul', speed, speed)), op('mul', moment, accel))
    torque = op('mul', moment, load)
    returning = op('abs', op('sub', op('signbit', torque), op('signbit', speed)))
    moving = op('greater', op('abs', speed), op('fill', speed, 0.))
    adjusted = cx.select(returning, op('mul', torque, regen), _divide(cx, torque, drive))
    result = (cx.select(valid, index, -1.), length, moment, curvature, velocity, acceleration,
              cx.select(moving, adjusted, torque))
    for name, value in zip(BINDING.writes, result, strict=True):
        cx.issue('copy', fields[name], value)
    for slot, shape in enumerate(cx.shapes):
        if slot not in borrowed and slot not in cx.free:
            cx.release(_conv.Tile(slot, 0, shape[2], 0, shape[3]))


def build(m: CamSpec, G=1):
    if m.rows < 1 or m.knots < 2:
        raise ValueError('expected positive row count and at least two knots')
    cx = _conv.Context(G)
    for name in BINDING.reads + BINDING.writes:
        width = m.knots if name in ('angle', 'lift', 'slope') else 1
        cx.fields[name] = cx.temp(m.rows, width, nl.int32 if name == 'interval' else nl.float32)
    emit(cx, m)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(qpos, qvel, qacc, load_force, angle, lift, slope, drive_efficiency, regen_efficiency):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (qpos, qvel, qacc, load_force, angle, lift, slope, drive_efficiency, regen_efficiency)
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        result = []
        for slot in outputs:
            out = nl.ndarray(shapes[slot], dtypes[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[slot])
            result.append(out)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(BINDING.reads)])


def run(qpos, qvel, qacc, load_force, angle, lift, slope, drive_efficiency=1, regen_efficiency=1):
    spec, data = bind(qpos, qvel, qacc, load_force, angle, lift, slope, drive_efficiency, regen_efficiency)
    if data.qpos.size:
        data = build(spec).simulate(data)
        if (data.interval < 0).any():
            raise ValueError('invalid periodic profile')
    return CamResult(*(getattr(data, name) for name in BINDING.writes))
