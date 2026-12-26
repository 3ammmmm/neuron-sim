"""Standalone float32 well-balanced SPH step with device-side pair packing."""

from itertools import combinations
from math import pi
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding

BINDING = Binding('sph_hydrostatic_balance', (
    'pos', 'vel', 'mass', 'valid', 'density', 'pressure', 'reference_density', 'gravity', 'free_surface',
    'smoothing_length', 'dt'), (
    'background_pressure', 'perturbation_pressure', 'buoyancy_acc', 'pair', 'pair_valid', 'pair_force',
    'degree', 'perturbation_force', 'acceleration', 'pos', 'vel', 'active', 'bad_mass'))


def _divide(cx, numerator, denominator):
    return emit_div(cx, numerator, denominator, seed=lambda ctx, value: ctx.binary('recip_exact', value), steps=0)


def _repeat(cx, value, rows):
    ones = cx.temp(rows, value.shape[1])
    cx.issue('fill', ones, ones, 1.)
    result = cx.binary('mul_rows', ones, value)
    cx.release(ones)
    return result


def _xyz(cx, scalar):
    result = cx.temp(scalar.shape[0], 3)
    for axis in range(3):
        cx.issue('copy', result.cols(axis), scalar)
    return result


def _sum3(cx, vector):
    partial = cx.binary('add', vector.cols(0), vector.cols(1))
    return cx.binary('add', partial, vector.cols(2))


def _integer(cx, value):
    result = cx.temp(*value.shape, nl.int32)
    cx.issue('copy', result, value)
    return result


def _finite(cx, value):
    exponent = cx.binary('mask_bits', value, 0x7f800000)
    cx.issue('lt', exponent, exponent, float('inf'))
    return exponent


def _positive(cx, value):
    good = _finite(cx, value)
    safe = cx.select(good, value, 0.)
    return cx.binary('greater', safe, cx.binary('fill', safe, 0.))


def _compact(cx, ends, enabled, force):
    """One-based prefix ranks select one candidate per output, zero for padding."""
    slots = len(ends[0])
    ranks = cx.temp(1, slots)
    values = cx.temp(5, slots)
    count = cx.temp(1, 1)
    cx.issue('fill', count, count, 0.)
    for index in range(slots):
        flag = enabled.rows(index, 1)
        cx.issue('add', count, count, flag)
        cx.issue('mul', ranks.cols(index), count, flag)
        column = values.cols(index)
        for side in range(2):
            cell = column.rows(side, 1)
            cx.issue('fill', cell, cell, float(ends[side][index] + 1))
        for axis in range(3):
            cx.issue('copy', column.rows(2 + axis, 1), force.rows(index, 1).cols(axis))
    pair = cx.temp(slots, 2)
    valid = cx.temp(slots, 1)
    packed = cx.temp(slots, 6)
    reduced = cx.temp(5, 1)
    for index in range(slots):
        difference = cx.binary('offset', ranks, -float(index + 1))
        magnitude = cx.binary('abs', difference)
        cx.release(difference)
        mask = cx.binary('lt', magnitude, .5)
        cx.release(magnitude)
        selected = _repeat(cx, mask, 5)
        cx.release(mask)
        choices = cx.select(selected, values, 0.)
        cx.release(selected)
        cx.issue('sum_cols', reduced, choices)
        cx.release(choices)
        cx.issue('ge', valid.rows(index, 1), count, float(index + 1))
        for side in range(2):
            cx.issue('offset', pair.rows(index, 1).cols(side), reduced.rows(side, 1), -1.)
        for axis in range(3):
            cx.issue('copy', packed.rows(index, 1).cols(axis), reduced.rows(axis + 2, 1))
    other = packed.cols(3, 3)
    cx.issue('fill', other, other, 0.)
    cx.issue('sub', other, other, packed.cols(0, 3))
    cx.fields.update(pair=_integer(cx, pair), pair_valid=_integer(cx, valid), pair_force=packed)


def _pairs(cx, pos, mass, density, active, ends):
    fields = cx.fields
    op = cx.binary
    size = pos.shape[0]
    slots = len(ends[0])

    def combine(kind, value):
        return op(kind, *(conv.gather_static(cx, value, ids) for ids in ends))

    delta = combine('sub', pos)
    squared = _sum3(cx, op('mul', delta))
    radius = fields['smoothing_length']
    radius2 = op('mul', radius)
    limit = _repeat(cx, radius2, slots)
    enabled = op('mul', combine('mul', active), op('greater', limit, squared))
    if size == 1:
        cx.issue('fill', enabled, enabled, 0.)
    radial = op('sub', op('fill', squared, 1.), _divide(cx, squared, limit))
    fifth = op('mul', op('mul', radius2), radius)
    slope = _divide(cx, op('fill', radius, -945 / (32 * pi)), fifth)
    gradient = op('mul', delta, _xyz(cx, op('mul_rows', op('mul', radial), slope)))
    rho2 = op('mul', density)
    usable = _positive(cx, rho2)
    terms = _divide(cx, fields['perturbation_pressure'], cx.select(usable, rho2, 1.))
    scale = op('mul', op('neg', combine('mul', mass)), combine('add', terms))
    apply = op('mul', enabled, combine('mul', usable))
    nonzero = _sum3(cx, op('abs', gradient))
    apply = op('mul', apply, op('greater', nonzero, op('fill', nonzero, 0.)))
    force = cx.select(_xyz(cx, apply), op('mul', gradient, _xyz(cx, scale)), 0.)
    total = cx.temp(size, 3)
    degree = cx.temp(size, 1)
    cx.issue('fill', total, total, 0.)
    cx.issue('fill', degree, degree, 0.)
    for index, (first, second) in enumerate(zip(*ends, strict=True)):
        for particle, kind in ((first, 'add'), (second, 'sub')):
            row = total.rows(particle, 1)
            cx.issue(kind, row, row, force.rows(index, 1))
            number = degree.rows(particle, 1)
            cx.issue('add', number, number, enabled.rows(index, 1))
    fields.update(degree=_integer(cx, degree), perturbation_force=total)
    _compact(cx, ends, enabled, force)
    return total


def emit(cx, model, constants):
    fields = cx.fields
    op = cx.binary
    size = fields['pos'].shape[0]
    valid = op('copy', fields['valid'])
    good_mass = _positive(cx, fields['mass'])
    fields['bad_mass'] = _integer(cx, op('mul', valid, op('lt', good_mass, 1.)))
    active = op('mul', valid, good_mass)
    active = op('mul', active, _positive(cx, fields['density']))
    active = op('mul', active, _finite(cx, fields['pressure']))
    for name in ('pos', 'vel'):
        finite = cx.temp(size, 1)
        cx.issue('min_cols', finite, _finite(cx, fields[name]))
        active = op('mul', active, finite)
    fields['active'] = _integer(cx, active)
    mask = _xyz(cx, active)
    pos = cx.select(mask, fields['pos'], 0.)
    mass = cx.select(active, fields['mass'], 1.)
    density = cx.select(active, fields['density'], 1.)
    reference = _repeat(cx, fields['reference_density'], size)
    offset = op('sub', pos, _repeat(cx, fields['free_surface'], size))
    projection = _sum3(cx, op('mul_rows', offset, fields['gravity']))
    background = cx.select(active, op('mul', reference, projection), 0.)
    fields['background_pressure'] = background
    fields['perturbation_pressure'] = op('sub', cx.select(active, fields['pressure'], 0.), background)
    contrast = _divide(cx, op('sub', density, reference), density)
    buoyancy = cx.select(mask, op('mul_rows', _xyz(cx, contrast), fields['gravity']), 0.)
    fields['buoyancy_acc'] = buoyancy
    force = _pairs(cx, pos, mass, density, active, constants)
    acceleration = op('add', buoyancy, _divide(cx, force, _xyz(cx, mass)))
    fields['acceleration'] = acceleration
    step = fields['dt']
    moving = op('mul_rows', mask, _xyz(cx, op('greater', step, op('fill', step, 0.))))
    velocity = op('add', cx.select(mask, fields['vel'], 0.), op('mul_rows', acceleration, _xyz(cx, step)))
    position = op('add', pos, op('mul_rows', velocity, _xyz(cx, step)))
    fields['vel'] = cx.select(moving, velocity, fields['vel'])
    fields['pos'] = cx.select(moving, position, fields['pos'])


def build(m, G=1):
    """Specialize on particle count, not fluid parameters or topology."""
    if type(m) is not int or m < 1:
        raise ValueError('expected positive particle count')
    cx = conv.Context(G)
    for name in BINDING.reads:
        rows = m if name in BINDING.reads[:6] else 1
        width = 3 if name in ('pos', 'vel', 'gravity', 'free_surface') else 1
        cx.fields[name] = cx.temp(rows, width, nl.int32 if name == 'valid' else nl.float32)
    pairs = list(combinations(range(m), 2)) or [(0, 0)]
    emit(cx, m, tuple(zip(*pairs, strict=True)))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)
    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {conv.CAPACITY}')

    @nki.jit
    def kernel(pos, vel, mass, valid, density, pressure, reference_density, gravity, free_surface,
               smoothing_length, dt):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (pos, vel, mass, valid, density, pressure, reference_density, gravity, free_surface,
                  smoothing_length, dt)
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            target = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[index])
            results.append(target)
        return tuple(results)

    types = tuple(np.int32 if name == 'valid' else np.float32 for name in BINDING.reads)
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       kernel, shapes[:len(types)], types)


def pack(pos, vel, mass, valid, density, pressure, reference_density, gravity, free_surface, smoothing_length, dt):
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype != np.float32:
        raise ValueError('expected float32 pos (env, particle, 3)')
    nenv = len(pos)
    data = SimpleNamespace(nenv=nenv, pos=pos)
    for name, value in zip(BINDING.reads[1:6], (vel, mass, valid, density, pressure), strict=True):
        array = np.asarray(value, bool if name == 'valid' else np.float32)
        if array.shape != (pos.shape if name == 'vel' else pos.shape[:2]):
            raise ValueError(f'{name} must match pos')
        setattr(data, name, array)
    for name, value in (('gravity', gravity), ('free_surface', free_surface)):
        array = np.asarray(value, np.float32)
        if array.shape not in ((3,), (nenv, 3)) or not np.isfinite(array).all():
            raise ValueError(f'invalid {name}')
        setattr(data, name, np.broadcast_to(array, (nenv, 3)))
    for name, value in (('dt', dt), ('reference_density', reference_density), ('smoothing_length', smoothing_length)):
        array = np.asarray(value, np.float32)
        if (name == 'smoothing_length' and array.ndim) or not np.isfinite(array).all():
            raise ValueError(f'invalid {name}')
        if not (array >= 0 if name == 'dt' else array > 0).all():
            raise ValueError(f'invalid {name}')
        setattr(data, name, np.broadcast_to(array, (nenv,)))
    return data


def unpack(batches, nenv, size, G=1):
    slots = size * (size - 1) // 2
    tails = ((size,), (size,), (size, 3), (slots, 2), (slots,), (slots, 2, 3), (size,),
             (size, 3), (size, 3), (size, 3), (size, 3), (size,), (size,))
    result = {}
    for name, tail in zip(BINDING.writes, tails, strict=True):
        dtype = np.int32 if name in ('pair', 'degree') else np.float32
        if name in ('active', 'bad_mass', 'pair_valid'):
            dtype = bool
        result[name] = np.empty((nenv, *tail), dtype)
    width = 128 * G
    for index, batch in enumerate(batches):
        for target, output in zip(result.values(), batch, strict=True):
            chunk = target[index * width:(index + 1) * width]
            if chunk.size:
                chunk[:] = output.reshape(width, *target.shape[1:])[:len(chunk)]
    return result


def sph_hydrostatic_balance(pos, vel, mass, valid, density, pressure, reference_density, gravity, free_surface,
                            smoothing_length, dt, *, G=1):
    data = pack(pos, vel, mass, valid, density, pressure, reference_density, gravity, free_surface,
                smoothing_length, dt)
    size = data.pos.shape[1]
    if not size:
        return unpack((), data.nenv, size, G)
    leaf = build(size, G)
    return unpack((leaf.simulate_batch(*args) for args in leaf.batches(data)), data.nenv, size, G)
