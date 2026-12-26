"""Resident dual-support Poly6 pressure step on runtime particle fields."""

from itertools import combinations
from math import pi
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.sph.core.sph_pressure import kernel as sph_pressure
from neuron_sim.primitives.vector_math.kernel import _release, _scale, emit_dot3, emit_scale_add
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.sph.core.sph_density.kernel import _accumulate, _exact
from neuron_sim.types import Binding

BINDING = Binding('sph_dual_support',
                  ('pos', 'vel', 'mass', 'smoothing_length', 'reference_density', 'pressure_coefficient',
                   'external_force', 'dt', 'valid'),
                  ('neighbor_valid', 'weight', 'grad', 'density', 'pressure', 'pair', 'pair_valid', 'pair_force',
                   'force', 'count', 'total_force', 'pos', 'vel', 'bad_mass'))


def _inverse(cx, value):
    return emit_recip(cx, value, seed=_exact, steps=0)


def _integer(cx, value):
    result = cx.temp(*value.shape, nl.int32)
    cx.issue('copy', result, value)
    return result


def _masked_vector(cx, mask, vector, base=None):
    result = cx.binary('fill', vector, 0.) if base is None else cx.binary('copy', base)
    for axis in range(3):
        cx.issue('copy_if', result.cols(axis), vector.cols(axis), mask)
    return result


def _directed(cx, active, mass):
    fields, op = cx.fields, cx.binary
    size = mass.shape[0]
    pos = _masked_vector(cx, active, fields['pos'])
    radius = cx.select(active, fields['smoothing_length'], 1.)
    square = op('mul', radius)
    inverse = _inverse(cx, square)
    scale = op('scale', _inverse(cx, op('mul', square, radius)), 315 / (64 * pi))
    slope = op('mul', op('scale', scale, -6.), inverse)
    neighbor = cx.temp(size, size)
    weight = fields['weight'] = cx.temp(size, size)
    grad = fields['grad'] = cx.temp(size, 3 * size)
    ones = op('fill', pos, 1.)
    terms = []
    for source in range(size):
        delta = op('mul_rows', ones, pos.rows(source, 1))
        cx.issue('sub', delta, pos, delta)
        distance = emit_dot3(cx, delta, delta)
        mask = neighbor.cols(source)
        cx.issue('greater', mask, square, distance)
        cx.issue('mul', mask, mask, active)
        cx.issue('mul_rows', mask, mask, active.rows(source, 1))
        ratio = op('mul', distance, inverse)
        cx.issue('sub', ratio, ones.cols(0), ratio)
        factor = cx.select(mask, ratio, 0.)
        squared = op('mul', factor)
        column = weight.cols(source)
        cx.issue('mul', column, squared, factor)
        cx.issue('mul', column, column, scale)
        terms.append(op('mul_rows', column, mass.rows(source, 1)))
        cx.issue('mul', squared, squared, slope)
        gradient = _scale(cx, squared, delta)
        cx.issue('copy', grad.cols(3 * source, 3), gradient)
        _release(cx, delta, distance, ratio, factor, squared, gradient)
    _release(cx, pos, radius, square, inverse, scale, slope, ones)
    fields['neighbor_valid'] = _integer(cx, neighbor)
    fields['density'] = _accumulate(cx, terms)
    return neighbor


def _pairs(cx, neighbor, mass, coefficient):
    fields, op = cx.fields, cx.binary
    size = mass.shape[0]
    slots = max(1, size * (size - 1) // 2)
    pair = fields['pair'] = cx.temp(slots, 2, nl.int32)
    enabled = cx.temp(slots, 1)
    forces = fields['pair_force'] = cx.temp(slots, 6)
    force = fields['force'] = op('fill', fields['pos'], 0.)
    count = op('fill', mass, 0.)
    if size == 1:
        for tile in (pair, enabled, forces):
            cx.issue('fill', tile, tile, 0)
    for slot, (first, second) in enumerate(combinations(range(size), 2)):
        flag = enabled.rows(slot, 1)
        cx.issue('add', flag, neighbor.rows(first, 1).cols(second), neighbor.rows(second, 1).cols(first))
        cx.issue('ge', flag, flag, 1.)
        left = _scale(cx, coefficient.rows(first, 1), fields['grad'].rows(first, 1).cols(3 * second, 3))
        right = _scale(cx, coefficient.rows(second, 1), fields['grad'].rows(second, 1).cols(3 * first, 3))
        product = op('mul', mass.rows(first, 1), mass.rows(second, 1))
        difference = op('sub', right, left)
        value = _scale(cx, product, difference)
        record = forces.rows(slot, 1)
        cx.issue('copy', record.cols(0, 3), value)
        cx.issue('neg', record.cols(3, 3), value)
        contribution = _masked_vector(cx, flag, value)
        for end, index in enumerate((first, second)):
            cell = pair.rows(slot, 1).cols(end)
            cx.issue('fill', cell, cell, index)
            target = force.rows(index, 1)
            cx.issue('sub' if end else 'add', target, target, contribution)
            hits = count.rows(index, 1)
            cx.issue('add', hits, hits, flag)
        _release(cx, left, right, product, difference, value, contribution)
    fields['pair_valid'] = _integer(cx, enabled)
    fields['count'] = _integer(cx, count)


def emit(cx, model, constants):
    fields, op = cx.fields, cx.binary
    valid = op('copy', fields['valid'])
    raw = fields['mass']
    positive = op('greater', raw, op('fill', raw, 0.))
    active = op('mul', valid, op('mul', positive, op('lt', raw, float('inf'))))
    fields['bad_mass'] = _integer(cx, op('sub', valid, active))
    mass = cx.select(active, raw, 0.)
    neighbor = _directed(cx, active, mass)
    fields['pressure'] = cx.temp(*mass.shape)
    original = fields['valid']
    fields['valid'] = active
    sph_pressure.emit(cx, model, constants)
    fields['valid'] = original
    density = cx.select(active, fields['density'], 1.)
    coefficient = op('mul', fields['pressure'], _inverse(cx, op('mul', density)))
    _pairs(cx, neighbor, mass, coefficient)
    applied = _masked_vector(cx, active, fields['external_force'])
    total = fields['total_force'] = op('add', fields['force'], applied)
    acceleration = _scale(cx, _inverse(cx, cx.select(active, raw, 1.)), total)
    step = op('mul_rows', active, fields['dt'])
    moving = op('greater', op('abs', step), op('fill', step, 0.))
    velocity = emit_scale_add(cx, fields['vel'], step, acceleration)
    position = emit_scale_add(cx, fields['pos'], step, velocity)
    fields['vel'] = _masked_vector(cx, moving, velocity, fields['vel'])
    fields['pos'] = _masked_vector(cx, moving, position, fields['pos'])


def build(m=None, G=1, *, count=1):
    if isinstance(m, int):
        count = m
    elif m is not None:
        return m.cache((__name__, G, count), lambda: build(G=G, count=count))
    if type(count) is not int or count < 1:
        raise ValueError('expected positive particle count')
    cx = conv.Context(G)
    for name in BINDING.reads:
        width = 3 if name in ('pos', 'vel', 'external_force') else 1
        cx.fields[name] = cx.temp(1 if name == 'dt' else count, width, nl.int32 if name == 'valid' else nl.float32)
    emit(cx, m, ())
    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    inputs = len(BINDING.reads)
    cx.instructions['DMA'] = inputs + len(outputs)

    @nki.jit
    def kernel(pos, vel, mass, smoothing_length, reference_density, pressure_coefficient, external_force, dt, valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, source in enumerate((pos, vel, mass, smoothing_length, reference_density, pressure_coefficient,
                                        external_force, dt, valid)):
            nisa.dma_copy(dst=slots[index], src=source)
        conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            dest = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=dest, src=slots[index])
            results.append(dest)
        return tuple(results)

    types = (np.float32,) * (inputs - 1) + (np.int32,)
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       kernel, shapes[:inputs], types)


def pack(pos, vel, mass, smoothing_length, reference_density, pressure_coefficient, external_force, dt, valid, *, eos):
    pos = np.asarray(pos)
    if eos != 'linear' or pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype != np.float32:
        raise ValueError('expected linear EOS and float32 pos (env, particle, 3)')
    vel, mass, valid = np.asarray(vel, np.float32), np.asarray(mass, np.float32), np.asarray(valid, bool)
    if vel.shape != pos.shape or mass.shape != pos.shape[:2] or valid.shape != mass.shape:
        raise ValueError('vel, mass and valid must match pos')
    data = SimpleNamespace(nenv=len(pos), pos=pos, vel=vel, mass=mass, valid=valid)
    for name, value in [('smoothing_length', smoothing_length), ('reference_density', reference_density),
                        ('pressure_coefficient', pressure_coefficient), ('external_force', external_force), ('dt', dt)]:
        shape = pos.shape if name == 'external_force' else (len(pos),) if name == 'dt' else mass.shape
        setattr(data, name, np.broadcast_to(np.asarray(value, np.float32), shape))
    active = valid & np.isfinite(mass) & (mass > 0)
    radius = data.smoothing_length[active]
    if not np.isfinite(pos[active]).all() or not (np.isfinite(radius) & (radius > 0)).all():
        raise ValueError('active positions must be finite and lengths finite and positive')
    return data


def sph_dual_support(pos, vel, mass, smoothing_length, reference_density, pressure_coefficient, external_force,
                     dt, valid, *, eos, G=1):
    data = pack(pos, vel, mass, smoothing_length, reference_density, pressure_coefficient, external_force,
                dt, valid, eos=eos)
    nenv, size = data.mass.shape
    pairs = size * (size - 1) // 2
    tails = ((size, size), (size, size), (size, size, 3), (size,), (size,), (pairs, 2), (pairs,), (pairs, 2, 3),
             (size, 3), (size,), (size, 3), (size, 3), (size, 3), (size,))
    result = {}
    for name, tail in zip(BINDING.writes, tails, strict=True):
        dtype = bool if name in ('neighbor_valid', 'pair_valid', 'bad_mass') else (
            np.int32 if name in ('pair', 'count') else np.float32)
        result[name] = np.empty((nenv, *tail), dtype)
    if size and nenv:
        kernel = build(count=size, G=G)
        width = 128 * G
        for batch, inputs in enumerate(kernel.batches(data)):
            for target, output in zip(result.values(), kernel.simulate_batch(*inputs), strict=True):
                chunk = target[batch * width:(batch + 1) * width]
                if chunk.size:
                    chunk[:] = output.reshape(width, *target.shape[1:])[:len(chunk)]
    return result


run = sph_dual_support
