"""Minimum-image particle pairs with directed Poly6 support and a periodic Euler step."""

from math import pi
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math.kernel import _scale, emit_dot3
from neuron_sim.sph.core.sph_density.kernel import _accumulate
from neuron_sim.sph.boundary.sph_periodic_transport.kernel import _inverse, _repeat
from neuron_sim.sph.boundary.sph_periodic_multires.static import BINDING


def _xyz(cx, scalar):
    result = cx.temp(scalar.shape[0], 3)
    for axis in range(3):
        cx.issue('copy', result.cols(axis), scalar)
    return result


def _integer(cx, value):
    result = cx.temp(*value.shape, nl.int32)
    cx.issue('copy', result, value)
    return result


def _divmod_box(cx, distance, width):
    """Binary long division: subtract whole boxes without rounding a large width * quotient."""
    op = cx.binary
    remainder = op('abs', distance)
    turns = op('fill', distance, 0.)
    trial, take = cx.temp(*width.shape), cx.temp(*width.shape)
    for bit in reversed(range(24)):
        cx.issue('scale', trial, width, 2.**bit)
        cx.issue('sub', trial, remainder, trial)
        cx.issue('ge', take, trial, 0.)
        cx.issue('copy_if', remainder, trial, take)
        cx.issue('scale', take, take, 2.**bit)
        cx.issue('add', turns, turns, take)
    cx.release(trial)
    cx.release(take)
    negative = op('lt', distance, 0.)
    signed = cx.select(negative, op('neg', turns), turns)
    borrow = op('mul', negative, op('greater', remainder, op('fill', remainder, 0.)))
    return op('sub', signed, borrow), cx.select(borrow, op('sub', width, remainder), remainder)


def _wrap(cx, pos, box):
    op = cx.binary
    low, width, high, mask = box
    coord = cx.select(mask, pos, low)
    below = op('greater', low, coord)
    under_high = op('greater', high, coord)
    outside = op('add', below, op('lt', under_high, 1.))
    unequal = op('add', under_high, op('greater', coord, high))
    distance = cx.select(unequal, op('sub', coord, low), width)
    turns, offset = _divmod_box(cx, distance, width)
    value = op('add', low, offset)
    inside = op('greater', high, value)
    turns = op('add', turns, op('lt', inside, 1.))
    return cx.select(outside, cx.select(inside, value, low), pos), cx.select(outside, turns, 0.)


def _accumulate_turns(cx, history, carry):
    """Propagate signed turns through four base-65536 digits without rounding int64 history."""
    op = cx.binary
    result = cx.temp(*history.shape, nl.int32)
    for start in range(0, 12, 3):
        total = op('add', op('copy', history.cols(start, 3)), carry)
        nearest = op('copy', _integer(cx, op('scale', total, 2.**-16)))
        remainder = op('sub', total, op('scale', nearest, 65536.))
        borrow = op('lt', remainder, 0.)
        carry = op('sub', nearest, borrow)
        cx.issue('copy', result.cols(start, 3), op('add', remainder, op('scale', borrow, 65536.)))
    return result


def _interactions(cx, ends, active, mass, periodic):
    fields, op = cx.fields, cx.binary
    count, slots = mass.shape[0], len(ends[0])

    def gather(value):
        return tuple(conv.gather_static(cx, value, ids) for ids in ends)

    pair = cx.temp(slots, 2, nl.int32)
    for side, ids in enumerate(ends):
        for slot, particle in enumerate(ids):
            cell = pair.rows(slot, 1).cols(side)
            cx.issue('fill', cell, cell, particle)
    fields['pair'] = pair
    live = op('mul', *gather(active))
    if count == 1:
        cx.issue('fill', live, live, 0.)
    clean = cx.select(_xyz(cx, active), fields['wrapped_pos'], 0.)
    raw = op('sub', *gather(clean))
    width = _repeat(cx, fields['box_size'], slots)
    shift = op('greater', op('abs', raw), op('scale', width, .5))
    signed = cx.select(op('lt', raw, 0.), op('neg', width), width)
    corrected = op('sub', raw, cx.select(op('mul_rows', shift, periodic), signed, 0.))
    delta = cx.select(_xyz(cx, live), corrected, 0.)
    fields['displacement'] = delta
    distance = emit_dot3(cx, delta, delta)
    radius = cx.select(active, fields['smoothing_length'], 1.)
    square = op('mul', radius)
    inverse = _inverse(cx, square)
    scale = op('scale', _inverse(cx, op('mul', square, radius)), 315 / (64 * pi))
    slope = op('mul', op('scale', scale, -6.), inverse)
    neighbors = cx.temp(count * count, 1, nl.int32)
    weight = cx.temp(count * count, 1)
    grad = cx.temp(count * count, 3)
    cx.issue('fill', grad, grad, 0.)
    self_weight = cx.select(active, scale, 0.)
    self_term = op('mul', self_weight, mass)
    terms = [cx.temp(count, 1) for _ in range(count)]
    for particle in range(count):
        diagonal = particle * (count + 1)
        cx.issue('copy', neighbors.rows(diagonal, 1), active.rows(particle, 1))
        cx.issue('copy', weight.rows(diagonal, 1), self_weight.rows(particle, 1))
        cx.issue('copy', terms[particle].rows(particle, 1), self_term.rows(particle, 1))
    masses = gather(mass)
    masks, gradients = [], []
    for side, ids in enumerate(ends):
        other = ends[1 - side]
        support = op('greater', conv.gather_static(cx, square, ids), distance)
        enabled = op('mul', live, support)
        masks.append(enabled)
        ratio = op('mul', distance, conv.gather_static(cx, inverse, ids))
        base = cx.select(enabled, op('offset', op('neg', ratio), 1.), 0.)
        squared = op('mul', base)
        kernel = op('mul', conv.gather_static(cx, scale, ids), op('mul', squared, base))
        factor = op('mul', conv.gather_static(cx, slope, ids), squared)
        gradient = _scale(cx, factor, delta if not side else op('neg', delta))
        gradients.append(gradient)
        if count > 1:
            indices = [row * count + col for row, col in zip(ids, other, strict=True)]
            conv.scatter_static(cx, neighbors, indices, enabled)
            conv.scatter_static(cx, weight, indices, kernel)
            conv.scatter_static(cx, grad, indices, gradient)
            contribution = op('mul', kernel, masses[1 - side])
            for slot, (target, source) in enumerate(zip(ids, other, strict=True)):
                cx.issue('copy', terms[source].rows(target, 1), contribution.rows(slot, 1))
    density = _accumulate(cx, terms)
    fields.update(neighbor_valid=neighbors, weight=weight, grad=grad, density=density)
    union = op('ge', op('add', *masks), 1.)
    fields['pair_valid'] = _integer(cx, union)
    pressure = op('mul', fields['pressure_coefficient'], op('sub', density, fields['reference_density']))
    fields['pressure'] = cx.select(active, pressure, 0.)
    coeff = op('mul', fields['pressure'], _inverse(cx, cx.select(active, op('mul', density), 1.)))
    terms = [_scale(cx, value, gradient) for value, gradient in zip(gather(coeff), gradients, strict=True)]
    force_i = _scale(cx, op('neg', op('mul', *masses)), op('sub', *terms))
    pair_force = cx.temp(slots, 6)
    cx.issue('copy', pair_force.cols(0, 3), force_i)
    cx.issue('neg', pair_force.cols(3, 3), force_i)
    force = op('fill', fields['pos'], 0.)
    degree = op('fill', mass, 0.)
    for slot in range(slots):
        for side, ids in enumerate(ends):
            row = force.rows(ids[slot], 1)
            cx.issue('add', row, row, pair_force.rows(slot, 1).cols(3 * side, 3))
            row = degree.rows(ids[slot], 1)
            cx.issue('add', row, row, union.rows(slot, 1))
    fields.update(pair_force=pair_force, force=force, count=_integer(cx, degree))


def emit(cx, model, constants):
    fields, op = cx.fields, cx.binary
    mass, valid = fields['mass'], op('copy', fields['valid'])
    count = mass.shape[0]
    positive = op('greater', mass, op('fill', mass, 0.))
    finite = op('le', mass, float(np.finfo(np.float32).max))
    active = op('mul', valid, op('mul', positive, finite))
    fields['bad_mass'] = _integer(cx, op('sub', valid, active))
    low = _repeat(cx, fields['origin'], count)
    width = _repeat(cx, fields['box_size'], count)
    periodic = op('copy', fields['periodic'])
    mask = _xyz(cx, active)
    box = low, width, op('add', low, width), op('mul_rows', mask, periodic)
    wrapped, entry = _wrap(cx, fields['pos'], box)
    fields['wrapped_pos'] = wrapped
    _interactions(cx, constants, active, cx.select(active, mass, 0.), periodic)
    total = op('add', fields['force'], cx.select(mask, fields['external_force'], 0.))
    fields['total_force'] = total
    step = _xyz(cx, fields['dt'])
    moving = op('mul_rows', mask, op('greater', op('abs', step), op('fill', step, 0.)))
    acceleration = _scale(cx, _inverse(cx, cx.select(active, mass, 1.)), total)
    velocity = op('add', fields['vel'], op('mul_rows', acceleration, step))
    fields['vel'] = cx.select(moving, velocity, fields['vel'])
    advanced = cx.select(moving, op('add', wrapped, op('mul_rows', velocity, step)), wrapped)
    fields['pos'], exit_turns = _wrap(cx, advanced, box)
    fields['crossings'] = _accumulate_turns(cx, fields['crossings'], op('add', entry, exit_turns))


def build(count, G=1):
    if count < 1:
        raise ValueError('positive particle count required')
    cx = conv.Context(G)
    sizes = dict(pos=(count, 3), vel=(count, 3), external_force=(count, 3), crossings=(count, 12),
                 origin=(1, 3), box_size=(1, 3), periodic=(1, 3), dt=(1, 1))
    integers = ('valid', 'periodic', 'crossings')
    for name in BINDING.reads:
        cx.fields[name] = cx.temp(*sizes.get(name, (count, 1)), nl.int32 if name in integers else nl.float32)
    pairs = [(first, second) for first in range(count) for second in range(first + 1, count)]
    emit(cx, None, tuple(zip(*(pairs or [(0, 0)]), strict=True)))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    inputs = len(BINDING.reads)
    cx.instructions['DMA'] = inputs + len(outputs)
    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError(f'{cx.slot_bytes} bytes per partition')

    @nki.jit
    def kernel(pos, vel, mass, valid, origin, box_size, periodic, smoothing_length, reference_density,
               pressure_coefficient, external_force, dt, crossings):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, source in enumerate((pos, vel, mass, valid, origin, box_size, periodic, smoothing_length,
                                        reference_density, pressure_coefficient, external_force, dt, crossings)):
            nisa.dma_copy(dst=slots[index], src=source)
        conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            dest = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=dest, src=slots[index])
            results.append(dest)
        return tuple(results)

    types = tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads)
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       kernel, shapes[:inputs], types)


def pack(pos, vel, mass, valid, origin, box_size, periodic, smoothing_length, reference_density,
         pressure_coefficient, external_force, dt, crossings=None, *, eos='linear'):
    pos = np.asarray(pos)
    if pos.dtype != np.float32 or pos.ndim != 3 or pos.shape[-1] != 3 or eos != 'linear':
        raise ValueError('expected float32 pos (env, particle, 3) and linear pressure')
    nenv, count = pos.shape[:2]
    data = SimpleNamespace(nenv=nenv, pos=pos, vel=np.asarray(vel, np.float32), mass=np.asarray(mass, np.float32),
                           valid=np.asarray(valid, bool), dt=np.broadcast_to(np.asarray(dt, np.float32), (nenv,)),
                           external_force=np.broadcast_to(np.asarray(external_force, np.float32), pos.shape))
    if data.vel.shape != pos.shape or data.mass.shape != (nenv, count) or data.valid.shape != data.mass.shape:
        raise ValueError('particle shapes must match pos')
    for name, value in [('origin', origin), ('box_size', box_size), ('periodic', periodic)]:
        vector = np.asarray(value, bool if name == 'periodic' else np.float32)
        if vector.shape != (3,) or not np.isfinite(vector).all() or (name == 'box_size' and (vector <= 0).any()):
            raise ValueError(f'invalid {name}')
        setattr(data, name, np.broadcast_to(vector, (nenv, 3)))
    for name, value in [('smoothing_length', smoothing_length), ('reference_density', reference_density),
                        ('pressure_coefficient', pressure_coefficient)]:
        setattr(data, name, np.broadcast_to(np.asarray(value, np.float32), data.mass.shape))
    active = data.valid & np.isfinite(data.mass) & (data.mass > 0)
    radius = data.smoothing_length[active]
    if not np.isfinite(pos[active]).all() or not (np.isfinite(radius) & (radius > 0)).all():
        raise ValueError('invalid active position or smoothing length')
    history = np.zeros_like(pos, np.int64) if crossings is None else np.asarray(crossings)
    if history.shape != pos.shape or history.dtype.kind != 'i':
        raise ValueError('expected signed integer crossings matching pos')
    digits = np.ascontiguousarray(history, dtype='<i8').view('<u2').reshape(nenv, count, 3, 4)
    data.crossings = digits.swapaxes(2, 3).astype(np.int32)
    return data


def _tails(count):
    pairs = count * (count - 1) // 2
    vector, matrix = (count, 3), (count, count)
    return (vector, (pairs, 2), (pairs, 3), matrix, (pairs,), matrix, (*matrix, 3), (count,), (count,),
            (pairs, 2, 3), vector, (count,), vector, vector, vector, vector, (count,))


def unpack(outputs, nenv, count):
    result = {}
    for name, tile, tail in zip(BINDING.writes, outputs, _tails(count), strict=True):
        value = tile.reshape(-1, *tile.shape[2:])[:nenv]
        if not tail[0]:
            value = value[:, :0]
        if name in ('neighbor_valid', 'pair_valid', 'bad_mass'):
            value = value.astype(bool)
        if name == 'crossings':
            value = value.reshape(nenv, count, 4, 3)
            value = np.ascontiguousarray(value.swapaxes(2, 3), dtype='<u2').view('<i8')
        result[name] = value.reshape(nenv, *tail)
    return result


def sph_periodic_multires(*args, G=1, **kwargs):
    data = pack(*args, **kwargs)
    count = data.mass.shape[1]
    if not count or not data.nenv:
        types = dict(pair=np.int32, count=np.int32, neighbor_valid=bool, pair_valid=bool, bad_mass=bool,
                     crossings=np.int64)
        return {name: np.empty((data.nenv, *tail), types.get(name, np.float32))
                for name, tail in zip(BINDING.writes, _tails(count), strict=True)}
    leaf = build(count, G)
    chunks = []
    for index, batch in enumerate(leaf.batches(data)):
        size = min(128 * G, data.nenv - index * 128 * G)
        chunks.append(unpack(leaf.simulate_batch(*batch), size, count))
    return {name: np.concatenate([chunk[name] for chunk in chunks]) for name in BINDING.writes}
