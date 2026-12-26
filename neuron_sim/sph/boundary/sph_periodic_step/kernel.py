"""Fused periodic Poly6 step. Only box geometry, support and slot layout are static."""

from math import isfinite, pi
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.sph.core.sph_pressure import kernel as sph_pressure
from neuron_sim.primitives.vector_math.kernel import _release, _scale, emit_dot3, emit_scale_add
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.sph.core.sph_density.kernel import _accumulate, _exact
from neuron_sim.types import Binding

BINDING = Binding('sph_periodic_step',
                  ('pos', 'vel', 'mass', 'valid', 'reference_density', 'pressure_coefficient',
                   'external_force', 'dt', 'crossings'),
                  ('wrapped_pos', 'pair', 'pair_valid', 'displacement', 'density', 'pressure', 'grad_i',
                   'pair_force', 'force', 'count', 'total_force', 'pos', 'vel', 'crossings', 'bad_mass'))


def _integer(cx, value):
    result = cx.temp(*value.shape, nl.int32)
    cx.issue('copy', result, value)
    return result


def _period_divmod(cx, distance, length):
    """Reduce all periodic axes by whole boxes, then derive the count as in float32 divmod."""
    remainder = cx.binary('abs', distance)
    for exponent in reversed(range(24)):
        span = cx.binary('scale', length, float(2**exponent))
        candidate = cx.binary('sub', remainder, span)
        take = cx.binary('ge', candidate, 0.)
        cx.issue('copy_if', remainder, candidate, take)
        _release(cx, span, candidate, take)
    negative = cx.binary('lt', distance, 0.)
    opposite = cx.binary('neg', remainder)
    cx.issue('copy_if', remainder, opposite, negative)
    cx.release(opposite)
    whole = cx.binary('sub', distance, remainder)
    quotient = emit_div(cx, whole, length, seed=_exact, steps=0)
    nearest = _integer(cx, quotient)
    cx.issue('copy', quotient, nearest)
    _release(cx, whole, nearest)
    cx.issue('lt', negative, remainder, 0.)
    cx.issue('sub', quotient, quotient, negative)
    cx.issue('mul', negative, negative, length)
    cx.issue('add', remainder, remainder, negative)
    cx.release(negative)
    return quotient, remainder


def _wrap(cx, pos, active, axes):
    wrapped = cx.binary('copy', pos)
    turns = cx.temp(*pos.shape, nl.int32)
    cx.issue('fill', turns, turns, 0)
    if not axes:
        return wrapped, turns
    distance, length, outside = (cx.temp(pos.shape[0], len(axes)) for _ in range(3))
    for index, (axis, low, width) in enumerate(axes):
        high = float(np.float32(low + width))
        coord = pos.cols(axis)
        below = outside.cols(index)
        cx.issue('lt', below, coord, low)
        above = cx.binary('ge', coord, high)
        cx.issue('add', below, below, above)
        cx.issue('mul', below, below, active)
        at_face = cx.binary('le', coord, high)
        cx.issue('mul', at_face, at_face, above)
        cx.issue('offset', distance.cols(index), coord, -low)
        cx.issue('fill', length.cols(index), coord, width)
        cx.issue('copy_if', distance.cols(index), length.cols(index), at_face)
        _release(cx, above, at_face)
    quotient, remainder = _period_divmod(cx, distance, length)
    _release(cx, distance, length)
    for index, (axis, low, width) in enumerate(axes):
        value = cx.binary('offset', remainder.cols(index), low)
        carry = cx.binary('ge', value, float(np.float32(low + width)))
        count = cx.binary('add', quotient.cols(index), carry)
        origin = cx.binary('fill', value, low)
        cx.issue('copy_if', value, origin, carry)
        cx.issue('copy_if', wrapped.cols(axis), value, outside.cols(index))
        selected = cx.select(outside.cols(index), count, 0.)
        cx.issue('copy', turns.cols(axis), selected)
        _release(cx, value, carry, count, origin, selected)
    _release(cx, quotient, remainder, outside)
    return wrapped, turns


def _add_word(cx, dst, source, change):
    cx.ops.append(('add_word', dst.ref(), source.ref(), change.ref()))
    cx.instructions['GpSimd'] += 1


def execute_ops(slots, ops):
    for instruction in ops:
        op, dst, source, change = instruction
        if op == 'add_word':
            nisa.tensor_tensor(dst=conv._view(slots, dst), data1=conv._view(slots, source),
                               data2=conv._view(slots, change), op=nl.add, engine=nisa.engine.gpsimd)
        else:
            conv.execute_ops(slots, (instruction,))


def _crossings(cx, words, entry, exit_turns):
    """Add signed increments to interleaved low/high words with unsigned carry/borrow."""
    result = cx.temp(*words.shape, nl.int32)
    for axis in range(3):
        low, high = words.cols(2 * axis), words.cols(2 * axis + 1)
        for change in (entry.cols(axis), exit_turns.cols(axis)):
            old_sign = cx.binary('lt', low, 0.)
            updated = result.cols(2 * axis)
            _add_word(cx, updated, low, change)
            new_sign = cx.binary('lt', updated, 0.)
            direction = cx.binary('lt', change, 0.)
            cx.issue('sub', direction, old_sign, direction)
            cx.issue('sub', new_sign, old_sign, new_sign)
            cx.issue('mul', new_sign, new_sign)
            cx.issue('mul', direction, direction, new_sign)
            carry = _integer(cx, direction)
            _add_word(cx, result.cols(2 * axis + 1), high, carry)
            low, high = result.cols(2 * axis), result.cols(2 * axis + 1)
            _release(cx, old_sign, new_sign, direction, carry)
    return result


def _geometry(cx, wrapped, active, axes, left, right, radius2, peak):
    first = conv.gather_static(cx, wrapped, left)
    second = conv.gather_static(cx, wrapped, right)
    endpoints = conv.gather_static(cx, active, left)
    other = conv.gather_static(cx, active, right)
    cx.issue('mul', endpoints, endpoints, other)
    cx.issue('sub', first, first, second)
    _release(cx, second, other)
    delta = cx.binary('fill', first, 0.)
    for axis in range(3):
        cx.issue('copy_if', delta.cols(axis), first.cols(axis), endpoints)
    cx.release(first)
    for axis, _, width in axes:
        column = delta.cols(axis)
        negative = cx.binary('lt', column, -width / 2)
        positive = cx.binary('neg', column)
        cx.issue('lt', positive, positive, -width / 2)
        cx.issue('sub', negative, negative, positive)
        cx.issue('scale', negative, negative, width)
        cx.issue('add', column, column, negative)
        _release(cx, negative, positive)
    squared = emit_dot3(cx, delta, delta)
    inside = cx.binary('lt', squared, radius2)
    cx.issue('mul', inside, inside, endpoints)
    cx.release(endpoints)
    cx.issue('scale', squared, squared, -1. / radius2)
    cx.issue('offset', squared, squared, 1.)
    base = cx.select(inside, squared, 0.)
    cx.release(squared)
    factor = cx.binary('mul', base)
    weight = cx.binary('mul', factor, base)
    cx.issue('scale', weight, weight, peak)
    cx.issue('scale', factor, factor, float(np.float32(-6 * peak) / np.float32(radius2)))
    gradient = _scale(cx, factor, delta)
    _release(cx, base, factor)
    return delta, inside, weight, gradient


def _density(cx, mass, peak, weight, left, right):
    terms = [cx.binary('scale', mass, peak)]
    terms.extend(cx.temp(*mass.shape) for _ in range(mass.shape[0] - 1))
    for target, source in ((left, right), (right, left)):
        contribution = conv.gather_static(cx, mass, source)
        cx.issue('mul', contribution, contribution, weight)
        for slot, (particle, neighbor) in enumerate(zip(target, source, strict=True)):
            rank = neighbor + (neighbor < particle)
            cx.issue('copy', terms[rank].rows(particle, 1), contribution.rows(slot, 1))
        cx.release(contribution)
    return _accumulate(cx, terms)


def _pair_forces(cx, mass, density, pressure, gradient, inside, left, right):
    bounded = cx.binary('lt', density, 2.**64)
    squared = cx.binary('mul', density)
    zero = cx.binary('fill', density, 0.)
    usable = cx.binary('greater', squared, zero)
    cx.issue('mul', usable, usable, bounded)
    denominator = cx.select(usable, squared, 1.)
    _release(cx, zero, bounded, squared)
    term = emit_div(cx, pressure, denominator, seed=_exact, steps=0)
    cx.release(denominator)
    factors = []
    for field, op in ((mass, 'mul'), (term, 'add'), (usable, 'mul')):
        first = conv.gather_static(cx, field, left)
        second = conv.gather_static(cx, field, right)
        cx.issue(op, first, first, second)
        cx.release(second)
        factors.append(first)
    _release(cx, usable, term)
    product, total, both = factors
    cx.issue('mul', product, product, total)
    cx.issue('neg', product, product)
    cx.issue('mul', both, both, inside)
    magnitude = cx.binary('abs', gradient)
    nonzero = cx.temp(len(left), 1)
    cx.issue('sum_cols', nonzero, magnitude)
    cx.issue('le', nonzero, nonzero, 0.)
    cx.issue('greater', both, both, nonzero)
    scale = cx.select(both, product, 0.)
    first = _scale(cx, scale, gradient)
    second = cx.binary('neg', first)
    _release(cx, magnitude, nonzero, product, total, both, scale)
    pair_force = cx.temp(len(left), 6)
    force = cx.binary('fill', cx.fields['pos'], 0.)
    count = cx.binary('fill', mass, 0.)
    for end, values in enumerate((first, second)):
        cx.issue('copy', pair_force.cols(3 * end, 3), values)
        cx.release(values)
    for indices in (left, right):
        conv.scatter_add_static(cx, count, indices, inside)
    for slot, endpoints in enumerate(zip(left, right, strict=True)):
        for end, particle in enumerate(endpoints):
            target = force.rows(particle, 1)
            cx.issue('add', target, target, pair_force.rows(slot, 1).cols(3 * end, 3))
    counts = _integer(cx, count)
    cx.release(count)
    return pair_force, force, counts


def _advance(cx, wrapped, mass, active, force, axes):
    fields = cx.fields
    applied = cx.binary('fill', force, 0.)
    for axis in range(3):
        cx.issue('copy_if', applied.cols(axis), fields['external_force'].cols(axis), active)
    total = cx.binary('add', force, applied)
    cx.release(applied)
    safe = cx.select(active, mass, 1.)
    inverse = emit_recip(cx, safe, seed=_exact, steps=0)
    cx.release(safe)
    acceleration = _scale(cx, inverse, total)
    cx.release(inverse)
    step = cx.binary('mul_rows', active, fields['dt'])
    stationary = cx.binary('abs', step)
    cx.issue('le', stationary, stationary, 0.)
    velocity = emit_scale_add(cx, fields['vel'], step, acceleration)
    position = emit_scale_add(cx, wrapped, step, velocity)
    _release(cx, acceleration, step)
    for axis in range(3):
        cx.issue('copy_if', velocity.cols(axis), fields['vel'].cols(axis), stationary)
        cx.issue('copy_if', position.cols(axis), wrapped.cols(axis), stationary)
    cx.release(stationary)
    result, turns = _wrap(cx, position, active, axes)
    cx.release(position)
    return total, result, velocity, turns


def emit(cx, axes, radius):
    fields = cx.fields
    raw = fields['mass']
    size = raw.shape[0]
    left = tuple(first for first in range(size) for second in range(first + 1, size))
    right = tuple(second for first in range(size) for second in range(first + 1, size))
    zero = cx.binary('fill', raw, 0.)
    positive = cx.binary('greater', raw, zero)
    finite = cx.binary('le', raw, float(np.finfo(np.float32).max))
    cx.issue('mul', positive, positive, finite)
    active = cx.select(fields['valid'], positive, 0.)
    invalid = cx.binary('copy', fields['valid'])
    cx.issue('sub', invalid, invalid, active)
    bad_mass = _integer(cx, invalid)
    _release(cx, zero, positive, finite, invalid)
    mass = cx.select(active, raw, 0.)
    wrapped, entry = _wrap(cx, fields['pos'], active, axes)
    radius2 = np.float32(radius * radius)
    peak = float(np.float32(315 / (64 * pi)) / (radius2 * radius))
    pair = cx.temp(max(1, len(left)), 2, nl.int32)
    if left:
        for slot, endpoints in enumerate(zip(left, right, strict=True)):
            for end, particle in enumerate(endpoints):
                column = pair.rows(slot, 1).cols(end)
                cx.issue('fill', column, column, particle)
        delta, inside, weight, gradient = _geometry(cx, wrapped, active, axes, left, right, float(radius2), peak)
        density = _density(cx, mass, peak, weight, left, right)
        cx.release(weight)
    else:
        cx.issue('fill', pair, pair, 0)
        delta = cx.binary('fill', wrapped, 0.)
        gradient = cx.binary('fill', wrapped, 0.)
        inside = cx.binary('fill', mass, 0.)
        density = cx.binary('scale', mass, peak)
    pressure = cx.temp(size, 1)
    cx.fields = dict(fields, density=density, pressure=pressure, valid=active)
    sph_pressure.emit(cx, None, ())
    cx.fields = fields
    enabled = _integer(cx, inside)
    if left:
        pair_force, force, count = _pair_forces(cx, mass, density, pressure, gradient, inside, left, right)
    else:
        pair_force = cx.temp(1, 6)
        cx.issue('fill', pair_force, pair_force, 0.)
        force = cx.binary('fill', wrapped, 0.)
        count = _integer(cx, inside)
    cx.release(inside)
    total, pos, vel, exit_turns = _advance(cx, wrapped, mass, active, force, axes)
    crossings = _crossings(cx, fields['crossings'], entry, exit_turns)
    _release(cx, entry, exit_turns, active, mass)
    return (wrapped, pair, enabled, delta, density, pressure, gradient, pair_force, force, count, total, pos, vel,
            crossings, bad_mass)


def build(m, G=1, *, origin, box_size, periodic, smoothing_length):
    """Specialize for m particles, shared orthogonal box and scalar support."""
    if type(m) is not int or m < 1:
        raise ValueError('expected positive particle count')
    low = np.asarray(origin, np.float32)
    width = np.asarray(box_size, np.float32)
    flags = np.asarray(periodic, bool)
    radius = np.asarray(smoothing_length, np.float32)
    if any(vector.shape != (3,) for vector in (low, width, flags)):
        raise ValueError('expected xyz origin, box_size and periodic')
    if radius.ndim or not isfinite(radius) or radius <= 0 or not all(isfinite(value) for value in low):
        raise ValueError('expected finite origin and positive finite smoothing length')
    if not all(isfinite(value) and value > 0 for value in width):
        raise ValueError('expected positive finite box_size')
    axes = tuple((axis, float(low[axis]), float(width[axis])) for axis in range(3) if flags[axis])
    cx = conv.Context(G)
    for name, columns in zip(BINDING.reads, (3, 3, 1, 1, 1, 1, 3, 1, 6), strict=True):
        dtype = nl.int32 if name in ('valid', 'crossings') else nl.float32
        cx.fields[name] = cx.temp(1 if name == 'dt' else m, columns, dtype)
    outputs = tuple(tile.slot for tile in emit(cx, axes, radius[()]))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError(cx.slot_bytes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(pos, vel, mass, valid, reference_density, pressure_coefficient, external_force, dt, crossings):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        sources = (pos, vel, mass, valid, reference_density, pressure_coefficient, external_force, dt, crossings)
        for index, source in enumerate(sources):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    physical = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:len(BINDING.reads)])
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       kernel, shapes[:len(physical)], physical)


def pack(pos, vel, mass, valid, reference_density, pressure_coefficient, external_force, dt, *, eos, crossings=None):
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.shape[2] != 3 or pos.dtype != np.float32 or eos != 'linear':
        raise ValueError('expected float32 (env, particle, 3) positions and linear eos')
    vel = np.asarray(vel, np.float32)
    mass = np.asarray(mass, np.float32)
    valid = np.asarray(valid, bool)
    if vel.shape != pos.shape or mass.shape != pos.shape[:2] or valid.shape != mass.shape:
        raise ValueError('inconsistent particle arrays')
    turns = np.zeros(pos.shape, np.int64) if crossings is None else np.asarray(crossings)
    if turns.shape != pos.shape or turns.dtype.kind != 'i':
        raise ValueError('expected signed crossings matching positions')
    return SimpleNamespace(nenv=len(pos), pos=pos, vel=vel, mass=mass, valid=valid,
                           reference_density=np.broadcast_to(reference_density, mass.shape),
                           pressure_coefficient=np.broadcast_to(pressure_coefficient, mass.shape),
                           external_force=np.broadcast_to(external_force, pos.shape),
                           dt=np.broadcast_to(dt, (len(pos),)),
                           crossings=np.ascontiguousarray(turns, np.int64).view(np.int32))


def _outputs(data):
    size = data.mass.shape[1]
    pairs = size * (size - 1) // 2
    result = {}
    for name in BINDING.writes:
        dtype = np.float32
        if name in ('bad_mass', 'pair_valid'):
            dtype = bool
        elif name in ('pair', 'count'):
            dtype = np.int32
        elif name == 'crossings':
            dtype = np.int64
        tail = {'pair': (pairs, 2), 'pair_valid': (pairs,), 'displacement': (pairs, 3), 'grad_i': (pairs, 3),
                'pair_force': (pairs, 2, 3)}.get(name, (size, 3))
        if name in ('density', 'pressure', 'bad_mass', 'count'):
            tail = (size,)
        result[name] = np.empty((data.nenv, *tail), dtype)
    return result


def execute(leaf, data, launch):
    result = _outputs(data)
    width = 128 * leaf.G
    for batch, args in enumerate(leaf.batches(data)):
        for name, tile in zip(leaf.writes, launch(*args), strict=True):
            target = result[name][batch * width:(batch + 1) * width]
            if name == 'crossings':
                tile = tile.view(np.int64)
            if target.size:
                target[:] = tile.reshape(width, *target.shape[1:])[:len(target)]
    return result


def sph_periodic_step(pos, vel, mass, valid, origin, box_size, periodic, smoothing_length,
                      reference_density, pressure_coefficient, external_force, dt, *, eos, crossings=None, G=1):
    data = pack(pos, vel, mass, valid, reference_density, pressure_coefficient, external_force, dt,
                eos=eos, crossings=crossings)
    size = data.mass.shape[1]
    leaf = build(max(1, size), G, origin=origin, box_size=box_size, periodic=periodic,
                 smoothing_length=smoothing_length)
    return execute(leaf, data, leaf.simulate_batch) if size else _outputs(data)
