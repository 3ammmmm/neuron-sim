"""Fused Poly6 pressure and semi-implicit Euler on a fixed particle cloud."""

from itertools import combinations
from math import pi
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math.kernel import _release, _scale, emit_dot3
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.sph.core.sph_density.kernel import _accumulate, _exact
from neuron_sim.types import Binding

BINDING = Binding('sph_pressure_step',
                  ('pos', 'vel', 'mass', 'neighbor_valid', 'smoothing_length', 'reference_density',
                   'pressure_coefficient', 'external_force', 'dt', 'valid'),
                  ('neighbor_valid', 'density', 'pressure', 'pair', 'pair_valid', 'grad_i', 'pair_force',
                   'force', 'count', 'total_force', 'pos', 'vel', 'bad_mass'))


def _masked_xyz(cx, mask, vector, fallback=None):
    result = cx.binary('fill', vector, 0.) if fallback is None else cx.binary('copy', fallback)
    for axis in range(3):
        cx.issue('copy_if', result.cols(axis), vector.cols(axis), mask)
    return result


def _positive(cx, value):
    zero = cx.binary('fill', value, 0.)
    positive = cx.binary('greater', value, zero)
    finite = cx.binary('le', value, float(np.finfo(np.float32).max))
    cx.issue('mul', positive, positive, finite)
    _release(cx, zero, finite)
    return positive


def _geometry(cx, fields, active, mass, edges, outputs):
    size = mass.shape[0]
    pos = _masked_xyz(cx, active, fields['pos'])
    radius = fields['smoothing_length']
    squared = cx.binary('mul', radius)
    cubed = cx.binary('mul', squared, radius)
    norm = cx.binary('fill', radius, 315 / (64 * pi))
    peak = emit_div(cx, norm, cubed, seed=_exact, steps=0)
    _release(cx, cubed, norm)
    flags = outputs['neighbor_valid'] = cx.temp(size, size, nl.int32)
    terms = [cx.binary('fill', mass, 0.) for _ in range(size)]
    self_delta = cx.binary('sub', pos)
    self_dist = emit_dot3(cx, self_delta, self_delta)
    limit = cx.binary('fill', mass, 1.)
    cx.issue('mul_rows', limit, limit, squared)
    diagonal = cx.binary('greater', limit, self_dist)
    cx.issue('mul', diagonal, diagonal, active)
    self_term = cx.select(diagonal, mass, 0.)
    cx.issue('mul_rows', self_term, self_term, peak)
    for index, term in enumerate(terms):
        cx.issue('copy', flags.rows(index, 1).cols(index), diagonal.rows(index, 1))
        cx.issue('copy', term.rows(index, 1), self_term.rows(index, 1))
    _release(cx, self_delta, self_dist, limit, diagonal, self_term)
    if edges:
        slots = len(edges)
        pair = outputs['pair'] = cx.temp(slots, 2, nl.int32)
        candidates = fields['neighbor_valid']
        allowed = cx.temp(slots, 1, nl.int32)
        for slot, (first, second) in enumerate(edges):
            for side, endpoint in enumerate((first, second)):
                target = pair.rows(slot, 1).cols(side)
                cx.issue('fill', target, target, endpoint)
            forward = candidates.rows(first, 1).cols(second)
            reverse = candidates.rows(second, 1).cols(first)
            cx.issue('copy', allowed.rows(slot, 1), forward)
            cx.issue('copy_if', allowed.rows(slot, 1), reverse, reverse)
        left, right = zip(*edges, strict=True)
        delta = conv.gather_static(cx, pos, left)
        other = conv.gather_static(cx, pos, right)
        cx.issue('sub', delta, delta, other)
        cx.release(other)
        distance = emit_dot3(cx, delta, delta)
        ones = cx.binary('fill', distance, 1.)
        bound = cx.binary('mul_rows', ones, squared)
        inside = cx.binary('greater', bound, distance)
        cx.release(bound)
        for indices in (left, right):
            enabled = conv.gather_static(cx, active, indices)
            cx.issue('mul', inside, inside, enabled)
            cx.release(enabled)
        valid = outputs['pair_valid'] = cx.temp(slots, 1, nl.int32)
        cx.issue('fill', valid, valid, 0)
        cx.issue('copy_if', valid, allowed, inside)
        inverse = emit_recip(cx, squared, seed=_exact, steps=0)
        cx.issue('mul_rows', distance, distance, inverse)
        cx.issue('sub', distance, ones, distance)
        radial = cx.select(valid, distance, 0.)
        _release(cx, inside, allowed, ones, distance)
        square = cx.binary('mul', radial)
        weight = cx.binary('mul', square, radial)
        cx.issue('mul_rows', weight, weight, peak)
        cx.issue('scale', peak, peak, -6.)
        cx.issue('mul', peak, peak, inverse)
        cx.issue('mul_rows', square, square, peak)
        outputs['grad_i'] = _scale(cx, square, delta)
        _release(cx, inverse, radial, square, delta)
        for sources, targets in ((left, right), (right, left)):
            contribution = conv.gather_static(cx, mass, sources)
            cx.issue('mul', contribution, contribution, weight)
            for slot, (src, dst) in enumerate(zip(sources, targets, strict=True)):
                cx.issue('copy', terms[src].rows(dst, 1), contribution.rows(slot, 1))
                cx.issue('copy', flags.rows(dst, 1).cols(src), valid.rows(slot, 1))
            cx.release(contribution)
        cx.release(weight)
    _release(cx, pos, squared, peak)
    outputs['density'] = _accumulate(cx, terms)


def _forces(cx, mass, edges, outputs):
    density = outputs['density']
    gradient = outputs['grad_i']
    squared = cx.binary('mul', density)
    usable = _positive(cx, squared)
    denominator = cx.select(usable, squared, 1.)
    terms = emit_div(cx, outputs['pressure'], denominator, seed=_exact, steps=0)
    _release(cx, squared, denominator)
    left, right = zip(*edges, strict=True)
    enabled = cx.binary('copy', outputs['pair_valid'])
    for indices in (left, right):
        ok = conv.gather_static(cx, usable, indices)
        cx.issue('mul', enabled, enabled, ok)
        cx.release(ok)
    cx.release(usable)
    nonnegative = cx.binary('ge', gradient, 0.)
    nonpositive = cx.binary('le', gradient, 0.)
    cx.issue('mul', nonnegative, nonnegative, nonpositive)
    moving = cx.temp(len(edges), 1)
    cx.issue('min_cols', moving, nonnegative)
    cx.issue('lt', moving, moving, 1.)
    cx.issue('mul', enabled, enabled, moving)
    _release(cx, nonnegative, nonpositive, moving)
    scale = conv.gather_static(cx, mass, left)
    other = conv.gather_static(cx, mass, right)
    cx.issue('mul', scale, scale, other)
    cx.issue('neg', scale, scale)
    cx.release(other)
    total = conv.gather_static(cx, terms, left)
    other = conv.gather_static(cx, terms, right)
    cx.issue('add', total, total, other)
    cx.issue('mul', scale, scale, total)
    coefficient = cx.select(enabled, scale, 0.)
    raw = _scale(cx, coefficient, gradient)
    first = _masked_xyz(cx, enabled, raw)
    _release(cx, terms, total, other, scale, coefficient, enabled, raw)
    pair_force = outputs['pair_force'] = cx.temp(len(edges), 6)
    cx.issue('copy', pair_force.cols(0, 3), first)
    cx.issue('neg', pair_force.cols(3, 3), first)
    cx.release(first)
    for slot, edge in enumerate(edges):
        for side, endpoint in enumerate(edge):
            net = outputs['force'].rows(endpoint, 1)
            count = outputs['count'].rows(endpoint, 1)
            cx.issue('add', net, net, pair_force.rows(slot, 1).cols(3 * side, 3))
            cx.issue('add', count, count, outputs['pair_valid'].rows(slot, 1))


def emit(cx, fields):
    """Borrow the ten input tiles and return resident outputs keyed by field name."""
    size = fields['mass'].shape[0]
    edges = tuple(combinations(range(size), 2))
    positive = _positive(cx, fields['mass'])
    active = cx.select(fields['valid'], positive, 0.)
    cx.release(positive)
    bad = cx.temp(size, 1, nl.int32)
    cx.issue('copy', bad, fields['valid'])
    good = cx.temp(size, 1, nl.int32)
    cx.issue('fill', good, good, 0)
    cx.issue('copy_if', bad, good, active)
    cx.release(good)
    outputs = {'bad_mass': bad}
    mass = cx.select(active, fields['mass'], 0.)
    _geometry(cx, fields, active, mass, edges, outputs)
    pressure = cx.binary('sub', outputs['density'], fields['reference_density'])
    cx.issue('mul', pressure, pressure, fields['pressure_coefficient'])
    outputs['pressure'] = cx.select(active, pressure, 0.)
    cx.release(pressure)
    outputs['force'] = cx.binary('fill', fields['pos'], 0.)
    count = outputs['count'] = cx.temp(size, 1, nl.int32)
    cx.issue('fill', count, count, 0)
    if edges:
        _forces(cx, mass, edges, outputs)
    applied = _masked_xyz(cx, active, fields['external_force'])
    total = outputs['total_force'] = cx.binary('add', outputs['force'], applied)
    cx.release(applied)
    step = fields['dt']
    zero_step = cx.binary('ge', step, 0.)
    nonpositive = cx.binary('le', step, 0.)
    cx.issue('mul', zero_step, zero_step, nonpositive)
    cx.issue('lt', zero_step, zero_step, 1.)
    cx.issue('mul_rows', active, active, zero_step)
    _release(cx, zero_step, nonpositive)
    safe = cx.select(active, mass, 1.)
    inverse = emit_recip(cx, safe, seed=_exact, steps=0)
    driving = _masked_xyz(cx, active, total)
    acc = _scale(cx, inverse, driving)
    _release(cx, safe, inverse, driving, mass)
    for name in ('vel', 'pos'):
        derivative = acc if name == 'vel' else outputs['vel']
        update = cx.temp(size, 3)
        for axis in range(3):
            cx.issue('mul_rows', update.cols(axis), derivative.cols(axis), step)
        cx.issue('add', update, fields[name], update)
        outputs[name] = _masked_xyz(cx, active, update, fields[name])
        cx.release(update)
    _release(cx, active, acc)
    return outputs


def build(count, G=1):
    if type(count) is not int or count < 1:
        raise ValueError('expected a positive particle count')
    cx = conv.Context(G)
    specs = ((count, 3), (count, 3), (count, 1), (count, count), (1, 1), (count, 1),
             (count, 1), (count, 3), (1, 1), (count, 1))
    types = tuple(np.int32 if name in ('valid', 'neighbor_valid') else np.float32 for name in BINDING.reads)
    fields = {name: cx.temp(*shape, nl.int32 if dtype == np.int32 else nl.float32)
              for name, shape, dtype in zip(BINDING.reads, specs, types, strict=True)}
    result = emit(cx, fields)
    names = tuple(name for name in BINDING.writes if name in result)
    indices = tuple(result[name].slot for name in names)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {conv.CAPACITY}')
    cx.instructions['DMA'] = len(fields) + len(indices)

    @nki.jit
    def kernel(pos, vel, mass, neighbor_valid, smoothing_length, reference_density, pressure_coefficient,
               external_force, dt, valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, source in enumerate((pos, vel, mass, neighbor_valid, smoothing_length, reference_density,
                                        pressure_coefficient, external_force, dt, valid)):
            nisa.dma_copy(dst=slots[index], src=source)
        conv.execute_ops(slots, ops)
        outputs = []
        for index in indices:
            out = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            outputs.append(out)
        return tuple(outputs)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       kernel, shapes[:len(fields)], types, output_names=names)


def run(pos, vel, mass, neighbor_valid, smoothing_length, reference_density, pressure_coefficient,
        external_force, dt, valid, *, eos, G=1):
    """Pack the reference array interface and simulate one fused launch per physical batch."""
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype != np.float32:
        raise ValueError('expected float32 pos (env, particle, 3)')
    if eos != 'linear':
        raise ValueError('expected linear equation of state')
    radius = np.asarray(smoothing_length, np.float32)
    if radius.ndim or not np.isfinite(radius) or radius <= 0:
        raise ValueError('h must be a positive finite scalar')
    nenv, size = shape = pos.shape[:2]
    mask = np.asarray(neighbor_valid, bool)
    if (mask.shape != (*shape, size) or np.shape(mass) != shape or np.shape(valid) != shape
            or np.shape(vel) != pos.shape):
        raise ValueError('inconsistent particle or candidate axes')
    data = SimpleNamespace(nenv=nenv, pos=pos, vel=np.asarray(vel), mass=np.asarray(mass), neighbor_valid=mask,
                           smoothing_length=np.broadcast_to(radius, (nenv,)), valid=np.asarray(valid, bool),
                           reference_density=np.broadcast_to(reference_density, shape),
                           pressure_coefficient=np.broadcast_to(pressure_coefficient, shape),
                           external_force=np.broadcast_to(external_force, pos.shape), dt=np.broadcast_to(dt, (nenv,)))
    pairs = nenv, size * (size - 1) // 2
    shapes = dict(neighbor_valid=mask.shape, density=shape, pressure=shape, pair=(*pairs, 2), pair_valid=pairs,
                  grad_i=(*pairs, 3), pair_force=(*pairs, 2, 3), force=pos.shape, count=shape, total_force=pos.shape,
                  pos=pos.shape, vel=pos.shape, bad_mass=shape)
    types = dict(neighbor_valid=bool, pair_valid=bool, bad_mass=bool, count=np.int32, pair=np.int32)
    result = {name: np.empty(dims, types.get(name, np.float32)) for name, dims in shapes.items()}
    if size and nenv:
        leaf = build(size, G)
        width = 128 * G
        for batch, args in enumerate(leaf.batches(data)):
            for name, tile in zip(leaf.output_names, leaf.simulate_batch(*args), strict=True):
                chunk = result[name][batch * width:(batch + 1) * width]
                chunk[:] = tile.reshape(width, *chunk.shape[1:])[:len(chunk)]
    return result
