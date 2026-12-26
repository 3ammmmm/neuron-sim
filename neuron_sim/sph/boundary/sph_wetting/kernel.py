"""Resident Poly6 contact-line geometry and per-wall Young reactions."""

from math import pi
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import CAPACITY, CapacityError, Context, Kernel, execute_ops, gather_static
from neuron_sim.primitives.vector_math.kernel import _release, _scale, emit_cross, emit_dot3
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.primitives.prim_trig import emit_sincos
from neuron_sim.types import Binding

BINDING = Binding('sph_wetting', (
    'pos', 'mass', 'density', 'valid', 'material', 'neighbor_id', 'neighbor_valid', 'boundary_pos',
    'boundary_volume', 'boundary_valid', 'wall_id', 'pair', 'pair_valid', 'smoothing_length',
    'surface_tension', 'contact_angle', 'gradient_threshold'), (
    'gradient', 'normal', 'wall_normal', 'contact', 'line', 'tangent', 'target_normal', 'contact_force',
    'force', 'reaction'))


def _exact(cx, value):
    return cx.binary('recip_exact', value)


def _clean(cx, pos, valid, *positive):
    magnitude = cx.binary('abs', pos)
    finite = cx.binary('lt', magnitude, float('inf'))
    mask = cx.temp(pos.shape[0], 1)
    cx.issue('min_cols', mask, finite)
    _release(cx, magnitude, finite)
    flags = cx.binary('copy', valid)
    cx.issue('mul', mask, mask, flags)
    cx.release(flags)
    for field in positive:
        good = cx.binary('lt', field, float('inf'))
        cx.issue('mul', mask, mask, good)
        zero = cx.binary('fill', field, 0.)
        cx.issue('greater', good, field, zero)
        cx.issue('mul', mask, mask, good)
        _release(cx, zero, good)
    clean = cx.binary('fill', pos, 0.)
    for axis in range(3):
        cx.issue('copy_if', clean.cols(axis), pos.cols(axis), mask)
    return clean, mask


def _lookup(cx, ids, *tables):
    """Gather dynamic rows by environment-local one-hot selection."""
    rows = ids.shape[0]
    outputs = []
    for table in tables:
        out = cx.temp(rows, table.shape[1])
        cx.issue('fill', out, out, 0.)
        outputs.append(out)
    ones = cx.binary('fill', ids, 1.)
    for index in range(tables[0].shape[0]):
        match = cx.binary('ge', ids, index)
        upper = cx.binary('le', ids, index)
        cx.issue('mul', match, match, upper)
        cx.release(upper)
        for table, out in zip(tables, outputs, strict=True):
            for col in range(table.shape[1]):
                term = cx.binary('mul_rows', ones, table.rows(index, 1).cols(col))
                cx.issue('copy_if', out.cols(col), term, match)
                cx.release(term)
        cx.release(match)
    cx.release(ones)
    return outputs


def _poly6(cx, center, other, weight, active, flags, radius2, inverse, peak):
    delta = cx.binary('sub', other, center)
    squared = emit_dot3(cx, delta, delta)
    limit = gather_static(cx, radius2, [0] * center.shape[0])
    inside = cx.binary('greater', limit, squared)
    cx.release(limit)
    cx.issue('mul', inside, inside, active)
    enabled = cx.binary('copy', flags)
    cx.issue('mul', inside, inside, enabled)
    cx.release(enabled)
    cx.issue('mul_rows', squared, squared, inverse)
    radial = cx.binary('fill', squared, 1.)
    cx.issue('sub', radial, radial, squared)
    cx.release(squared)
    factor = cx.binary('mul_rows', weight, peak)
    cx.issue('mul', factor, factor, radial)
    cx.issue('mul', factor, factor, radial)
    cx.release(radial)
    term = _scale(cx, factor, delta)
    cx.issue('fill', delta, delta, 0.)
    for axis in range(3):
        cx.issue('copy_if', delta.cols(axis), term.cols(axis), inside)
    _release(cx, term, factor, inside)
    return delta


def _gradients(cx, walls):
    fields = cx.fields
    radius = fields['smoothing_length']
    radius2 = cx.binary('mul', radius)
    inverse = emit_recip(cx, radius2, seed=_exact, steps=0)
    power = cx.binary('mul', radius2)
    cx.issue('mul', power, power, radius)
    coefficient = cx.binary('fill', power, 945 / (32 * pi))
    peak = emit_div(cx, coefficient, power, seed=_exact, steps=0)
    _release(cx, power, coefficient)
    pos, active = _clean(cx, fields['pos'], fields['valid'], fields['mass'], fields['density'])
    mass = cx.select(active, fields['mass'], 0.)
    density = cx.select(active, fields['density'], 1.)
    volume = emit_div(cx, mass, density, seed=_exact, steps=0)
    _release(cx, mass, density)
    gradient = cx.binary('fill', pos, 0.)
    for slot in range(fields['neighbor_id'].shape[1]):
        other, weight = _lookup(cx, fields['neighbor_id'].cols(slot), pos, volume)
        term = _poly6(cx, pos, other, weight, active, fields['neighbor_valid'].cols(slot), radius2, inverse, peak)
        cx.issue('add', gradient, gradient, term)
        _release(cx, other, weight, term)

    boundary, enabled = _clean(cx, fields['boundary_pos'], fields['boundary_valid'], fields['boundary_volume'])
    size = cx.select(enabled, fields['boundary_volume'], 0.)
    owner = cx.binary('copy', fields['wall_id'])
    pairs = fields['pair']
    center, live = _lookup(cx, pairs.cols(0), pos, active)
    sample, weight, wall = _lookup(cx, pairs.cols(1), boundary, size, owner)
    _release(cx, pos, active, boundary, enabled, size, owner)
    terms = _poly6(cx, center, sample, weight, live, fields['pair_valid'], radius2, inverse, peak)
    _release(cx, center, sample, weight, live, radius2, inverse, peak)
    key = cx.binary('copy', pairs.cols(0))
    cx.issue('scale', key, key, walls)
    cx.issue('add', key, key, wall)
    cx.release(wall)
    rows = gradient.shape[0] * walls
    ordinal = cx.temp(rows, 1)
    for index in range(rows):
        cx.issue('fill', ordinal.rows(index, 1), ordinal.rows(index, 1), index)
    solid = cx.temp(rows, 3)
    cx.issue('fill', solid, solid, 0.)
    ones = cx.binary('fill', ordinal, 1.)
    for slot in range(pairs.shape[0]):
        distance = cx.binary('mul_rows', ones, key.rows(slot, 1))
        cx.issue('sub', distance, distance, ordinal)
        magnitude = cx.binary('abs', distance)
        match = cx.binary('lt', magnitude, .5)
        _release(cx, distance, magnitude)
        for axis in range(3):
            term = cx.binary('mul_rows', match, terms.rows(slot, 1).cols(axis))
            cx.issue('add', solid.cols(axis), solid.cols(axis), term)
            cx.release(term)
        cx.release(match)
    _release(cx, ordinal, ones, key, terms)
    return gradient, solid, volume


def _unit(cx, vector, cutoff, outward=False):
    squared = emit_dot3(cx, vector, vector)
    zero = cx.binary('fill', squared, 0.)
    positive = cx.binary('greater', squared, zero)
    cx.release(zero)
    safe = cx.select(positive, squared, 1.)
    inverse = emit_rsqrt(cx, safe)
    length = cx.binary('mul', squared, inverse)
    mask = cx.binary('greater', length, cutoff)
    cx.issue('mul', mask, mask, positive)
    factor = cx.select(mask, inverse, 0.)
    if outward:
        cx.issue('neg', factor, factor)
    direction = _scale(cx, factor, vector)
    _release(cx, squared, safe, positive, inverse, factor)
    return direction, length, mask


def emit(cx, model=None, constants=None):
    """Emit all ten outputs in binding order, with particle-major wall rows."""
    fields = cx.fields
    angles = fields['contact_angle']
    walls, materials = angles.shape
    gradient, solid, volume = _gradients(cx, walls)
    count = gradient.shape[0]
    centers = [index for index in range(count) for _ in range(walls)]
    threshold = gather_static(cx, fields['gradient_threshold'], [0] * count)
    normal, strength, valid = _unit(cx, gradient, threshold, True)
    cutoff = gather_static(cx, threshold, centers)
    wall_normal, wall_strength, enabled = _unit(cx, solid, cutoff, True)
    _release(cx, threshold, valid, cutoff, enabled, solid)
    fluid = gather_static(cx, normal, centers)
    cross = emit_cross(cx, wall_normal, fluid)
    limit = cx.binary('fill', wall_strength, 2.**-19)
    line, sine, contact = _unit(cx, cross, limit)
    actual = emit_dot3(cx, fluid, wall_normal)
    _release(cx, cross, limit, fluid)
    tangent = emit_cross(cx, line, wall_normal)
    angle = cx.temp(count * walls, 1)
    cx.issue('fill', angle, angle, 0.)
    for material in range(materials):
        lower = cx.binary('ge', fields['material'], material)
        upper = cx.binary('le', fields['material'], material)
        cx.issue('mul', lower, lower, upper)
        match = gather_static(cx, lower, centers)
        values = gather_static(cx, angles.cols(material), list(range(walls)) * count)
        cx.issue('copy_if', angle, values, match)
        _release(cx, lower, upper, match, values)
    sin_theta, cos_theta = emit_sincos(cx, angle)
    cx.release(angle)
    cx.issue('mul', cos_theta, cos_theta, contact)
    target = _scale(cx, cos_theta, wall_normal)
    along = _scale(cx, sin_theta, tangent)
    cx.issue('add', target, target, along)
    _release(cx, along, sin_theta)
    cx.issue('mul', volume, volume, strength)
    length = gather_static(cx, volume, centers)
    cx.issue('mul', length, length, wall_strength)
    cx.issue('mul', length, length, sine)
    cx.issue('mul_rows', length, length, fields['surface_tension'])
    cx.issue('sub', cos_theta, cos_theta, actual)
    cx.issue('mul', length, length, cos_theta)
    contact_force = _scale(cx, length, tangent)
    _release(cx, volume, strength, length, wall_strength, sine, cos_theta, actual)
    force = cx.binary('fill', gradient, 0.)
    reaction = cx.temp(walls, 3)
    cx.issue('fill', reaction, reaction, 0.)
    for particle in range(count):
        block = contact_force.rows(particle * walls, walls)
        cx.issue('sub', reaction, reaction, block)
        total = force.rows(particle, 1)
        for wall in range(walls):
            cx.issue('add', total, total, block.rows(wall, 1))
    flags = cx.temp(count * walls, 1, nl.int32)
    cx.issue('copy', flags, contact)
    cx.release(contact)
    outputs = gradient, normal, wall_normal, flags, line, tangent, target, contact_force, force, reaction
    cx.fields.update(zip(BINDING.writes, outputs, strict=True))
    return outputs


def build(m=None, G=1, *, count=1, neighbors=1, samples=1, pairs=1, walls=1, materials=1):
    sizes = dict(count=count, neighbors=neighbors, samples=samples, pairs=pairs, walls=walls, materials=materials)
    if any(type(size) is not int or size < 1 for size in sizes.values()):
        raise ValueError('expected positive physical tile dimensions')
    if m is not None:
        return m.cache((__name__, G, *sizes.values()), lambda: build(G=G, **sizes))
    cx = Context(G)
    specs = ((count, 3), (count, 1), (count, 1), (count, 1), (count, 1), (count, neighbors), (count, neighbors),
             (samples, 3), (samples, 1), (samples, 1), (samples, 1), (pairs, 2), (pairs, 1), (1, 1), (1, 1),
             (walls, materials), (1, 1))
    integral = {'valid', 'material', 'neighbor_id', 'neighbor_valid', 'boundary_valid', 'wall_id', 'pair', 'pair_valid'}
    for name, shape in zip(BINDING.reads, specs, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if name in integral else nl.float32)
    indices = tuple(tile.slot for tile in emit(cx))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > CAPACITY:
        raise CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {CAPACITY}')
    cx.instructions['DMA'] = len(specs) + len(indices)

    @nki.jit
    def kernel(pos, mass, density, valid, material, neighbor_id, neighbor_valid, boundary_pos, boundary_volume,
               boundary_valid, wall_id, pair, pair_valid, smoothing_length, surface_tension, contact_angle,
               gradient_threshold):
        inputs = (pos, mass, density, valid, material, neighbor_id, neighbor_valid, boundary_pos, boundary_volume,
                  boundary_valid, wall_id, pair, pair_valid, smoothing_length, surface_tension, contact_angle,
                  gradient_threshold)
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        for idx in range(len(inputs)):
            nisa.dma_copy(dst=slots[idx], src=inputs[idx])
        execute_ops(slots, ops)
        outputs = []
        for idx in indices:
            out = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[idx])
            outputs.append(out)
        return tuple(outputs)

    types = tuple(np.int32 if name in integral else np.float32 for name in BINDING.reads)
    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes, kernel,
                  shapes[:len(specs)], types)


def prepare(pos, mass, density, valid, material, neighbor_id, neighbor_valid, boundary_pos, boundary_volume,
            boundary_valid, wall_id, pair, pair_valid, smoothing_length, surface_tension, contact_angle, *,
            gradient_threshold=0, G=1):
    """Pack array inputs without resolving ownership, masks or geometry on the host."""
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.shape[2] != 3 or pos.dtype != np.float32:
        raise ValueError('expected float32 pos (E,N,3)')
    nenv, count = pos.shape[:2]
    _, _, neighbors = np.shape(neighbor_id)
    _, samples, _ = np.shape(boundary_pos)
    _, pairs, _ = np.shape(pair)
    walls, materials = np.shape(contact_angle)
    inputs = (pos, mass, density, valid, material, neighbor_id, neighbor_valid, boundary_pos, boundary_volume,
              boundary_valid, wall_id, pair, pair_valid, smoothing_length, surface_tension, contact_angle,
              gradient_threshold)
    shapes = ((nenv, count, 3), *((nenv, count),) * 4, *((nenv, count, neighbors),) * 2,
              (nenv, samples, 3), *((nenv, samples),) * 3, (nenv, pairs, 2), (nenv, pairs), (), (),
              (walls, materials), ())
    leaf = build(G=G, count=count, neighbors=max(neighbors, 1), samples=max(samples, 1), pairs=max(pairs, 1),
                 walls=walls, materials=materials)
    data = SimpleNamespace(nenv=nenv)
    for name, value, expected, shape, dtype in zip(leaf.reads, inputs, shapes, leaf.shapes, leaf.dtypes, strict=True):
        if np.shape(value) != expected:
            raise ValueError(f'expected {name} shape {expected}')
        if name in ('valid', 'boundary_valid', 'neighbor_valid', 'pair_valid'):
            dtype = bool
        array = np.asarray(value, dtype=dtype)
        if name in ('smoothing_length', 'surface_tension', 'contact_angle', 'gradient_threshold'):
            if not np.isfinite(array).all() or (array < 0).any() or (name == 'smoothing_length' and array == 0):
                raise ValueError(f'invalid {name}')
            if name == 'contact_angle' and (array > np.float32(pi)).any():
                raise ValueError('expected contact_angle in [0, pi]')
            array = np.broadcast_to(array, (nenv, *array.shape))
        if not array.size and nenv:
            array = np.zeros((nenv, *shape[2:]), dtype)
        setattr(data, name, array)
    return leaf, data


def run(*args, **kwargs):
    """Run the array interface with the NKI simulator."""
    leaf, data = prepare(*args, **kwargs)
    count, walls = data.pos.shape[1], data.contact_angle.shape[1]
    result = {}
    for name in leaf.writes:
        tail = (count, walls, 3)
        if name in ('gradient', 'normal', 'force'):
            tail = (count, 3)
        elif name == 'reaction':
            tail = (walls, 3)
        elif name == 'contact':
            tail = (count, walls)
        result[name] = np.empty((data.nenv, *tail), bool if name == 'contact' else np.float32)
    width = 128 * leaf.G
    for batch, tiles in enumerate(leaf.batches(data)):
        for target, output in zip(result.values(), leaf.simulate_batch(*tiles), strict=True):
            part = target[batch * width:(batch + 1) * width]
            part[:] = output.reshape(width, *target.shape[1:])[:len(part)]
    return result
