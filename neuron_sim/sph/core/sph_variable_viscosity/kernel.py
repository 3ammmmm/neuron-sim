"""Two resident SPH passes over runtime undirected edges."""

from math import pi
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.sph.core import sph_force_accumulate
from neuron_sim.primitives.vector_math.kernel import _join, _release, _scale, emit_dot3, emit_mat_t
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding('sph_variable_viscosity',
                  ('pos', 'vel', 'mass', 'density', 'smoothing_length', 'viscosity', 'shear_slope',
                   'viscosity_min', 'viscosity_max', 'dt', 'valid', 'pair', 'pair_valid'),
                  ('gradient', 'strain_rate', 'shear_rate', 'viscosity', 'pair_force', 'force', 'vel'))
OUTPUTS = (*BINDING.writes, 'active', 'pair_active')


def _inverse(cx, value):
    return emit_recip(cx, value, seed=lambda context, tile: context.binary('recip_exact', tile), steps=0)


def _sqrt(cx, squared):
    zero = cx.binary('fill', squared, 0.)
    positive = cx.binary('greater', squared, zero)
    safe = cx.select(positive, squared, 1.)
    root = emit_rsqrt(cx, safe, seed=lambda context, tile: context.binary('rsqrt_exact', tile), steps=0)
    cx.issue('mul', root, root, squared)
    _release(cx, zero, positive, safe)
    return root


def _route(cx, target, source, indices, ordinal, mask):
    cx.ops.append(('sph_match', mask.ref(), indices.ref(), ordinal.ref()))
    cx.ops.append(('sph_select', target.ref(), source.ref(), mask.ref()))
    cx.instructions['Vector'] += 2


def _gather(cx, pair, particles, ordinal):
    slots = pair.shape[0]
    mask = cx.temp(slots, 1, nl.int32)
    ends = []
    for end in range(2):
        values = cx.temp(slots, particles.shape[1])
        cx.issue('fill', values, values, 0.)
        for index in range(particles.shape[0]):
            _route(cx, values, particles.rows(index, 1), pair.cols(end), ordinal.rows(index, 1), mask)
        ends.append(values)
    cx.release(mask)
    return ends


def _scatter(cx, pair, ordinal, left, right):
    """Preserve slot order, including repeated edges and reversed endpoints."""
    count = ordinal.shape[0]
    total = cx.temp(count, left.shape[1])
    term = cx.temp(*total.shape)
    mask = cx.temp(count, 1, nl.int32)
    cx.issue('fill', total, total, 0.)
    for slot in range(pair.shape[0]):
        cx.issue('fill', term, term, 0.)
        for end, values in enumerate((left, right)):
            _route(cx, term, values.rows(slot, 1), ordinal, pair.rows(slot, 1).cols(end), mask)
        cx.issue('add', total, total, term)
    _release(cx, mask, term)
    return total


def _particles(cx, fields):
    active = cx.binary('copy', fields['valid'])
    for name in ('mass', 'density', 'pos', 'vel'):
        value = fields[name]
        magnitude = cx.binary('abs', value)
        finite = cx.binary('lt', magnitude, float('inf'))
        cx.release(magnitude)
        if value.shape[1] == 3:
            good = cx.temp(*active.shape)
            cx.issue('min_cols', good, finite)
        else:
            zero = cx.binary('fill', value, 0.)
            good = cx.binary('greater', value, zero)
            cx.issue('mul', good, good, finite)
            cx.release(zero)
        cx.issue('mul', active, active, good)
        _release(cx, good, finite)
    mass = cx.select(active, fields['mass'], 1.)
    density = cx.select(active, fields['density'], 1.)
    volume = _inverse(cx, density)
    cx.issue('mul', volume, volume, mass)
    cx.issue('mul', volume, volume, active)
    cx.release(density)
    packed = _join(cx, fields['pos'], fields['vel'], volume, active)
    cx.release(volume)
    for col in range(6):
        clean = cx.select(active, packed.cols(col), 0.)
        cx.issue('copy', packed.cols(col), clean)
        cx.release(clean)
    return packed, active, mass


def _geometry(cx, fields, left, right):
    offset = cx.binary('sub', right.cols(0, 3), left.cols(0, 3))
    squared = emit_dot3(cx, offset, offset)
    distance = _sqrt(cx, squared)
    ones = cx.binary('fill', squared, 1.)
    radius = fields['smoothing_length']
    limit = cx.binary('mul_rows', ones, radius)
    inside = cx.binary('greater', limit, distance)
    for flag in (fields['pair_valid'], left.cols(7), right.cols(7)):
        cx.issue('mul', inside, inside, flag)
    jump = cx.binary('fill', offset, 0.)
    for axis in range(3):
        difference = cx.binary('sub', right.cols(3 + axis), left.cols(3 + axis))
        cx.issue('copy_if', jump.cols(axis), difference, inside)
        cx.release(difference)
    gap = cx.binary('sub', limit, distance)
    _release(cx, limit, distance)
    square = cx.binary('mul', radius)
    fourth = cx.binary('mul', square)
    fifth = cx.binary('mul', fourth, radius)
    sixth = cx.binary('mul', fourth, square)
    inverse = _inverse(cx, square)
    cx.issue('mul_rows', squared, squared, inverse)
    radial = cx.binary('sub', ones, squared)
    _release(cx, inverse, squared, ones, square, fourth)
    scale = _inverse(cx, fifth)
    cx.issue('scale', scale, scale, 945 / (32 * pi))
    factor = cx.binary('mul_rows', radial, scale)
    cx.issue('mul', factor, factor, radial)
    derivative = _scale(cx, factor, offset)
    _release(cx, scale, fifth, offset, factor, radial)
    laplace = _inverse(cx, sixth)
    cx.issue('scale', laplace, laplace, 45 / pi)
    cx.issue('mul_rows', gap, gap, laplace)
    weight = cx.select(inside, gap, 0.)
    _release(cx, laplace, sixth, gap)
    outer = cx.temp(jump.shape[0], 9)
    for row in range(3):
        for col in range(3):
            product = cx.binary('mul', jump.cols(row), derivative.cols(col))
            target = outer.cols(3 * row + col)
            cx.issue('fill', target, target, 0.)
            cx.issue('copy_if', target, product, inside)
            cx.release(product)
    cx.release(derivative)
    return inside, outer, jump, weight


def _material(cx, fields, gradient, active):
    strain = emit_mat_t(cx, gradient)
    cx.issue('add', strain, strain, gradient)
    cx.issue('scale', strain, strain, 0.5)
    rows = [emit_dot3(cx, strain.cols(start, 3), strain.cols(start, 3)) for start in (0, 3, 6)]
    squared = cx.binary('add', rows[0], rows[1])
    cx.issue('add', squared, squared, rows[2])
    cx.issue('scale', squared, squared, 2.)
    shear = _sqrt(cx, squared)
    _release(cx, squared, *rows)
    raw = cx.binary('mul', fields['shear_slope'], shear)
    cx.issue('add', raw, raw, fields['viscosity'])
    lower, upper = fields['viscosity_min'], fields['viscosity_max']
    below = cx.binary('greater', lower, raw)
    above = cx.binary('greater', raw, upper)
    cx.issue('copy_if', raw, lower, below)
    cx.issue('copy_if', raw, upper, above)
    viscosity = cx.select(active, raw, 0.)
    _release(cx, below, above, raw)
    return strain, shear, viscosity


def emit(cx, model=None, constants=()):
    fields = cx.fields
    pair = fields['pair']
    packed, active, mass = _particles(cx, fields)
    ordinal = cx.temp(mass.shape[0], 1, nl.int32)
    for index in range(mass.shape[0]):
        row = ordinal.rows(index, 1)
        cx.issue('fill', row, row, index)
    left, right = _gather(cx, pair, packed, ordinal)
    cx.release(packed)
    inside, outer, jump, weight = _geometry(cx, fields, left, right)
    first = _scale(cx, right.cols(6), outer)
    second = _scale(cx, left.cols(6), outer)
    gradient = _scatter(cx, pair, ordinal, first, second)
    _release(cx, first, second, outer)
    strain, shear, viscosity = _material(cx, fields, gradient, active)
    start, end = _gather(cx, pair, viscosity, ordinal)
    drag = cx.binary('add', start, end)
    cx.issue('scale', drag, drag, 0.5)
    volumes = cx.binary('mul', left.cols(6), right.cols(6))
    cx.issue('mul', drag, drag, volumes)
    cx.issue('mul', drag, drag, weight)
    _release(cx, left, right, volumes, start, end, weight)
    enabled = cx.select(inside, drag, 0.)
    positive = _scale(cx, enabled, jump)
    negative = cx.binary('neg', positive)
    pair_force = _join(cx, positive, negative)
    force = _scatter(cx, pair, ordinal, positive, negative)
    _release(cx, ordinal, positive, negative, jump, drag, enabled)
    inverse = _inverse(cx, mass)
    delta = _scale(cx, inverse, force)
    _release(cx, inverse, mass)
    updated = cx.binary('copy', fields['vel'])
    for axis in range(3):
        change = cx.binary('mul_rows', delta.cols(axis), fields['dt'])
        value = cx.binary('add', change, fields['vel'].cols(axis))
        nonzero = cx.binary('abs', change)
        zero = cx.binary('fill', change, 0.)
        cx.issue('greater', nonzero, nonzero, zero)
        cx.issue('copy_if', updated.cols(axis), value, nonzero)
        _release(cx, change, value, nonzero, zero)
    cx.release(delta)
    masks = []
    for flag in (active, inside):
        bits = cx.temp(*flag.shape, nl.int32)
        cx.issue('copy', bits, flag)
        cx.release(flag)
        masks.append(bits)
    return gradient, strain, shear, viscosity, pair_force, force, updated, *masks


def build(m=None, G=1, *, nparticle=2, nslot=1):
    if any(type(size) is not int or size < 1 for size in (nparticle, nslot)):
        raise ValueError('expected positive particle and slot capacities')
    if m is not None:
        return m.cache((__name__, G, nparticle, nslot), lambda: build(G=G, nparticle=nparticle, nslot=nslot))
    cx = _conv.Context(G)
    for name in BINDING.reads:
        rows = nslot if name in ('pair', 'pair_valid') else nparticle
        if name in ('smoothing_length', 'dt'):
            rows = 1
        width = 3 if name in ('pos', 'vel') else 2 if name == 'pair' else 1
        dtype = nl.int32 if name in ('valid', 'pair', 'pair_valid') else nl.float32
        cx.fields[name] = cx.temp(rows, width, dtype)
    outputs = tuple(tile.slot for tile in emit(cx))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(pos, vel, mass, density, smoothing_length, viscosity, shear_slope, viscosity_min, viscosity_max,
               dt, valid, pair, pair_valid):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        sources = (pos, vel, mass, density, smoothing_length, viscosity, shear_slope, viscosity_min, viscosity_max,
                   dt, valid, pair, pair_valid)
        for idx, source in enumerate(sources):
            nisa.dma_copy(dst=slots[idx], src=source)
        sph_force_accumulate.execute_ops(slots, ops)
        results = []
        for idx in outputs:
            result = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[idx])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(BINDING.reads)], (np.float32,) * 10 + (np.int32,) * 3,
                        output_names=OUTPUTS)


def _pack(pos, vel, mass, density, smoothing_length, viscosity, shear_slope, viscosity_min, viscosity_max,
          dt, valid, pair, pair_valid):
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.shape[2] != 3 or pos.dtype != np.float32:
        raise ValueError('expected float32 pos (env, particle, 3)')
    nenv, count = pos.shape[:2]
    vel, mass, density = (np.asarray(value, np.float32) for value in (vel, mass, density))
    valid = np.asarray(valid, bool)
    if vel.shape != pos.shape or not mass.shape == density.shape == valid.shape == pos.shape[:2]:
        raise ValueError('inconsistent particle fields')
    radius, step = np.asarray(smoothing_length, np.float32), np.asarray(dt, np.float32)
    if radius.ndim or not np.isfinite(radius) or radius <= 0:
        raise ValueError('expected positive finite smoothing_length')
    if step.shape not in ((), (nenv,)) or not np.isfinite(step).all() or np.any(step < 0):
        raise ValueError('expected nonnegative finite dt scalar or (env,)')
    pair, flags = np.asarray(pair), np.asarray(pair_valid, bool)
    if flags.ndim != 2 or len(flags) != nenv or pair.shape != (*flags.shape, 2) or pair.dtype.kind not in 'iu':
        raise ValueError('invalid pair or pair_valid')
    ends = pair[flags]
    if np.any(ends < 0) or np.any(ends >= count) or np.any(ends[:, 0] == ends[:, 1]):
        raise ValueError('active pairs require distinct in-range particle IDs')
    checked = valid & np.isfinite(mass) & (mass > 0) & np.isfinite(density) & (density > 0)
    checked &= np.isfinite(pos).all(-1) & np.isfinite(vel).all(-1)
    materials = {}
    for name, value in zip(BINDING.reads[5:9], (viscosity, shear_slope, viscosity_min, viscosity_max), strict=True):
        field = np.asarray(value, np.float32)
        if field.shape not in ((), mass.shape) or not np.isfinite(field[checked] if field.ndim else field).all():
            raise ValueError('expected finite scalar or per-particle material')
        materials[name] = np.broadcast_to(field, mass.shape)
    base, _, lower, upper = (field[checked] for field in materials.values())
    if np.any(base < 0) or np.any(lower < 0) or np.any(upper < lower):
        raise ValueError('invalid viscosity or bounds')
    slots = flags.shape[1]
    if not slots:
        pair, flags = np.zeros((nenv, 1, 2), np.int32), np.zeros((nenv, 1), bool)
    data = SimpleNamespace(nenv=nenv, pos=pos, vel=vel, mass=mass, density=density, valid=valid,
                           smoothing_length=np.broadcast_to(radius, (nenv,)), dt=np.broadcast_to(step, (nenv,)),
                           pair=pair, pair_valid=flags, **materials)
    if not count:
        for name in ('pos', 'vel', 'mass', 'density', 'valid', *materials):
            value = getattr(data, name)
            setattr(data, name, np.zeros((nenv, 1, *value.shape[2:]), value.dtype))
    return data, count, slots


def run(pos, vel, mass, density, smoothing_length, viscosity, shear_slope, viscosity_min, viscosity_max,
        dt, valid, pair, pair_valid, *, G=1):
    """Simulate variable-viscosity arrays with one disabled physical row for each empty axis."""
    data, count, slots = _pack(pos, vel, mass, density, smoothing_length, viscosity, shear_slope,
                               viscosity_min, viscosity_max, dt, valid, pair, pair_valid)
    leaf = build(G=G, nparticle=max(count, 1), nslot=max(slots, 1))
    tails = ((count, 3, 3), (count, 3, 3), (count,), (count,), (slots, 2, 3), (count, 3), (count, 3))
    result = {name: np.empty((data.nenv, *tail), np.float32)
              for name, tail in zip(BINDING.writes, tails, strict=True)}
    width = 128 * G
    for batch, args in enumerate(leaf.batches(data)):
        values = leaf.simulate_batch(*args)
        for target, value in zip(result.values(), values[:len(result)], strict=True):
            chunk = target[batch * width:(batch + 1) * width]
            chunk[:] = value.reshape(width, -1, *target.shape[2:])[:len(chunk), :target.shape[1]]
    return result
