"""Runtime SPH compression, pair work and per-particle specific heating."""

from math import pi
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import _join, _release, _scale, emit_dot3
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.sph.core.sph_force_accumulate import execute_ops
from neuron_sim.types import Binding

BINDING = Binding('sph_compression_loss',
                  ('pos', 'vel', 'mass', 'density', 'smoothing_length', 'sound_speed', 'valid', 'pair',
                   'pair_valid', 'alpha', 'beta'),
                  ('approach_speed', 'viscosity', 'pair_force', 'pair_power', 'force', 'acceleration',
                   'internal_energy_rate'))


def _reciprocal(cx, value):
    return cx.binary('recip_exact', value)


def _divide(cx, numerator, denominator):
    """Guarded division with the correctly rounded reciprocal.

    On the chip the table seed plus one float32 Newton step of ``emit_recip`` is up to two ulp from 1/d and one
    ulp low for powers of two (measured on trn2); through u, Pi and 1 - r**2/h**2 that put one pair power of a
    2,048-environment batch at 1.38 times the test bound. The vector engine's reciprocal is the correctly rounded
    float32 1/d on the chip (0 ulp on 2,048 values), and in the simulator both give the same reciprocal.
    """
    return emit_div(cx, numerator, denominator, seed=_reciprocal, steps=0)


def _transfer(cx, dst, src, ids, target, mask):
    cx.ops.append(('sph_match', mask.ref(), ids.ref(), target.ref()))
    cx.ops.append(('sph_select', dst.ref(), src.ref(), mask.ref()))
    cx.instructions['Vector'] += 2


def _particles(cx):
    fields = cx.fields
    values = _join(cx, *(fields[name] for name in ('pos', 'vel', 'mass', 'density', 'sound_speed')))
    exponent = cx.binary('mask_bits', values, 0x7f800000)
    cx.issue('lt', exponent, exponent, float('inf'))
    usable = cx.temp(values.shape[0], 1)
    cx.issue('min_cols', usable, exponent)
    cx.release(exponent)
    cx.issue('mul', usable, usable, fields['valid'])
    zero = cx.binary('fill', usable, 0.)
    for column in (6, 7, 8):
        positive = cx.binary('greater', values.cols(column), zero)
        cx.issue('mul', usable, usable, positive)
        cx.release(positive)
    cx.release(zero)
    clean = cx.binary('fill', values, 0.)
    for column in range(9):
        cx.issue('copy_if', clean.cols(column), values.cols(column), usable)
    cx.release(values)
    return clean, usable


def _pairs(cx, left, right):
    fields = cx.fields
    radius = fields['smoothing_length']
    radius2 = cx.binary('mul', radius)
    delta = cx.binary('sub', left.cols(0, 3), right.cols(0, 3))
    relative = cx.binary('sub', left.cols(3, 3), right.cols(3, 3))
    closing = emit_dot3(cx, delta, relative)
    cx.issue('neg', closing, closing)
    cx.release(relative)
    squared = emit_dot3(cx, delta, delta)
    ones = cx.binary('fill', squared, 1.)
    limit = cx.binary('mul_rows', ones, radius2)
    active = cx.binary('greater', limit, squared)
    zero = cx.binary('fill', squared, 0.)
    for value in (squared, closing, left.cols(6), right.cols(6), fields['pair_valid']):
        positive = cx.binary('greater', value, zero)
        cx.issue('mul', active, active, positive)
        cx.release(positive)
    cx.release(zero)
    distance2 = cx.select(active, squared, 1.)
    inverse = emit_rsqrt(cx, distance2)
    masked_closing = cx.select(active, closing, 0.)
    cx.issue('mul', fields['approach_speed'], masked_closing, inverse)
    _release(cx, inverse, distance2, closing)

    numerator = cx.binary('mul_rows', masked_closing, radius)
    denominator = cx.binary('scale', limit, .01)
    cx.issue('add', denominator, denominator, squared)
    compression = _divide(cx, numerator, denominator)
    _release(cx, numerator, denominator)
    linear = cx.binary('add', left.cols(8), right.cols(8))
    cx.issue('scale', linear, linear, .5)
    cx.issue('mul_rows', linear, linear, fields['alpha'])
    quadratic = cx.binary('mul_rows', compression, fields['beta'])
    cx.issue('add', linear, linear, quadratic)
    cx.issue('mul', linear, linear, compression)
    _release(cx, compression, quadratic)
    density = cx.binary('add', left.cols(7), right.cols(7))
    cx.issue('scale', density, density, .5)
    safe = cx.select(active, density, 1.)
    stress = _divide(cx, linear, safe)
    _release(cx, density, safe, linear)
    viscosity = fields['viscosity']
    cx.issue('fill', viscosity, viscosity, 0.)
    cx.issue('copy_if', viscosity, stress, active)
    cx.release(stress)

    radial = _divide(cx, squared, limit)
    cx.issue('sub', radial, ones, radial)
    cx.issue('mul', radial, radial)
    _release(cx, squared, limit, ones)
    radius5 = cx.binary('mul', radius2)
    cx.issue('mul', radius5, radius5, radius)
    coefficient = cx.binary('fill', radius, 945 / (32 * pi))
    slope = _divide(cx, coefficient, radius5)
    cx.issue('mul_rows', radial, radial, slope)
    _release(cx, radius2, radius5, coefficient, slope)
    scale = cx.binary('mul', left.cols(6), right.cols(6))
    cx.issue('mul', scale, scale, viscosity)
    cx.issue('mul', scale, scale, radial)
    force = _scale(cx, scale, delta)
    pair_force = fields['pair_force']
    cx.issue('fill', pair_force, pair_force, 0.)
    opposite = cx.binary('neg', force)
    for end, vector in enumerate((force, opposite)):
        for axis in range(3):
            cx.issue('copy_if', pair_force.cols(3 * end + axis), vector.cols(axis), active)
    cx.issue('mul', scale, scale, masked_closing)
    power = fields['pair_power']
    cx.issue('fill', power, power, 0.)
    cx.issue('copy_if', power, scale, active)
    _release(cx, active, masked_closing, radial, scale, delta, force, opposite)


def emit(cx, model, constants):
    fields = cx.fields
    pair = fields['pair']
    particles, slots = fields['mass'].shape[0], pair.shape[0]
    nodes, usable = _particles(cx)
    ordinal = cx.temp(particles, 1, nl.int32)
    mask = cx.temp(slots, 1, nl.int32)
    ends = [cx.temp(slots, 9) for _ in range(2)]
    for end in ends:
        cx.issue('fill', end, end, 0.)
    for index in range(particles):
        target = ordinal.rows(index, 1)
        cx.issue('fill', target, target, index)
        for side, end in enumerate(ends):
            _transfer(cx, end, nodes.rows(index, 1), pair.cols(side), target, mask)
    _release(cx, nodes, mask)
    _pairs(cx, *ends)
    _release(cx, *ends)

    half = cx.binary('scale', fields['pair_power'], .5)
    terms = [_join(cx, fields['pair_force'].cols(side * 3, 3), half) for side in range(2)]
    cx.release(half)
    total = cx.temp(particles, 4)
    term = cx.temp(particles, 4)
    owner = cx.temp(particles, 1, nl.int32)
    cx.issue('fill', total, total, 0.)
    for slot in range(slots):
        for side, source in enumerate(terms):
            cx.issue('fill', term, term, 0.)
            _transfer(cx, term, source.rows(slot, 1), ordinal, pair.rows(slot, 1).cols(side), owner)
            cx.issue('add', total, total, term)
    _release(cx, ordinal, owner, term, *terms)
    mass = cx.select(usable, fields['mass'], 1.)
    inverse = emit_recip(cx, mass)
    cx.issue('copy', fields['force'], total.cols(0, 3))
    for axis in range(3):
        cx.issue('mul', fields['acceleration'].cols(axis), total.cols(axis), inverse)
    cx.issue('mul', fields['internal_energy_rate'], total.cols(3), inverse)
    _release(cx, total, mass, inverse, usable)


def build(m=None, G=1, *, nparticle=None, nslot=None):
    """Specialize capacities only; all physical inputs can change between launches."""
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G, nparticle=m.nparticle, nslot=m.nslot))
    if any(type(size) is not int or size < 1 for size in (nparticle, nslot)):
        raise ValueError('expected positive particle and slot capacities')
    cx = _conv.Context(G)
    for name in (*BINDING.reads, *BINDING.writes):
        rows = nparticle
        if name in ('pair', 'pair_valid', 'approach_speed', 'viscosity', 'pair_force', 'pair_power'):
            rows = nslot
        elif name in ('smoothing_length', 'alpha', 'beta'):
            rows = 1
        width = dict(pos=3, vel=3, pair=2, pair_force=6, force=3, acceleration=3).get(name, 1)
        dtype = nl.int32 if name in ('valid', 'pair', 'pair_valid') else nl.float32
        cx.fields[name] = cx.temp(rows, width, dtype)
    emit(cx, m, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    count = len(BINDING.reads)
    cx.instructions['DMA'] = count + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')

    @nki.jit
    def kernel(pos, vel, mass, density, smoothing_length, sound_speed, valid, pair, pair_valid, alpha, beta):
        tiles = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        inputs = (pos, vel, mass, density, smoothing_length, sound_speed, valid, pair, pair_valid, alpha, beta)
        for idx, source in enumerate(inputs):
            nisa.dma_copy(dst=tiles[idx], src=source)
        execute_ops(tiles, ops)
        result = []
        for idx in outputs:
            out = nl.ndarray(shapes[idx], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=tiles[idx])
            result.append(out)
        return tuple(result)

    types = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:count])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:count], types)


def sph_compression_loss(pos, vel, mass, density, smoothing_length, sound_speed, valid, pair, pair_valid,
                         *, alpha=1., beta=2., G=1):
    """Simulate the float32 array API, padding a zero-capacity neighborhood to one disabled slot."""
    pos = np.asarray(pos)
    if pos.dtype != np.float32 or pos.ndim != 3 or pos.shape[2] != 3:
        raise ValueError('expected float32 pos (env, particle, 3)')
    nenv, particles = pos.shape[:2]
    data = SimpleNamespace(nenv=nenv, pos=pos, vel=np.asarray(vel), mass=np.asarray(mass), density=np.asarray(density),
                           valid=np.asarray(valid, bool), sound_speed=np.broadcast_to(sound_speed, pos.shape[:2]),
                           pair=np.asarray(pair), pair_valid=np.asarray(pair_valid, bool))
    if data.vel.shape != pos.shape or not data.mass.shape == data.density.shape == data.valid.shape == pos.shape[:2]:
        raise ValueError('particle fields must match pos')
    for name, value in [('smoothing_length', smoothing_length), ('alpha', alpha), ('beta', beta)]:
        scalar = np.asarray(value, np.float32)
        if scalar.ndim or not np.isfinite(scalar) or scalar < 0 or (name == 'smoothing_length' and scalar == 0):
            raise ValueError(f'invalid {name}')
        setattr(data, name, np.broadcast_to(scalar, (nenv,)))
    if (data.pair_valid.ndim != 2 or len(data.pair_valid) != nenv or data.pair.dtype.kind not in 'iu'
            or data.pair.shape != (*data.pair_valid.shape, 2)):
        raise ValueError('invalid pair arrays')
    for first, second in data.pair[data.pair_valid]:
        if not (0 <= first < particles and 0 <= second < particles and first != second):
            raise ValueError('enabled pairs require distinct local particle IDs')
    slots = data.pair.shape[1]
    if not slots:
        data.pair = np.zeros((nenv, 1, 2), np.int32)
        data.pair_valid = np.zeros((nenv, 1), bool)
    scalar_shape = (nenv, slots)
    shapes = (scalar_shape, scalar_shape, (*scalar_shape, 2, 3), scalar_shape, pos.shape, pos.shape, pos.shape[:2])
    result = {name: np.zeros(shape, np.float32) for name, shape in zip(BINDING.writes, shapes, strict=True)}
    if particles and nenv:
        leaf = build(G=G, nparticle=particles, nslot=max(slots, 1))
        width = 128 * G
        for batch, args in enumerate(leaf.batches(data)):
            for target, output in zip(result.values(), leaf.simulate_batch(*args), strict=True):
                chunk = target[batch * width:(batch + 1) * width]
                if chunk.size:
                    chunk[:] = output.reshape(width, *target.shape[1:])[:len(chunk)]
    return result
