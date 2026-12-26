"""Runtime two-phase Poly6 gradients, interfacial stress and particle motion."""

from math import pi
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import emit_dot3
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.sph.core.sph_force_accumulate import execute_ops
from neuron_sim.types import Binding

BINDING = Binding('sph_thermocapillary',
                  ('pos', 'vel', 'mass', 'density', 'material', 'temperature', 'smoothing_length',
                   'tension_slope', 'dt', 'valid', 'pair', 'pair_valid', 'gradient_threshold'),
                  ('gradient', 'normal', 'interface', 'temperature_gradient', 'tangent', 'traction',
                   'pair_force', 'force', 'pos', 'vel'))


def _inverse(cx, source):
    return emit_recip(cx, source, seed=lambda ctx, value: ctx.binary('recip_exact', value), steps=0)


def _length_and_inverse(cx, vector):
    square = emit_dot3(cx, vector, vector)
    positive = cx.binary('greater', square, cx.binary('fill', square, 0.))
    safe = cx.select(positive, square, 1.)
    inverse = emit_rsqrt(cx, safe, seed=lambda ctx, value: ctx.binary('rsqrt_exact', value), steps=0)
    return cx.binary('mul', square, inverse), inverse


def _scale(cx, vector, scalar):
    result = cx.temp(*vector.shape)
    for axis in range(3):
        cx.issue('mul', result.cols(axis), vector.cols(axis), scalar)
    return result


def _pack(cx, *fields):
    packed = cx.temp(fields[0].shape[0], sum(field.shape[1] for field in fields))
    start = 0
    for field in fields:
        cx.issue('copy', packed.cols(start, field.shape[1]), field)
        start += field.shape[1]
    return packed


def _route(cx, dest, source, ids, target, owner):
    cx.ops.append(('sph_match', owner.ref(), ids.ref(), target.ref()))
    cx.ops.append(('sph_select', dest.ref(), source.ref(), owner.ref()))
    cx.instructions['Vector'] += 2


def _gather(cx, ordinal, pair, records):
    owner = cx.temp(pair.shape[0], 1, nl.int32)
    ends = []
    for end in range(2):
        result = cx.temp(pair.shape[0], records.shape[1])
        cx.issue('fill', result, result, 0.)
        for particle in range(records.shape[0]):
            _route(cx, result, records.rows(particle, 1), pair.cols(end), ordinal.rows(particle, 1), owner)
        ends.append(result)
    cx.release(owner)
    return ends


def _scatter(cx, ordinal, pair, ends):
    owner = cx.temp(ordinal.shape[0], 1, nl.int32)
    result = cx.temp(ordinal.shape[0], ends[0].shape[1])
    term = cx.temp(*result.shape)
    cx.issue('fill', result, result, 0.)
    for slot in range(pair.shape[0]):
        for end, source in enumerate(ends):
            cx.issue('fill', term, term, 0.)
            _route(cx, term, source.rows(slot, 1), ordinal, pair.rows(slot, 1).cols(end), owner)
            cx.issue('add', result, result, term)
    cx.release(owner)
    cx.release(term)
    return result


def _finite(cx, field):
    bound = float(np.finfo(np.float32).max)
    lower = cx.binary('ge', field, -bound)
    upper = cx.binary('le', field, bound)
    cx.issue('mul', lower, lower, upper)
    cx.release(upper)
    if field.shape[1] == 1:
        return lower
    result = cx.temp(field.shape[0], 1)
    cx.issue('min_cols', result, lower)
    cx.release(lower)
    return result


def _poly6(cx, delta, radius, enabled):
    distance2 = emit_dot3(cx, delta, delta)
    radius2 = cx.binary('mul', radius)
    radius5 = cx.binary('mul', cx.binary('mul', radius2), radius)
    scale = cx.binary('scale', _inverse(cx, radius5), 945 / (32 * pi))
    ones = cx.binary('fill', distance2, 1.)
    limit = cx.binary('mul_rows', ones, radius2)
    inside = cx.binary('greater', limit, distance2)
    positive = cx.binary('greater', distance2, cx.binary('fill', distance2, 0.))
    cx.issue('mul', inside, inside, positive)
    cx.issue('mul', inside, inside, enabled)
    radial = cx.binary('sub', ones, cx.binary('mul_rows', distance2, _inverse(cx, radius2)))
    factor = cx.binary('mul_rows', radial, scale)
    cx.issue('mul', factor, factor, radial)
    return _scale(cx, delta, cx.select(inside, factor, 0.))


def emit(cx, pos, vel, mass, density, material, temperature, smoothing_length, tension_slope,
         dt, valid, pair, pair_valid, gradient_threshold):
    count = mass.shape[0]
    ordinal = cx.temp(count, 1, nl.int32)
    for particle in range(count):
        row = ordinal.rows(particle, 1)
        cx.issue('fill', row, row, particle)
    active = cx.binary('copy', valid)
    zero = cx.binary('fill', mass, 0.)
    for field in (pos, vel, temperature, mass, density):
        finite = _finite(cx, field)
        cx.issue('mul', active, active, finite)
        cx.release(finite)
    for field in (mass, density):
        positive = cx.binary('greater', field, zero)
        cx.issue('mul', active, active, positive)
        cx.release(positive)
    volume = cx.binary('mul', cx.select(active, mass, 0.), _inverse(cx, cx.select(active, density, 1.)))
    clean = cx.binary('fill', pos, 0.)
    for axis in range(3):
        cx.issue('copy_if', clean.cols(axis), pos.cols(axis), active)
    records = _pack(cx, clean, volume, material, cx.select(active, temperature, 0.), active)
    left, right = _gather(cx, ordinal, pair, records)
    enabled = cx.select(pair_valid, cx.binary('mul', left.cols(6), right.cols(6)), 0.)
    delta = cx.binary('sub', right.cols(0, 3), left.cols(0, 3))
    kernel = _poly6(cx, delta, smoothing_length, enabled)
    phase = cx.binary('sub', right.cols(4), left.cols(4))
    heat = cx.binary('sub', right.cols(5), left.cols(5))
    contributions = []
    for other in (right, left):
        weight = _scale(cx, kernel, other.cols(3))
        contributions.append(_pack(cx, _scale(cx, weight, phase), _scale(cx, weight, heat)))
    gradients = _scatter(cx, ordinal, pair, contributions)
    gradient = cx.binary('copy', gradients.cols(0, 3))
    thermal = cx.binary('copy', gradients.cols(3, 3))
    length, inverse = _length_and_inverse(cx, gradient)
    threshold = cx.binary('mul_rows', cx.binary('fill', length, 1.), gradient_threshold)
    interface = cx.temp(count, 1, nl.int32)
    cx.issue('greater', interface, length, threshold)
    normal = _scale(cx, gradient, cx.select(interface, inverse, 0.))
    parallel = _scale(cx, normal, emit_dot3(cx, normal, thermal))
    tangent = _scale(cx, cx.binary('sub', thermal, parallel), cx.binary('copy', interface))
    slope = cx.select(_finite(cx, tension_slope), tension_slope, 0.)
    traction = _scale(cx, tangent, cx.binary('mul_rows', active, slope))

    first, second = _gather(cx, ordinal, pair, _pack(cx, normal, traction, interface))
    average = cx.binary('scale', cx.binary('add', first, second), 0.5)
    mean, stress = average.cols(0, 3), average.cols(3, 3)
    projected = cx.binary('sub', _scale(cx, stress, emit_dot3(cx, mean, mean)),
                          _scale(cx, mean, emit_dot3(cx, mean, stress)))
    area = cx.binary('mul', left.cols(3), right.cols(3))
    kernel_length, _ = _length_and_inverse(cx, kernel)
    cx.issue('mul', area, area, kernel_length)
    both = cx.binary('mul', first.cols(6), second.cols(6))
    signed = cx.select(both, cx.binary('mul', phase, area), 0.)
    action = _scale(cx, projected, signed)
    reaction = cx.binary('neg', action)
    force = _scatter(cx, ordinal, pair, (action, reaction))
    step = cx.binary('mul_rows', active, dt)
    moving = cx.binary('greater', step, zero)
    acceleration = _scale(cx, force, _inverse(cx, cx.select(active, mass, 1.)))
    new_vel = cx.binary('copy', vel)
    new_pos = cx.binary('copy', pos)
    for axis in range(3):
        speed = cx.select(moving, vel.cols(axis), 0.)
        cx.issue('add', speed, speed, cx.binary('mul', acceleration.cols(axis), step))
        cx.issue('copy_if', new_vel.cols(axis), speed, moving)
        position = cx.binary('add', clean.cols(axis), cx.binary('mul', speed, step))
        cx.issue('copy_if', new_pos.cols(axis), position, moving)
    return gradient, normal, interface, thermal, tangent, traction, _pack(cx, action, reaction), force, new_pos, new_vel


def build(m=None, G=1, *, nparticle=1, nslot=1):
    if any(type(size) is not int or size < 1 for size in (nparticle, nslot)):
        raise ValueError('expected positive particle and slot capacities')
    if m is not None:
        return m.cache((__name__, G, nparticle, nslot), lambda: build(G=G, nparticle=nparticle, nslot=nslot))
    cx = _conv.Context(G)
    shapes = [(nparticle, 3)] * 2 + [(nparticle, 1)] * 4 + [(1, 1)] * 3
    shapes.extend([(nparticle, 1), (nslot, 2), (nslot, 1), (1, 1)])
    integers = ('material', 'valid', 'pair', 'pair_valid')
    types = tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads)
    inputs = [cx.temp(*shape, nl.int32 if dtype == np.int32 else nl.float32)
              for shape, dtype in zip(shapes, types, strict=True)]
    outputs = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes per partition exceeds {_conv.CAPACITY}')

    @nki.jit
    def kernel(pos, vel, mass, density, material, temperature, smoothing_length, tension_slope,
               dt, valid, pair, pair_valid, gradient_threshold):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, source in enumerate((pos, vel, mass, density, material, temperature, smoothing_length,
                                        tension_slope, dt, valid, pair, pair_valid, gradient_threshold)):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], types)


def run(pos, vel, mass, density, material, temperature, smoothing_length, tension_slope, dt,
        valid, pair, pair_valid, *, gradient_threshold=0, G=1):
    """Validate the array interface and unpack real rows from NKI batches."""
    pos = np.asarray(pos)
    if pos.dtype != np.float32 or pos.ndim != 3 or pos.shape[2] != 3:
        raise ValueError('expected float32 pos (env, particle, 3)')
    nenv, count = pos.shape[:2]
    data = SimpleNamespace(nenv=nenv, pos=pos, vel=np.asarray(vel), mass=np.asarray(mass),
                           density=np.asarray(density), temperature=np.asarray(temperature),
                           material=np.asarray(material), valid=np.asarray(valid, bool),
                           pair=np.asarray(pair), pair_valid=np.asarray(pair_valid, bool))
    fields = (data.mass, data.density, data.temperature, data.material, data.valid)
    if data.vel.shape != pos.shape or any(field.shape != pos.shape[:2] for field in fields):
        raise ValueError('particle fields must match pos')
    if data.material.dtype.kind not in 'biu' or any(label not in (0, 1) for label in data.material[data.valid]):
        raise ValueError('valid particles require material 0 or 1')
    if (data.pair.ndim != 3 or data.pair.shape[::2] != (nenv, 2) or data.pair.dtype.kind not in 'iu'
            or data.pair_valid.shape != data.pair.shape[:2]):
        raise ValueError('expected integer pair (env, slot, 2) and pair_valid (env, slot)')
    for first, second in data.pair[data.pair_valid]:
        if not (0 <= first < count and 0 <= second < count and first != second):
            raise ValueError('active pairs require distinct local particle IDs')
    radius, threshold = np.asarray(smoothing_length, np.float32), np.asarray(gradient_threshold, np.float32)
    if radius.ndim or not np.isfinite(radius) or radius <= 0:
        raise ValueError('expected positive finite radius')
    if threshold.ndim or not np.isfinite(threshold) or threshold < 0:
        raise ValueError('expected nonnegative finite threshold')
    data.smoothing_length = np.broadcast_to(radius, (nenv,))
    data.gradient_threshold = np.broadcast_to(threshold, (nenv,))
    data.tension_slope = np.broadcast_to(np.asarray(tension_slope, np.float32), (nenv,))
    data.dt = np.broadcast_to(np.asarray(dt, np.float32), (nenv,))
    if not np.isfinite(data.dt).all() or any(step < 0 for step in data.dt):
        raise ValueError('expected nonnegative finite dt')
    nslot = data.pair.shape[1]
    result = {name: np.zeros_like(pos) for name in BINDING.writes}
    result['interface'] = np.zeros((nenv, count), bool)
    result['pair_force'] = np.zeros((nenv, nslot, 2, 3), np.float32)
    if not nenv or not count:
        return result
    if not nslot:
        data.pair = np.zeros((nenv, 1, 2), np.int32)
        data.pair_valid = np.zeros((nenv, 1), bool)
    kernel = build(G=G, nparticle=count, nslot=max(1, nslot))
    width = 128 * G
    for batch, args in enumerate(kernel.batches(data)):
        for name, output in zip(kernel.writes, kernel.simulate_batch(*args), strict=True):
            target = result[name][batch * width:(batch + 1) * width]
            if target.size:
                target[:] = output.reshape(width, *target.shape[1:])[:len(target)]
    return result
