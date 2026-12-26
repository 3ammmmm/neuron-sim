"""XSPH transport over runtime undirected slots, without updating physical velocity."""

from math import pi
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import _release, emit_dot3
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.sph.core.sph_force_accumulate import execute_ops
from neuron_sim.types import Binding

BINDING = Binding('sph_transport_velocity',
                  ('pos', 'vel', 'mass', 'density', 'smoothing_length', 'epsilon', 'dt',
                   'valid', 'fixed', 'pair', 'pair_valid'),
                  ('weight', 'pair_correction', 'correction', 'transport_vel', 'pos', 'vel'))


def _broadcast(cx, op, dest, source, mask):
    cx.ops.append((op, dest.ref(), source.ref(), mask.ref()))
    cx.instructions['Vector'] += 1


def _particles(cx, pos, vel, mass, density, valid, fixed):
    state = cx.temp(mass.shape[0], 10)
    for column, source in ((0, pos), (3, vel), (6, mass), (7, density)):
        cx.issue('copy', state.cols(column, source.shape[1]), source)
    exponent = cx.binary('mask_bits', state.cols(0, 8), 0x7f800000)
    cx.issue('le', exponent, exponent, 2.**127)
    active = state.cols(8)
    cx.issue('min_cols', active, exponent)
    cx.release(exponent)
    enabled = cx.binary('copy', valid)
    cx.issue('mul', active, active, enabled)
    zero = cx.binary('fill', mass, 0.)
    for scalar in (mass, density):
        safe = cx.select(active, scalar, 0.)
        cx.issue('greater', enabled, safe, zero)
        cx.issue('mul', active, active, enabled)
        cx.release(safe)
    mobile = state.cols(9)
    cx.issue('copy', enabled, fixed)
    cx.issue('lt', mobile, enabled, 1.)
    cx.issue('mul', mobile, mobile, active)
    _release(cx, enabled, zero)
    for column in range(8):
        clean = cx.select(active, state.cols(column), 0.)
        cx.issue('copy', state.cols(column), clean)
        cx.release(clean)
    return state


def _gather(cx, pair, ordinal, state):
    result = cx.temp(pair.shape[0], state.shape[1])
    cx.issue('fill', result, result, 0.)
    owner = cx.temp(pair.shape[0], 1, nl.int32)
    for particle in range(state.shape[0]):
        _broadcast(cx, 'sph_match', owner, pair, ordinal.rows(particle, 1))
        _broadcast(cx, 'sph_select', result, state.rows(particle, 1), owner)
    cx.release(owner)
    return result


def _exact(cx, value):
    return cx.binary('recip_exact', value)


def _weights(cx, left, right, radius, valid):
    delta = cx.binary('sub', left.cols(0, 3), right.cols(0, 3))
    distance = emit_dot3(cx, delta, delta)
    cx.release(delta)
    radius2 = cx.binary('mul', radius)
    radius3 = cx.binary('mul', radius2, radius)
    constant = cx.binary('fill', radius, 315 / (64 * pi))
    peak = emit_div(cx, constant, radius3, seed=_exact, steps=0)
    inverse = emit_recip(cx, radius2, seed=_exact, steps=0)
    _release(cx, constant, radius3)
    ones = cx.binary('fill', distance, 1.)
    limit = cx.binary('mul_rows', ones, radius2)
    inside = cx.binary('greater', limit, distance)
    enabled = cx.binary('copy', valid)
    for mask in (enabled, left.cols(8), right.cols(8)):
        cx.issue('mul', inside, inside, mask)
    cx.issue('mul_rows', distance, distance, inverse)
    cx.issue('sub', distance, ones, distance)
    base = cx.select(inside, distance, 0.)
    weight = cx.binary('mul', base)
    cx.issue('mul', weight, weight, base)
    cx.issue('mul_rows', weight, weight, peak)
    _release(cx, radius2, inverse, peak, limit, ones, distance, base, enabled)
    return weight, inside


def _scatter(cx, correction, ordinal, pair, terms):
    owner = cx.temp(ordinal.shape[0], 1, nl.int32)
    contribution = cx.temp(*correction.shape)
    cx.issue('fill', correction, correction, 0.)
    for slot in range(pair.shape[0]):
        for end in range(2):
            _broadcast(cx, 'sph_match', owner, ordinal, pair.rows(slot, 1).cols(end))
            cx.issue('fill', contribution, contribution, 0.)
            _broadcast(cx, 'sph_select', contribution, terms.rows(slot, 1).cols(3 * end, 3), owner)
            cx.issue('add', correction, correction, contribution)
    _release(cx, owner, contribution)


def emit(cx, pos, vel, mass, density, smoothing_length, epsilon, dt, valid, fixed, pair, pair_valid):
    """Borrow input tiles and return resident outputs in Binding order."""
    state = _particles(cx, pos, vel, mass, density, valid, fixed)
    ordinal = cx.temp(mass.shape[0], 1, nl.int32)
    for particle in range(mass.shape[0]):
        row = ordinal.rows(particle, 1)
        cx.issue('fill', row, row, particle)
    left, right = (_gather(cx, pair.cols(end), ordinal, state) for end in range(2))
    weight, inside = _weights(cx, left, right, smoothing_length, pair_valid)
    mean = cx.binary('add', left.cols(7), right.cols(7))
    cx.issue('scale', mean, mean, .5)
    denominator = cx.select(inside, mean, 1.)
    numerator = cx.binary('mul_rows', weight, epsilon)
    factor = emit_div(cx, numerator, denominator, seed=_exact, steps=0)
    _release(cx, mean, denominator, numerator)
    zero = cx.binary('fill', epsilon, 0.)
    smoothing = cx.binary('greater', epsilon, zero)
    cx.issue('mul_rows', inside, inside, smoothing)
    _release(cx, zero, smoothing)
    terms = cx.temp(pair.shape[0], 6)
    cx.issue('fill', terms, terms, 0.)
    for end, (own, other) in enumerate(((left, right), (right, left))):
        scale = cx.binary('mul', factor, other.cols(6))
        receive = cx.binary('mul', inside, own.cols(9))
        difference = cx.binary('sub', other.cols(3, 3), own.cols(3, 3))
        for axis in range(3):
            component = difference.cols(axis)
            cx.issue('mul', component, component, scale)
            cx.issue('copy_if', terms.cols(3 * end + axis), component, receive)
        _release(cx, difference, receive, scale)
    _release(cx, left, right, inside, factor)
    correction = cx.temp(*vel.shape)
    _scatter(cx, correction, ordinal, pair, terms)
    cx.release(ordinal)
    transport = cx.binary('copy', vel)
    updated = cx.binary('copy', pos)
    mobile = state.cols(9)
    step = cx.binary('mul_rows', mobile, dt)
    zero = cx.binary('fill', step, 0.)
    moving = cx.binary('greater', step, zero)
    cx.release(zero)
    for axis in range(3):
        speed = cx.binary('add', state.cols(3 + axis), correction.cols(axis))
        cx.issue('copy_if', transport.cols(axis), speed, mobile)
        cx.issue('mul', speed, speed, step)
        cx.issue('add', speed, state.cols(axis), speed)
        cx.issue('copy_if', updated.cols(axis), speed, moving)
        cx.release(speed)
    _release(cx, state, step, moving)
    return weight, terms, correction, transport, updated, vel


def build(nparticle, nslot, G=1):
    if any(type(size) is not int or size < 1 for size in (nparticle, nslot)):
        raise ValueError('expected positive particle and pair capacities')
    cx = _conv.Context(G)
    inputs = (cx.temp(nparticle, 3), cx.temp(nparticle, 3), cx.temp(nparticle, 1), cx.temp(nparticle, 1),
              cx.temp(1, 1), cx.temp(1, 1), cx.temp(1, 1), cx.temp(nparticle, 1, nl.int32),
              cx.temp(nparticle, 1, nl.int32), cx.temp(nslot, 2, nl.int32), cx.temp(nslot, 1, nl.int32))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(pos, vel, mass, density, smoothing_length, epsilon, dt, valid, fixed, pair, pair_valid):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        for idx, source in enumerate((pos, vel, mass, density, smoothing_length, epsilon, dt,
                                      valid, fixed, pair, pair_valid)):
            nisa.dma_copy(dst=slots[idx], src=source)
        execute_ops(slots, ops)
        results = []
        for idx in outputs:
            result = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[idx])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], (np.float32,) * 7 + (np.int32,) * 4)


def run(pos, vel, mass, density, smoothing_length, epsilon, dt, valid, fixed, pair, pair_valid, *, G=1):
    """Validate the float32 array interface and launch all physical batches."""
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.shape[2] != 3 or pos.dtype != np.float32:
        raise ValueError('expected float32 pos (env, particle, 3)')
    nenv, count = pos.shape[:2]
    vel, mass, density = (np.asarray(value, np.float32) for value in (vel, mass, density))
    valid, fixed, enabled = (np.asarray(value, bool) for value in (valid, fixed, pair_valid))
    if vel.shape != pos.shape or not mass.shape == density.shape == valid.shape == fixed.shape == pos.shape[:2]:
        raise ValueError('particle fields must match pos')
    radius, epsilon = (np.asarray(value, np.float32) for value in (smoothing_length, epsilon))
    step = np.broadcast_to(np.asarray(dt, np.float32), (nenv,))
    if radius.ndim or not np.isfinite(radius) or radius <= 0:
        raise ValueError('expected positive finite smoothing_length')
    if epsilon.ndim or not np.isfinite(epsilon) or epsilon < 0 or any(not np.isfinite(dt) or dt < 0 for dt in step):
        raise ValueError('expected nonnegative finite epsilon and dt')
    pair = np.asarray(pair)
    if enabled.ndim != 2 or len(enabled) != nenv or pair.shape != (*enabled.shape, 2) or pair.dtype.kind not in 'iu':
        raise ValueError('expected integer pair (env, slot, 2) and pair_valid (env, slot)')
    for first, second in pair[enabled]:
        if not (0 <= first < count and 0 <= second < count and first != second):
            raise ValueError('enabled pairs require distinct local particle IDs')
    slots = enabled.shape[1]
    shapes = (enabled.shape, (*enabled.shape, 2, 3), *(pos.shape,) * 4)
    results = {name: np.zeros(shape, np.float32) for name, shape in zip(BINDING.writes, shapes, strict=True)}
    if not count or not nenv:
        return results
    if not slots:
        pair = np.zeros((nenv, 1, 2), np.int32)
        enabled = np.zeros((nenv, 1), bool)
    data = SimpleNamespace(nenv=nenv, pos=pos, vel=vel, mass=mass, density=density, dt=step,
                           smoothing_length=np.broadcast_to(radius, (nenv,)), epsilon=np.broadcast_to(epsilon, (nenv,)),
                           valid=valid, fixed=fixed, pair=pair, pair_valid=enabled)
    kernel = build(count, max(slots, 1), G)
    width = 128 * G
    for batch, args in enumerate(kernel.batches(data)):
        for target, output in zip(results.values(), kernel.simulate_batch(*args), strict=True):
            chunk = target[batch * width:(batch + 1) * width]
            if chunk.size:
                chunk[:] = output.reshape(width, *target.shape[1:])[:len(chunk)]
    return results
