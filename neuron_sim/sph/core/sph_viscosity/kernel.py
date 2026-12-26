"""Resident SPH viscosity with runtime pair IDs and slot-ordered accumulation."""

from math import isfinite, pi
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.sph.core import sph_force_accumulate
from neuron_sim.primitives.vector_math.kernel import _release, emit_dot3
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding('sph_viscosity', ('pos', 'vel', 'mass', 'density', 'smoothing_length', 'viscosity',
                                    'valid', 'pair', 'pair_valid'), ('weight', 'forces', 'net', 'active'))


def _exact(cx, value):
    return cx.binary('recip_exact', value)


def _particles(cx):
    fields = cx.fields
    usable = cx.binary('copy', fields['valid'])
    zero = cx.binary('fill', usable, 0.)
    for name in ('mass', 'density', 'pos', 'vel'):
        value = fields[name]
        magnitude = cx.binary('abs', value)
        finite = cx.binary('lt', magnitude, float('inf'))
        cx.release(magnitude)
        if value.shape[1] == 3:
            check = cx.temp(*usable.shape)
            cx.issue('min_cols', check, finite)
        else:
            check = cx.binary('greater', value, zero)
            cx.issue('mul', check, check, finite)
        cx.issue('mul', usable, usable, check)
        _release(cx, check, finite)
    cx.release(zero)
    mass = cx.select(usable, fields['mass'], 0.)
    density = cx.select(usable, fields['density'], 1.)
    volume = emit_div(cx, mass, density, seed=_exact, steps=0)
    _release(cx, mass, density)
    packed = cx.temp(usable.shape[0], 8)
    cx.issue('fill', packed, packed, 0.)
    for axis in range(3):
        cx.issue('copy_if', packed.cols(axis), fields['pos'].cols(axis), usable)
        cx.issue('copy_if', packed.cols(axis + 3), fields['vel'].cols(axis), usable)
    cx.issue('copy', packed.cols(6), volume)
    cx.issue('copy', packed.cols(7), usable)
    _release(cx, volume, usable)
    return packed


def _gather(cx, packed, ids):
    rows = ids.shape[0]
    gathered = cx.temp(rows, packed.shape[1])
    cx.issue('fill', gathered, gathered, 0.)
    ordinal = cx.temp(1, 1, nl.int32)
    match = cx.temp(rows, 1, nl.int32)
    for particle in range(packed.shape[0]):
        cx.issue('fill', ordinal, ordinal, particle)
        cx.ops.append(('sph_match', match.ref(), ids.ref(), ordinal.ref()))
        cx.ops.append(('sph_select', gathered.ref(), packed.rows(particle, 1).ref(), match.ref()))
        cx.instructions['Vector'] += 2
    _release(cx, ordinal, match)
    return gathered


def _weights(cx, left, right):
    fields = cx.fields
    radius = fields['smoothing_length']
    weight, active = fields['weight'], fields['active']
    delta = cx.binary('sub', left.cols(0, 3), right.cols(0, 3))
    squared = emit_dot3(cx, delta, delta)
    cx.release(delta)
    positive = cx.binary('ge', squared, 2.**-149)
    safe = cx.select(positive, squared, 1.)
    inverse = emit_rsqrt(cx, safe)
    _release(cx, positive, safe)
    distance = cx.binary('mul', squared, inverse)
    cx.release(inverse)
    limit = cx.binary('fill', distance, 1.)
    cx.issue('mul_rows', limit, limit, radius)
    limit2 = cx.binary('mul', limit)
    inside = cx.binary('greater', limit2, squared)
    _release(cx, limit2, squared)
    cx.issue('sub', limit, limit, distance)
    cx.release(distance)
    gap = cx.binary('ge', limit, 2.**-149)
    cx.issue('mul', inside, inside, gap)
    cx.release(gap)
    for mask in (left.cols(7), right.cols(7), fields['pair_valid']):
        cx.issue('mul', inside, inside, mask)
    cx.issue('copy', active, inside)
    cube = cx.binary('mul', radius)
    cx.issue('mul', cube, cube, radius)
    sixth = cx.binary('mul', cube)
    cx.release(cube)
    coefficient = cx.binary('fill', radius, 45 / pi)
    scale = emit_div(cx, coefficient, sixth, seed=_exact, steps=0)
    cx.issue('mul_rows', limit, limit, scale)
    cx.issue('fill', weight, weight, 0.)
    cx.issue('copy_if', weight, limit, inside)
    _release(cx, scale, coefficient, sixth, limit, inside)


def emit(cx, model, constants):
    fields = cx.fields
    packed = _particles(cx)
    left, right = (_gather(cx, packed, fields['pair'].cols(end)) for end in range(2))
    cx.release(packed)
    _weights(cx, left, right)
    drag = cx.binary('mul', left.cols(6), right.cols(6))
    cx.issue('mul_rows', drag, drag, fields['viscosity'])
    cx.issue('mul', drag, drag, fields['weight'])
    first = fields['forces'].cols(0, 3)
    cx.issue('fill', first, first, 0.)
    for axis in range(3):
        speed = cx.binary('sub', right.cols(3 + axis), left.cols(3 + axis))
        cx.issue('mul', speed, speed, drag)
        cx.issue('copy_if', first.cols(axis), speed, fields['active'])
        cx.release(speed)
    _release(cx, drag, left, right)
    cx.issue('neg', fields['forces'].cols(3, 3), first)
    count = cx.temp(fields['net'].shape[0], 1, nl.int32)
    cx.fields = dict(pair=fields['pair'], pair_valid=fields['active'], force_i=first, force=fields['net'], count=count)
    sph_force_accumulate.emit(cx, model, constants)
    cx.fields = fields
    cx.release(count)


def build(nparticle, nslot, G=1):
    if any(type(size) is not int or size < 1 for size in (nparticle, nslot)):
        raise ValueError('expected positive particle and pair capacities')
    cx = _conv.Context(G)
    cx.fields.update(pos=cx.temp(nparticle, 3), vel=cx.temp(nparticle, 3), mass=cx.temp(nparticle, 1),
                     density=cx.temp(nparticle, 1), smoothing_length=cx.temp(1, 1), viscosity=cx.temp(1, 1),
                     valid=cx.temp(nparticle, 1, nl.int32), pair=cx.temp(nslot, 2, nl.int32),
                     pair_valid=cx.temp(nslot, 1, nl.int32), weight=cx.temp(nslot, 1), forces=cx.temp(nslot, 6),
                     net=cx.temp(nparticle, 3), active=cx.temp(nslot, 1, nl.int32))
    emit(cx, None, ())
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    inputs = len(BINDING.reads)
    cx.instructions['DMA'] = inputs + len(outputs)

    @nki.jit
    def kernel(pos, vel, mass, density, smoothing_length, viscosity, valid, pair, pair_valid):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        for idx, source in enumerate((pos, vel, mass, density, smoothing_length, viscosity, valid, pair, pair_valid)):
            nisa.dma_copy(dst=slots[idx], src=source)
        sph_force_accumulate.execute_ops(slots, ops)
        results = []
        for idx in outputs:
            result = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[idx])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:inputs], (np.float32,) * 6 + (np.int32,) * 3)


def bind(pos, vel, mass, density, smoothing_length, viscosity, valid, pair, pair_valid):
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.shape[2] != 3 or pos.dtype != np.float32:
        raise ValueError('expected float32 pos (env, particle, 3)')
    nenv, particles = pos.shape[:2]
    vel, mass, density = (np.asarray(value, np.float32) for value in (vel, mass, density))
    valid = np.asarray(valid, bool)
    if vel.shape != pos.shape or not mass.shape == density.shape == valid.shape == pos.shape[:2]:
        raise ValueError('inconsistent particle arrays')
    pair, pair_valid = np.asarray(pair), np.asarray(pair_valid, bool)
    if (pair_valid.ndim != 2 or len(pair_valid) != nenv or pair.shape != (*pair_valid.shape, 2)
            or pair.dtype.kind not in 'iu'):
        raise ValueError('expected integer pair (env, slot, 2) and pair_valid (env, slot)')
    for first, second in pair[pair_valid]:
        if not (0 <= first < particles and 0 <= second < particles and first != second):
            raise ValueError('active pairs require two distinct particle IDs in [0, nparticle)')
    radius = np.asarray(smoothing_length, np.float32)
    if radius.ndim or not isfinite(radius) or radius <= 0:
        raise ValueError('expected positive finite smoothing_length')
    mu = np.asarray(viscosity, np.float32)
    if mu.shape not in ((), (nenv,)) or any(not isfinite(value) or value < 0 for value in mu.flat):
        raise ValueError('expected nonnegative finite viscosity, scalar or (env,)')
    if not particles:
        pos = vel = np.zeros((nenv, 1, 3), np.float32)
        mass = density = valid = np.zeros((nenv, 1), np.float32)
    if not pair_valid.shape[1]:
        pair = np.zeros((nenv, 1, 2), np.int32)
        pair_valid = np.zeros((nenv, 1), bool)
    return SimpleNamespace(nenv=nenv, pos=pos, vel=vel, mass=mass, density=density, valid=valid, pair=pair,
                           pair_valid=pair_valid, smoothing_length=np.broadcast_to(radius, (nenv,)),
                           viscosity=np.broadcast_to(mu, (nenv,)))


def run(pos, vel, mass, density, smoothing_length, viscosity, valid, pair, pair_valid, *, G=1):
    """Return viscosity outputs and int32 pair eligibility (usable endpoints and r < h)."""
    data = bind(pos, vel, mass, density, smoothing_length, viscosity, valid, pair, pair_valid)
    particles, slots = np.asarray(pos).shape[1], np.asarray(pair).shape[1]
    kernel = build(data.pos.shape[1], data.pair.shape[1], G)
    results = (np.empty((data.nenv, slots), np.float32), np.empty((data.nenv, slots, 2, 3), np.float32),
               np.empty((data.nenv, particles, 3), np.float32), np.empty((data.nenv, slots), np.int32))
    width = 128 * G
    for batch, args in enumerate(kernel.batches(data)):
        start = batch * width
        size = min(width, data.nenv - start)
        for result, tile in zip(results, kernel.simulate_batch(*args), strict=True):
            result[start:start + size] = tile.reshape(width, -1, *result.shape[2:])[:size, :result.shape[1]]
    return results
