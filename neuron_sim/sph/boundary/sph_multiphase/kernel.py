"""Binary SPH: reconstruct resident normals before evaluating pair forces."""

from math import isfinite, pi
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.sph.core import sph_force_accumulate
from neuron_sim.primitives.vector_math.kernel import _release, emit_dot3
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding('sph_multiphase', ('pos', 'vel', 'mass', 'density', 'material', 'smoothing_length',
                                    'pair_coefficient', 'dt', 'valid', 'pair', 'pair_valid', 'gradient_threshold'),
                  ('gradient', 'normal', 'interface', 'pair_force', 'force', 'vel'))


def _route(cx, dest, source, ids, ordinal, owner):
    cx.ops.append(('sph_match', owner.ref(), ids.ref(), ordinal.ref()))
    cx.ops.append(('sph_select', dest.ref(), source.ref(), owner.ref()))
    cx.instructions['Vector'] += 2


def _gather(cx, records, ordinal):
    pair = cx.fields['pair']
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


def _scatter(cx, dest, ordinal, first, second):
    """Reduce both endpoint records in input order, including duplicate slots."""
    pair = cx.fields['pair']
    owner = cx.temp(dest.shape[0], 1, nl.int32)
    term = cx.temp(*dest.shape)
    cx.issue('fill', dest, dest, 0.)
    for slot in range(pair.shape[0]):
        for end, values in enumerate((first, second)):
            cx.issue('fill', term, term, 0.)
            _route(cx, term, values.rows(slot, 1), ordinal, pair.rows(slot, 1).cols(end), owner)
            cx.issue('add', dest, dest, term)
    _release(cx, term, owner)


def _particles(cx):
    fields = cx.fields
    mass = fields['mass']
    active = cx.binary('copy', fields['valid'])
    zero = cx.binary('fill', mass, 0.)
    for name in ('mass', 'density', 'pos', 'vel'):
        value = fields[name]
        magnitude = cx.binary('mask_bits', value, 0x7fffffff)
        finite = cx.binary('lt', magnitude, float('inf'))
        cx.release(magnitude)
        if value.shape[1] == 1:
            positive = cx.binary('greater', value, zero)
            cx.issue('mul', active, active, positive)
            cx.release(positive)
        for axis in range(value.shape[1]):
            cx.issue('mul', active, active, finite.cols(axis))
        cx.release(finite)
    cx.release(zero)
    safe_mass = cx.select(active, mass, 1.)
    density = cx.select(active, fields['density'], 1.)
    volume = emit_div(cx, safe_mass, density)
    cx.release(density)
    records = cx.temp(mass.shape[0], 6)
    cx.issue('fill', records, records, 0.)
    for axis in range(3):
        cx.issue('copy_if', records.cols(axis), fields['pos'].cols(axis), active)
    cx.issue('copy_if', records.cols(3), volume, active)
    cx.issue('copy', records.cols(4), fields['material'])
    cx.issue('copy', records.cols(5), active)
    _release(cx, active, volume)
    return records, safe_mass


def _derivative(cx, left, right):
    radius = cx.fields['smoothing_length']
    squared = cx.binary('mul', radius)
    fifth = cx.binary('mul', squared)
    cx.issue('mul', fifth, fifth, radius)
    coefficient = cx.binary('fill', radius, 945 / (32 * pi))
    scale = emit_div(cx, coefficient, fifth)
    inverse = emit_recip(cx, squared)
    _release(cx, fifth, coefficient)
    jump = cx.binary('sub', right.cols(4), left.cols(4))
    active = cx.binary('copy', cx.fields['pair_valid'])
    for endpoint in (left, right):
        cx.issue('mul', active, active, endpoint.cols(5))
    different = cx.binary('mul', jump)
    cx.issue('mul', active, active, different)
    cx.release(different)
    delta = cx.binary('sub', right.cols(0, 3), left.cols(0, 3))
    distance = emit_dot3(cx, delta, delta)
    ones = cx.binary('fill', distance, 1.)
    limit = cx.binary('mul_rows', ones, squared)
    inside = cx.binary('greater', limit, distance)
    zero = cx.binary('fill', distance, 0.)
    positive = cx.binary('greater', distance, zero)
    cx.issue('mul', inside, inside, positive)
    _release(cx, zero, positive)
    cx.issue('mul', active, active, inside)
    _release(cx, limit, squared, inside)
    cx.issue('mul_rows', distance, distance, inverse)
    cx.issue('sub', distance, ones, distance)
    slope = cx.binary('mul_rows', distance, scale)
    cx.issue('mul', slope, slope, distance)
    _release(cx, distance, ones, inverse, scale)
    derivative = cx.binary('fill', delta, 0.)
    for axis in range(3):
        component = delta.cols(axis)
        cx.issue('mul', component, component, slope)
        cx.issue('copy_if', derivative.cols(axis), component, active)
    _release(cx, active, slope, delta)
    return derivative, jump


def _directions(cx, ordinal, left, right, derivative, jump):
    fields = cx.fields
    first, second = (cx.temp(*derivative.shape) for _ in range(2))
    for axis in range(3):
        directed = cx.binary('mul', derivative.cols(axis), jump)
        cx.issue('mul', first.cols(axis), directed, right.cols(3))
        cx.issue('mul', second.cols(axis), directed, left.cols(3))
        cx.release(directed)
    gradient = fields['gradient']
    _scatter(cx, gradient, ordinal, first, second)
    _release(cx, first, second, jump)
    squared = emit_dot3(cx, gradient, gradient)
    threshold = cx.binary('mul', fields['gradient_threshold'])
    limit = cx.binary('fill', squared, 1.)
    cx.issue('mul_rows', limit, limit, threshold)
    mask = cx.binary('greater', squared, limit)
    cx.issue('copy', fields['interface'], mask)
    safe = cx.select(mask, squared, 1.)
    _release(cx, squared, threshold, limit)
    inverse = emit_rsqrt(cx, safe)
    factor = cx.select(mask, inverse, 0.)
    _release(cx, safe, inverse)
    records = cx.temp(gradient.shape[0], 4)
    for axis in range(3):
        cx.issue('mul', fields['normal'].cols(axis), gradient.cols(axis), factor)
    cx.issue('copy', records.cols(0, 3), fields['normal'])
    cx.issue('copy', records.cols(3), mask)
    _release(cx, mask, factor)
    return records


def emit(cx, model, constants):
    fields = cx.fields
    records, mass = _particles(cx)
    ordinal = cx.temp(mass.shape[0], 1, nl.int32)
    for particle in range(mass.shape[0]):
        row = ordinal.rows(particle, 1)
        cx.issue('fill', row, row, particle)
    left, right = _gather(cx, records, ordinal)
    cx.release(records)
    derivative, jump = _derivative(cx, left, right)
    directions = _directions(cx, ordinal, left, right, derivative, jump)
    start, end = _gather(cx, directions, ordinal)
    cx.release(directions)
    mean = cx.binary('add', start.cols(0, 3), end.cols(0, 3))
    cx.issue('scale', mean, mean, 0.5)
    alignment = emit_dot3(cx, mean, mean)
    strength = cx.binary('mul', left.cols(3), right.cols(3))
    cx.issue('mul_rows', strength, strength, fields['pair_coefficient'])
    for factor in (alignment, start.cols(3), end.cols(3)):
        cx.issue('mul', strength, strength, factor)
    _release(cx, mean, alignment, left, right, start, end)
    first = fields['pair_force'].cols(0, 3)
    second = fields['pair_force'].cols(3, 3)
    for axis in range(3):
        cx.issue('mul', second.cols(axis), strength, derivative.cols(axis))
    cx.issue('neg', first, second)
    _release(cx, strength, derivative)
    force = fields['force']
    _scatter(cx, force, ordinal, first, second)
    cx.release(ordinal)
    inverse = emit_recip(cx, mass)
    cx.release(mass)
    for axis in range(3):
        velocity = fields['vel'].cols(axis)
        delta = cx.binary('mul', force.cols(axis), inverse)
        cx.issue('mul_rows', delta, delta, fields['dt'])
        updated = cx.binary('add', velocity, delta)
        magnitude = cx.binary('mask_bits', delta, 0x7fffffff)
        cx.issue('copy_if', velocity, updated, magnitude)
        _release(cx, updated, delta, magnitude)
    cx.release(inverse)


def build(m=None, G=1, *, nparticle, nslot):
    if any(type(size) is not int or size < 1 for size in (nparticle, nslot)):
        raise ValueError('expected positive particle and slot capacities')
    if m is not None:
        return m.cache((__name__, G, nparticle, nslot), lambda: build(G=G, nparticle=nparticle, nslot=nslot))
    cx = _conv.Context(G)
    for name in (*BINDING.reads, *BINDING.writes[:-1]):
        rows = nparticle
        if name in ('pair', 'pair_valid', 'pair_force'):
            rows = nslot
        elif name in ('smoothing_length', 'pair_coefficient', 'gradient_threshold', 'dt'):
            rows = 1
        width = {'pair': 2, 'pair_force': 6}.get(name, 1)
        if name in ('pos', 'vel', 'gradient', 'normal', 'force'):
            width = 3
        integer = name in ('material', 'valid', 'pair', 'pair_valid', 'interface')
        cx.fields[name] = cx.temp(rows, width, nl.int32 if integer else nl.float32)
    emit(cx, m, ())
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    count = len(BINDING.reads)
    cx.instructions['DMA'] = count + len(outputs)

    @nki.jit
    def kernel(pos, vel, mass, density, material, smoothing_length, pair_coefficient, dt, valid, pair, pair_valid,
               gradient_threshold):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        for idx, source in enumerate((pos, vel, mass, density, material, smoothing_length, pair_coefficient, dt,
                                      valid, pair, pair_valid, gradient_threshold)):
            nisa.dma_copy(dst=slots[idx], src=source)
        sph_force_accumulate.execute_ops(slots, ops)
        results = []
        for idx in outputs:
            result = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[idx])
            results.append(result)
        return tuple(results)

    inputs = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:count])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:count], inputs)


def bind(pos, vel, mass, density, material, smoothing_length, pair_coefficient, dt, valid, pair, pair_valid,
         *, gradient_threshold=0, G=1):
    """Validate raw multiphase inputs; only capacities specialize the program."""
    pos = np.asarray(pos)
    if pos.dtype != np.float32 or pos.ndim != 3 or pos.shape[2] != 3:
        raise ValueError('expected float32 pos (env, particle, 3)')
    nenv, count = pos.shape[:2]
    vel, mass, density = (np.asarray(value, np.float32) for value in (vel, mass, density))
    material = np.asarray(material)
    valid = np.asarray(valid, bool)
    if vel.shape != pos.shape or any(value.shape != pos.shape[:2] for value in (mass, density, material, valid)):
        raise ValueError('inconsistent particle shapes')
    if material.dtype.kind not in 'biu' or any(label not in (0, 1) for label in material[valid]):
        raise ValueError('expected binary integer material on valid particles')
    pair = np.asarray(pair)
    flags = np.asarray(pair_valid, bool)
    if flags.ndim != 2 or len(flags) != nenv or pair.shape != (*flags.shape, 2) or pair.dtype.kind not in 'iu':
        raise ValueError('expected integer pair (env, slot, 2) and matching validity')
    for first, second in pair[flags]:
        if not (0 <= first < count and 0 <= second < count and first != second):
            raise ValueError('expected distinct in-range active endpoints')
    if not flags.shape[1]:
        pair = np.zeros((nenv, 1, 2), np.int32)
        flags = np.zeros((nenv, 1), bool)
    step = np.broadcast_to(np.asarray(dt, np.float32), (nenv,))
    if not all(isfinite(value) and value >= 0 for value in step):
        raise ValueError('expected finite nonnegative dt')
    data = SimpleNamespace(nenv=nenv, pos=pos, vel=vel, mass=mass, density=density, valid=valid, material=material,
                           pair=pair, pair_valid=flags, dt=step)
    for name, value in (('smoothing_length', smoothing_length), ('pair_coefficient', pair_coefficient),
                        ('gradient_threshold', gradient_threshold)):
        scalar = np.asarray(value, np.float32)
        if scalar.ndim or not isfinite(scalar) or scalar < 0 or (name == 'smoothing_length' and scalar == 0):
            raise ValueError(f'invalid {name}')
        setattr(data, name, np.broadcast_to(scalar, (nenv,)))
    return build(G=G, nparticle=count, nslot=flags.shape[1]), data


def sph_multiphase(pos, vel, mass, density, material, smoothing_length, pair_coefficient, dt, valid, pair, pair_valid,
                   *, gradient_threshold=0, G=1):
    kernel, data = bind(pos, vel, mass, density, material, smoothing_length, pair_coefficient, dt, valid, pair,
                        pair_valid, gradient_threshold=gradient_threshold, G=G)
    result = {}
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    for index, name in enumerate(kernel.writes):
        shape = data.pos.shape
        if name == 'interface':
            shape = data.mass.shape
        elif name == 'pair_force':
            shape = (*data.pair.shape, 3)
        dtype = bool if name == 'interface' else np.float32
        values = np.empty(shape, dtype)
        for batch, outputs in enumerate(batches):
            start = batch * 128 * G
            target = values[start:start + 128 * G]
            target[:] = outputs[index].reshape(128 * G, *shape[1:])[:len(target)]
        result[name] = values
    result['pair_force'] = result['pair_force'][:, :np.shape(pair)[1]]
    return result
