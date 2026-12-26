"""Resident single-species diffusion followed by a capillary impulse."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.sph.transport.sph_scalar_transport import kernel as transport
from neuron_sim.primitives.vector_math.kernel import emit_dot3
from neuron_sim.sph.boundary.sph_thermocapillary.kernel import _inverse, _length_and_inverse, _pack, _poly6, _scale
from neuron_sim.sph.boundary.sph_diffusive_interface.static import BINDING


def _ends(cx, records):
    return tuple(transport._gather(cx, records, end) for end in range(2))


def _sum(cx, first, second=None):
    result = cx.temp(cx.fields['mass'].shape[0], first.shape[1])
    for particle in range(result.shape[0]):
        if second is None:
            terms = transport._signed(cx, first, particle)
        else:
            terms = cx.temp(*first.shape)
            cx.issue('fill', terms, terms, 0.)
            for end, source in enumerate((first, second)):
                owner = transport._match(cx, end, particle)
                mask = transport._expand(cx, owner, first.shape[1])
                cx.issue('copy_if', terms, source, mask)
                cx.release(owner)
                cx.release(mask)
        transport._vector(cx, 'sum_rows', result.rows(particle, 1), terms)
        cx.release(terms)
    return result


def _diffuse(cx, active, inside):
    fields = cx.fields
    count = active.shape[0]
    cx.fields = dict(fields, valid=active, pair_valid=inside, fixed=cx.binary('fill', active, 0.),
                     cumulative_exchange=cx.binary('fill', active, 0.), boundary_exchange=cx.temp(1, 1),
                     concentration=cx.binary('copy', fields['concentration']), exchange=cx.temp(count, 1),
                     pair_exchange=cx.temp(inside.shape[0], 2))
    transport.emit(cx, None, ())
    ledger = cx.fields
    cx.fields = fields
    return ledger['concentration'], ledger['pair_exchange'], ledger['exchange']


def emit(cx, *inputs):
    fields = dict(zip(BINDING.reads, inputs, strict=True))
    previous = cx.fields
    cx.fields = fields
    pos, vel, mass, density, material, temperature, concentration, radius = inputs[:8]
    active = cx.binary('copy', fields['valid'])
    zero = cx.binary('fill', mass, 0.)
    for field in (pos, vel, mass, density, temperature, concentration):
        exponent = cx.binary('mask_bits', field, 0x7f800000)
        cx.issue('lt', exponent, exponent, float('inf'))
        finite = exponent
        if field.shape[1] > 1:
            finite = cx.temp(*mass.shape)
            cx.issue('min_cols', finite, exponent)
        cx.issue('mul', active, active, finite)
    for field in (mass, density):
        cx.issue('mul', active, active, cx.binary('greater', field, zero))
    clean = cx.select(transport._expand(cx, active, 3), pos, 0.)
    weight = cx.select(active, mass, 0.)
    volume = cx.binary('mul', weight, _inverse(cx, cx.select(active, density, 1.)))
    heat = cx.select(active, temperature, 0.)
    left, right = _ends(cx, _pack(cx, clean, volume, material, heat, active))
    delta = cx.binary('sub', right.cols(0, 3), left.cols(0, 3))
    distance2 = emit_dot3(cx, delta, delta)
    limit = cx.binary('mul_rows', cx.binary('fill', distance2, 1.), cx.binary('mul', radius))
    inside = cx.select(fields['pair_valid'], cx.binary('mul', left.cols(6), right.cols(6)), 0.)
    cx.issue('mul', inside, inside, cx.binary('greater', limit, distance2))
    cx.issue('mul', inside, inside, cx.binary('greater', distance2, cx.binary('fill', distance2, 0.)))
    updated, transfers, exchange = _diffuse(cx, active, inside)
    fraction = cx.select(active, updated, 0.)
    inventory = cx.binary('mul', weight, fraction)
    first, second = _ends(cx, fraction)
    jump = cx.binary('sub', second, first)
    thermal = cx.binary('sub', right.cols(5), left.cols(5))
    kernel = _poly6(cx, delta, radius, inside)
    contributions = []
    for other in (right, left):
        contributions.append(_pack(cx, _scale(cx, kernel, cx.binary('mul', other.cols(3), jump)),
                                   _scale(cx, kernel, cx.binary('mul', other.cols(3), thermal))))
    gradients = _sum(cx, *contributions)
    gradient = cx.binary('copy', gradients.cols(0, 3))
    length, inverse = _length_and_inverse(cx, gradient)
    threshold = cx.binary('mul_rows', cx.binary('fill', mass, 1.), fields['gradient_threshold'])
    interface = cx.temp(*mass.shape, nl.int32)
    cx.issue('greater', interface, length, threshold)
    normal = _scale(cx, gradient, cx.select(interface, inverse, 0.))
    thermal_gradient = gradients.cols(3, 3)
    tangent = cx.binary('sub', thermal_gradient, _scale(cx, normal, emit_dot3(cx, normal, thermal_gradient)))
    traction = _scale(cx, tangent, cx.binary('mul_rows', cx.binary('copy', interface), fields['temperature_slope']))
    sigma = cx.binary('mul_rows', active, fields['tension'])
    for value, slope in ((heat, 'temperature_slope'), (fraction, 'concentration_slope')):
        cx.issue('add', sigma, sigma, cx.binary('mul_rows', value, fields[slope]))

    first, second = _ends(cx, _pack(cx, normal, traction, interface))
    shared = cx.binary('mul', first.cols(6), second.cols(6))
    difference = cx.binary('sub', first.cols(0, 3), second.cols(0, 3))
    bending = cx.select(shared, emit_dot3(cx, difference, kernel), 0.)
    curvature = _sum(cx, cx.binary('mul', right.cols(3), bending), cx.binary('mul', left.cols(3), bending))
    pressures = _ends(cx, cx.binary('mul', sigma, curvature))
    pressure = cx.binary('scale', cx.binary('add', *pressures), .5)
    average = cx.binary('scale', cx.binary('add', first, second), .5)
    mean, stress = average.cols(0, 3), average.cols(3, 3)
    projected = cx.binary('sub', _scale(cx, stress, emit_dot3(cx, mean, mean)),
                          _scale(cx, mean, emit_dot3(cx, mean, stress)))
    area = cx.binary('mul', left.cols(3), right.cols(3))
    cx.issue('mul', area, area, _length_and_inverse(cx, kernel)[0])
    phase = cx.binary('sub', right.cols(4), left.cols(4))
    signed = cx.select(shared, cx.binary('mul', phase, area), 0.)
    action = _scale(cx, cx.binary('add', projected, _scale(cx, mean, pressure)), signed)
    force = _sum(cx, action)
    impulse = _scale(cx, force, cx.binary('mul_rows', active, fields['dt']))
    magnitude = cx.temp(*mass.shape)
    cx.issue('sum_cols', magnitude, cx.binary('abs', impulse))
    moving = cx.binary('greater', magnitude, zero)
    change = _scale(cx, impulse, _inverse(cx, cx.select(moving, mass, 1.)))
    velocity = cx.select(transport._expand(cx, moving, 3), cx.binary('add', vel, change), vel)
    cx.fields = previous
    return (updated, inventory, transfers, exchange, gradient, interface, normal, curvature, sigma, traction,
            _pack(cx, action, cx.binary('neg', action)), force, impulse, velocity)


def build(m=None, G=1, *, nparticle=1, nslot=1):
    if any(type(size) is not int or size < 1 for size in (nparticle, nslot)):
        raise ValueError('expected positive particle and slot capacities')
    if m is not None:
        return m.cache((__name__, G, nparticle, nslot), lambda: build(G=G, nparticle=nparticle, nslot=nslot))
    cx = _conv.Context(G)
    shapes = [(nparticle, 3)] * 2 + [(nparticle, 1)] * 5 + [(1, 1)] * 6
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
    def kernel(pos, vel, mass, density, material, temperature, concentration, smoothing_length, diffusivity,
               tension, temperature_slope, concentration_slope, dt, valid, pair, pair_valid, gradient_threshold):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        sources = (pos, vel, mass, density, material, temperature, concentration, smoothing_length, diffusivity,
                   tension, temperature_slope, concentration_slope, dt, valid, pair, pair_valid, gradient_threshold)
        for idx, source in enumerate(sources):
            nisa.dma_copy(dst=slots[idx], src=source)
        transport.execute_ops(slots, ops)
        results = []
        for idx in outputs:
            result = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[idx])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], types)


def _prepare(pos, vel, mass, density, material, temperature, concentration, smoothing_length, diffusivity,
             tension, temperature_slope, concentration_slope, dt, valid, pair, pair_valid, *, gradient_threshold=0):
    pos = np.asarray(pos)
    if pos.dtype != np.float32 or pos.ndim != 3 or pos.shape[-1] != 3:
        raise ValueError('expected float32 pos (E,N,3)')
    nenv, count = pos.shape[:2]
    vel, mass, density, temperature, concentration = (
        np.asarray(value, np.float32) for value in (vel, mass, density, temperature, concentration))
    material, valid = np.asarray(material), np.asarray(valid, bool)
    particles = (pos, vel, mass, density, material, temperature, concentration)
    if vel.shape != pos.shape or any(value.shape != pos.shape[:2] for value in (*particles[2:], valid)):
        raise ValueError('particle fields must match pos')
    if material.dtype.kind not in 'biu' or any(value not in (0, 1) for value in material[valid]):
        raise ValueError('expected binary material IDs')
    for env, particle in zip(*np.nonzero(valid & ((concentration < 0) | (concentration > 1))), strict=True):
        if (mass[env, particle] > 0 and density[env, particle] > 0
                and all(np.isfinite(value[env, particle]).all() for value in particles)):
            raise ValueError('active concentrations must be in [0,1]')
    pair, flags = np.asarray(pair), np.asarray(pair_valid, bool)
    if flags.ndim != 2 or len(flags) != nenv or pair.shape != (*flags.shape, 2) or pair.dtype.kind not in 'iu':
        raise ValueError('expected integer pair (E,P,2) and pair_valid (E,P)')
    for row, enabled in zip(pair, flags, strict=True):
        seen = set()
        for first, second in row[enabled]:
            if not (0 <= first < count and 0 <= second < count and first != second):
                raise ValueError('enabled pairs require distinct local particle IDs')
            key = (first, second) if first < second else (second, first)
            if key in seen:
                raise ValueError('duplicate undirected pair')
            seen.add(key)
    scalars = np.asarray((smoothing_length, diffusivity, gradient_threshold), np.float32)
    if scalars.shape != (3,) or not np.isfinite(scalars).all() or scalars[0] <= 0 or min(scalars[1:]) < 0:
        raise ValueError('expected positive radius and nonnegative diffusivity and threshold')
    coefficients = [np.broadcast_to(np.asarray(value, np.float32), (nenv,))
                    for value in (tension, temperature_slope, concentration_slope, dt)]
    if not np.isfinite(coefficients).all() or any(step < 0 for step in coefficients[-1]):
        raise ValueError('expected finite coefficients and nonnegative dt')
    radius, diffusion, threshold = (np.broadcast_to(value, (nenv,)) for value in scalars)
    if not count:
        particles = [np.zeros((nenv, 1, *value.shape[2:]), value.dtype) for value in particles]
        valid = np.zeros((nenv, 1), bool)
    if not flags.shape[1]:
        pair, flags = np.zeros((nenv, 1, 2), np.int32), np.zeros((nenv, 1), bool)
    arrays = (*particles, radius, diffusion, *coefficients, valid, pair, flags, threshold)
    return SimpleNamespace(nenv=nenv, **dict(zip(BINDING.reads, arrays, strict=True)))


def _launch(kernel, data, execute, count, slots):
    width = 128 * kernel.G
    shapes = [(count,), (count,), (slots, 2), (count,), (count, 3), (count,), (count, 3),
              (count,), (count,), (count, 3), (slots, 2, 3), (count, 3), (count, 3), (count, 3)]
    result = {name: np.empty((data.nenv, *shape), bool if name == 'interface' else np.float32)
              for name, shape in zip(kernel.writes, shapes, strict=True)}
    for batch, args in enumerate(kernel.batches(data)):
        start = batch * width
        for name, tile in zip(kernel.writes, execute(*args), strict=True):
            target = result[name][start:start + width]
            target[:] = tile.reshape(width, -1, *target.shape[2:])[:len(target), :target.shape[1]]
    return result


def run(pos, vel, mass, density, material, temperature, concentration, smoothing_length, diffusivity,
        tension, temperature_slope, concentration_slope, dt, valid, pair, pair_valid, *, gradient_threshold=0, G=1):
    data = _prepare(pos, vel, mass, density, material, temperature, concentration, smoothing_length, diffusivity,
                    tension, temperature_slope, concentration_slope, dt, valid, pair, pair_valid,
                    gradient_threshold=gradient_threshold)
    kernel = build(G=G, nparticle=data.mass.shape[1], nslot=data.pair.shape[1])
    return _launch(kernel, data, kernel.simulate_batch, np.shape(pos)[1], np.shape(pair)[1])
