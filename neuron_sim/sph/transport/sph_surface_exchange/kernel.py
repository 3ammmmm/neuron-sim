"""SPH surface exchange over runtime unordered pair slots."""

from math import pi
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import _release, emit_dot3
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding('sph_surface_exchange',
                  ('pos', 'mass', 'density', 'temperature', 'heat_capacity', 'valid', 'boundary', 'pair',
                   'pair_valid', 'smoothing_length', 'ambient_temperature', 'convection_coefficient',
                   'emissivity', 'dt', 'gradient_threshold'),
                  ('gradient', 'isolated', 'surface', 'covered', 'exposed', 'area', 'convection_rate',
                   'radiation_rate', 'heat_rate', 'heat', 'external_heat', 'temperature'))


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, source, _ = instruction
        if kind == 'sum_rows':
            nisa.tensor_reduce(dst=_conv._view(slots, dest), data=_conv._view(slots, source),
                               axis=(2, 3), op=nl.add, engine=nisa.vector_engine)
        elif kind == 'log':
            nisa.activation(dst=_conv._view(slots, dest), data=_conv._view(slots, source), op=nl.log)
        else:
            _conv.execute_ops(slots, (instruction,))


def _sum(cx, dest, source):
    cx.ops.append(('sum_rows', dest.ref(), source.ref(), None))
    cx.instructions['Vector'] += 1


def _sphere(cx, volume, isolated):
    squared = cx.binary('mul', volume)
    cx.issue('scale', squared, squared, 36 * pi)
    argument = cx.select(isolated, squared, 1.)
    cx.release(squared)
    root = cx.temp(*volume.shape)
    cx.ops.append(('log', root.ref(), argument.ref(), None))
    cx.instructions['Scalar'] += 1
    cx.issue('scale', root, root, 1 / 3)
    cx.issue('exp', root, root)
    square = cx.binary('mul', root)
    quotient = emit_div(cx, argument, square)
    cx.issue('add', root, root)
    cx.issue('add', root, root, quotient)
    cx.issue('scale', root, root, 1 / 3)
    _release(cx, argument, square, quotient)
    return root


def _particles(cx, fields):
    present = cx.binary('copy', fields['valid'])
    pos = fields['pos']
    for axis in range(3):
        magnitude = cx.binary('mask_bits', pos.cols(axis), 0x7fffffff)
        cx.issue('lt', magnitude, magnitude, float('inf'))
        cx.issue('mul', present, present, magnitude)
        cx.release(magnitude)
    wall = cx.select(fields['boundary'], present, 0.)
    fluid = cx.binary('sub', present, wall)
    zero = cx.binary('fill', fluid, 0.)
    for name in ('mass', 'density', 'heat_capacity', 'temperature'):
        value = fields[name]
        good = cx.binary('lt', value, float('inf'))
        lower = cx.binary('ge', value, 0.) if name == 'temperature' else cx.binary('greater', value, zero)
        cx.issue('mul', fluid, fluid, good)
        cx.issue('mul', fluid, fluid, lower)
        _release(cx, good, lower)
    clean = cx.binary('fill', pos, 0.)
    for axis in range(3):
        cx.issue('copy_if', clean.cols(axis), pos.cols(axis), present)
    mass = cx.select(fluid, fields['mass'], 0.)
    density = cx.select(fluid, fields['density'], 1.)
    volume = emit_div(cx, mass, density)
    _release(cx, present, mass, density, zero)
    return clean, volume, fluid, wall


def _routes(cx, pair, enabled, count):
    size = enabled.shape[0]
    ids = cx.temp(2 * size, 1)
    for end in range(2):
        part = ids.rows(end * size, size)
        cx.issue('fill', part, part, -1.)
        endpoint = cx.binary('copy', pair.cols(end))
        cx.issue('copy_if', part, endpoint, enabled)
        cx.release(endpoint)
    routes = []
    for index in range(count):
        match = cx.binary('offset', ids, -float(index))
        cx.issue('mul', match, match)
        cx.issue('lt', match, match, .5)
        routes.append(match)
    cx.release(ids)
    return routes


def _gather(cx, routes, field):
    result = cx.binary('mul_rows', routes[0], field.rows(0, 1))
    for index, route in enumerate(routes[1:], 1):
        term = cx.binary('mul_rows', route, field.rows(index, 1))
        cx.issue('add', result, result, term)
        cx.release(term)
    return result


def _opposite(cx, value):
    size = value.shape[0] // 2
    other = cx.temp(*value.shape)
    for end in range(2):
        cx.issue('copy', other.rows(end * size, size), value.rows((1 - end) * size, size))
    cx.release(value)
    return other


def _scatter(cx, routes, value, dest):
    for index, route in enumerate(routes):
        term = cx.binary('mul', route, value)
        _sum(cx, dest.rows(index, 1), term)
        cx.release(term)


def _surface(cx, fields, pos, volume, fluid, wall):
    count = volume.shape[0]
    routes = _routes(cx, fields['pair'], fields['pair_valid'], count)
    delta = cx.temp(routes[0].shape[0], 3)
    for axis in range(3):
        center = _gather(cx, routes, pos.cols(axis))
        other = _opposite(cx, cx.binary('copy', center))
        cx.issue('sub', delta.cols(axis), other, center)
        _release(cx, center, other)
    distance = emit_dot3(cx, delta, delta)
    radius = fields['smoothing_length']
    radius2 = cx.binary('mul', radius)
    radius5 = cx.binary('mul', radius2)
    cx.issue('mul', radius5, radius5, radius)
    inverse = emit_recip(cx, radius2)
    scale = emit_recip(cx, radius5)
    cx.issue('scale', scale, scale, 945 / (32 * pi))
    ones = cx.binary('fill', distance, 1.)
    inside = cx.binary('mul_rows', ones, radius2)
    cx.issue('greater', inside, inside, distance)
    active = _gather(cx, routes, fluid)
    cx.issue('mul', inside, inside, active)
    neighbor = _opposite(cx, active)
    cx.issue('mul', neighbor, neighbor, inside)
    blocker = _opposite(cx, _gather(cx, routes, wall))
    cx.issue('mul', blocker, blocker, inside)
    cx.issue('mul_rows', distance, distance, inverse)
    cx.issue('sub', distance, ones, distance)
    cx.issue('mul', distance, distance)
    weight = _opposite(cx, _gather(cx, routes, volume))
    cx.issue('mul_rows', weight, weight, scale)
    cx.issue('mul', weight, weight, distance)
    _release(cx, distance, radius2, radius5, inverse, scale, ones, inside)
    masked = cx.select(neighbor, weight, 0.)
    isolated = cx.temp(count, 1)
    _scatter(cx, routes, neighbor, isolated)
    cx.issue('lt', isolated, isolated, .5)
    cx.issue('mul', isolated, isolated, fluid)
    _release(cx, neighbor, weight)
    gradient = cx.temp(count, 3)
    local = cx.temp(*delta.shape)
    for axis in range(3):
        term = cx.binary('mul', masked, delta.cols(axis))
        _scatter(cx, routes, term, gradient.cols(axis))
        cx.release(term)
        component = _gather(cx, routes, gradient.cols(axis))
        cx.issue('copy', local.cols(axis), component)
        cx.release(component)
    dot = emit_dot3(cx, local, delta)
    _release(cx, masked, local, delta)
    cx.issue('lt', dot, dot, 0.)
    alone = _gather(cx, routes, isolated)
    cx.issue('add', dot, dot, alone)
    cx.issue('mul', dot, dot, blocker)
    covered = cx.temp(count, 1)
    _scatter(cx, routes, dot, covered)
    cx.issue('ge', covered, covered, .5)
    _release(cx, alone, dot, blocker, *routes)
    length = emit_dot3(cx, gradient, gradient)
    zero = cx.binary('lt', length, 2.**-126)
    one = cx.binary('fill', length, 1.)
    safe = cx.select(zero, one, length)
    reciprocal = emit_rsqrt(cx, safe)
    cx.issue('mul', length, length, reciprocal)
    threshold = cx.binary('mul_rows', one, fields['gradient_threshold'])
    surface = cx.binary('greater', length, threshold)
    cx.issue('add', surface, surface, isolated)
    cx.issue('mul', covered, covered, surface)
    exposed = cx.binary('sub', surface, covered)
    _release(cx, zero, one, safe, reciprocal, threshold)
    sphere = _sphere(cx, volume, isolated)
    cx.issue('mul', length, length, volume)
    cx.issue('copy_if', length, sphere, isolated)
    area = cx.select(exposed, length, 0.)
    _release(cx, sphere, length)
    return gradient, isolated, surface, covered, exposed, area


def emit(cx, model=None, constants=()):
    fields = cx.fields
    pos, volume, fluid, wall = _particles(cx, fields)
    geometry = _surface(cx, fields, pos, volume, fluid, wall)
    _release(cx, pos, volume, fluid, wall)
    exposed, area = geometry[-2:]
    ones = cx.binary('fill', area, 1.)
    ambient = cx.binary('mul_rows', ones, fields['ambient_temperature'])
    old = cx.select(exposed, fields['temperature'], ambient)
    diff = cx.binary('sub', ambient, old)
    convection = cx.binary('mul_rows', area, fields['convection_coefficient'])
    cx.issue('mul', convection, convection, diff)
    radiation = cx.binary('mul_rows', area, fields['emissivity'])
    cx.issue('scale', radiation, radiation, 5.670374419e-8)
    cx.issue('mul', radiation, radiation, diff)
    cx.issue('add', diff, ambient, old)
    cx.issue('mul', radiation, radiation, diff)
    cx.issue('mul', ambient, ambient)
    cx.issue('mul', old, old)
    cx.issue('add', ambient, ambient, old)
    cx.issue('mul', radiation, radiation, ambient)
    _release(cx, ones, old, ambient, diff)
    rate = cx.binary('add', convection, radiation)
    heat = cx.binary('mul_rows', rate, fields['dt'])
    total = cx.temp(1, 1)
    _sum(cx, total, heat)
    moving = cx.binary('mask_bits', heat, 0x7fffffff)
    capacity = cx.select(moving, fields['heat_capacity'], 1.)
    change = emit_div(cx, heat, capacity)
    previous = cx.select(moving, fields['temperature'], 0.)
    cx.issue('add', change, previous, change)
    updated = cx.select(moving, change, fields['temperature'])
    _release(cx, moving, capacity, change, previous)
    outputs = [geometry[0]]
    for mask in geometry[1:5]:
        bits = cx.temp(*mask.shape, nl.int32)
        cx.issue('copy', bits, mask)
        cx.release(mask)
        outputs.append(bits)
    return (*outputs, area, convection, radiation, rate, heat, total, updated)


def build(m=None, G=1, *, count=1, slots=1):
    if any(type(size) is not int or size < 1 for size in (count, slots)):
        raise ValueError('positive particle and physical slot counts required')
    if m is not None:
        return m.cache((__name__, G, count, slots), lambda: build(G=G, count=count, slots=slots))
    cx = _conv.Context(G)
    types = []
    for name in BINDING.reads:
        rows = slots if name in ('pair', 'pair_valid') else count if name in BINDING.reads[:7] else 1
        width = 3 if name == 'pos' else 2 if name == 'pair' else 1
        integer = name in ('valid', 'boundary', 'pair', 'pair_valid')
        cx.fields[name] = cx.temp(rows, width, nl.int32 if integer else nl.float32)
        types.append(np.int32 if integer else np.float32)
    indices = tuple(tile.slot for tile in emit(cx))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    cx.instructions['DMA'] = len(types) + len(indices)

    @nki.jit
    def kernel(pos, mass, density, temperature, heat_capacity, valid, boundary, pair, pair_valid,
               smoothing_length, ambient_temperature, convection_coefficient, emissivity, dt, gradient_threshold):
        tiles = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        for idx, source in enumerate((pos, mass, density, temperature, heat_capacity, valid, boundary, pair,
                                      pair_valid, smoothing_length, ambient_temperature, convection_coefficient,
                                      emissivity, dt, gradient_threshold)):
            nisa.dma_copy(dst=tiles[idx], src=source)
        _execute(tiles, ops)
        outputs = []
        for idx in indices:
            output = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=tiles[idx])
            outputs.append(output)
        return tuple(outputs)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(types)], tuple(types))


def bind(pos, mass, density, temperature, heat_capacity, valid, boundary, pair, pair_valid, smoothing_length,
         ambient_temperature, convection_coefficient, emissivity, dt, *, gradient_threshold=0):
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype != np.float32:
        raise ValueError('expected float32 pos (env, particle, 3)')
    nenv, count = pos.shape[:2]
    data = SimpleNamespace(nenv=nenv, pos=pos)
    particles = mass, density, temperature, heat_capacity, valid, boundary
    for name, value in zip(BINDING.reads[1:7], particles, strict=True):
        array = np.asarray(value, bool if name in ('valid', 'boundary') else np.float32)
        if array.shape != (nenv, count):
            raise ValueError('particle fields must match pos')
        setattr(data, name, array)
    pair, enabled = np.asarray(pair), np.asarray(pair_valid, bool)
    if (enabled.ndim != 2 or len(enabled) != nenv or pair.shape != (*enabled.shape, 2)
            or pair.dtype.kind not in 'iu'):
        raise ValueError('expected integer pair (env, slot, 2) and pair_valid (env, slot)')
    ends = pair[enabled]
    if np.any(ends < 0) or np.any(ends >= count) or np.any(ends[:, 0] == ends[:, 1]):
        raise ValueError('enabled pairs require distinct local particle IDs')
    data.pair = pair if enabled.shape[1] else np.zeros((nenv, 1, 2), np.int32)
    data.pair_valid = enabled if enabled.shape[1] else np.zeros((nenv, 1), bool)
    values = smoothing_length, ambient_temperature, convection_coefficient, emissivity, dt, gradient_threshold
    for name, value in zip(BINDING.reads[9:], values, strict=True):
        array = np.asarray(value, np.float32)
        scalar = name in ('smoothing_length', 'gradient_threshold')
        if (array.shape not in ((), (nenv,)) or (scalar and array.ndim) or not np.isfinite(array).all()
                or np.any(array < 0) or (name == 'smoothing_length' and array <= 0)
                or (name == 'emissivity' and np.any(array > 1))):
            raise ValueError(f'invalid {name}')
        setattr(data, name, np.broadcast_to(array, (nenv,)))
    return data


def run(*args, G=1, **kwargs):
    data = bind(*args, **kwargs)
    nenv, count = data.mass.shape
    result = {}
    for name in BINDING.writes:
        shape = (nenv,) if name == 'external_heat' else data.pos.shape if name == 'gradient' else data.mass.shape
        result[name] = np.zeros(shape, bool if name in BINDING.writes[1:5] else np.float32)
    if count and nenv:
        kernel = build(G=G, count=count, slots=data.pair.shape[1])
        for start, batch in zip(range(0, nenv, 128 * G), kernel.batches(data), strict=True):
            for target, value in zip(result.values(), kernel.simulate_batch(*batch), strict=True):
                chunk = target[start:start + 128 * G]
                chunk[:] = value.reshape(128 * G, *target.shape[1:])[:len(chunk)]
    return result


sph_surface_exchange = run
