"""Runtime SPH thermal ghosts and simultaneous fluid/wall heat exchange."""

from math import isfinite, pi
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import _release, emit_dot3
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding('sph_wall_heat', (
    'pos', 'temperature', 'heat_capacity', 'volume', 'valid', 'boundary_pos', 'boundary_volume',
    'boundary_valid', 'wall_id', 'wall_temperature', 'wall_capacity', 'wall_conductivity', 'wall_mode',
    'wall_valid', 'pair', 'pair_valid', 'smoothing_length', 'dt', 'external_heat'), (
    'ghost_temperature', 'pair_heat', 'fluid_heat', 'wall_heat', 'temperature', 'wall_temperature', 'external_heat'))
_INT = {'valid', 'boundary_valid', 'wall_id', 'wall_mode', 'wall_valid', 'pair', 'pair_valid'}
_WIDTHS = {'pos': 3, 'boundary_pos': 3, 'pair': 2}


def _input_rows(particles, samples, walls, slots):
    return [particles] * 5 + [samples] * 4 + [walls] * 5 + [slots] * 2 + [1, 1, walls]


def _vector(cx, op, dst, left, right):
    cx.ops.append((op, dst.ref(), left.ref(), right if isinstance(right, int) else right.ref()))
    cx.instructions['Vector'] += 1


def execute_ops(slots, ops):
    for op, dest, left, right in ops:
        if op == 'equals_id':
            nisa.tensor_scalar(dst=_conv._view(slots, dest), data=_conv._view(slots, left),
                               op0=nl.equal, operand0=right, engine=nisa.vector_engine)
        elif op == 'match_rows':
            dst = _conv._view(slots, dest)
            nisa.tensor_tensor(dst=dst, data1=_conv._view(slots, left), op=nl.equal,
                               data2=_conv._view(slots, right).broadcast(2, dst.shape[2]), engine=nisa.vector_engine)
        elif op == 'route':
            dst = _conv._view(slots, dest)
            mask = _conv._view(slots, right).view(nl.uint32)
            nisa.tensor_copy_predicated(dst=dst, src=_conv._view(slots, left).broadcast(2, dst.shape[2]),
                                        predicate=mask.broadcast(3, dst.shape[3]))
        else:
            _conv.execute_ops(slots, ((op, dest, left, right),))


def _gather(cx, ids, *sources):
    outputs = [cx.temp(ids.shape[0], src.shape[1], cx.dtypes[src.slot]) for src in sources]
    for dst in outputs:
        cx.issue('fill', dst, dst, 0)
    mask = cx.temp(*ids.shape)
    for index in range(sources[0].shape[0]):
        _vector(cx, 'equals_id', mask, ids, index)
        for src, dst in zip(sources, outputs, strict=True):
            _vector(cx, 'route', dst, src.rows(index, 1), mask)
    cx.release(mask)
    return outputs


def _reduce(cx, dst, ids, values, operation='add'):
    """Accumulate in slot order across all destinations, including repeated endpoints."""
    ordinal = cx.temp(*dst.shape, nl.int32)
    for index in range(dst.shape[0]):
        row = ordinal.rows(index, 1)
        cx.issue('fill', row, row, index)
    initial = -float('inf') if operation == 'max' else 0.
    cx.issue('fill', dst, dst, initial)
    match, term = cx.temp(*dst.shape), cx.temp(*dst.shape)
    for slot in range(ids.shape[0]):
        _vector(cx, 'match_rows', match, ordinal, ids.rows(slot, 1))
        cx.issue('fill', term, term, initial)
        _vector(cx, 'route', term, values.rows(slot, 1), match)
        if operation == 'max':
            cx.issue('greater', match, term, dst)
            cx.issue('copy_if', dst, term, match)
        else:
            cx.issue(operation, dst, dst, term)
    _release(cx, ordinal, match, term)


def _ghost(cx, sample, weight, fluid_temp, wall_temp, mode):
    ghost = cx.fields['ghost_temperature']
    total, origin, moment = (cx.temp(*ghost.shape) for _ in range(3))
    _reduce(cx, total, sample, weight)
    inactive = cx.binary('le', weight, 0.)
    negative = cx.binary('fill', weight, -float('inf'))
    candidate = cx.select(inactive, negative, fluid_temp)
    _reduce(cx, origin, sample, candidate, 'max')
    _release(cx, negative, candidate)
    empty = cx.binary('le', total, 0.)
    zero = cx.binary('fill', total, 0.)
    cx.issue('copy_if', origin, zero, empty)
    center, = _gather(cx, sample, origin)
    delta = cx.binary('sub', fluid_temp, center)
    cx.issue('mul', delta, delta, weight)
    _reduce(cx, moment, sample, delta)
    _release(cx, inactive, center, delta)
    one = cx.binary('fill', total, 1.)
    cx.issue('copy_if', total, one, empty)
    mean = emit_div(cx, moment, total)
    cx.issue('add', mean, mean, origin)
    _release(cx, total, one, moment, origin)
    cx.issue('scale', ghost, wall_temp, 2.)
    cx.issue('sub', ghost, ghost, mean)
    insulated = cx.binary('lt', mode, 1)
    cx.issue('copy_if', ghost, mean, insulated)
    cx.issue('copy_if', ghost, zero, empty)
    _release(cx, zero, empty, insulated, mean)


def _advance(cx, state, heat, capacity, enabled):
    nonzero = cx.temp(*heat.shape)
    _vector(cx, 'equals_id', nonzero, heat, 0)
    cx.issue('lt', nonzero, nonzero, 1.)
    cx.issue('mul', nonzero, nonzero, enabled)
    if capacity is not None:
        safe = cx.select(nonzero, capacity, 1.)
        change = emit_div(cx, heat, safe)
        cx.release(safe)
    else:
        change = heat
    updated = cx.binary('add', state, change)
    cx.issue('copy_if', state, updated, nonzero)
    _release(cx, updated, nonzero)
    if capacity is not None:
        cx.release(change)


def emit(cx, model, constants):
    fields = cx.fields
    particle, sample = fields['pair'].cols(0), fields['pair'].cols(1)
    pos, temp, volume, valid = _gather(cx, particle, fields['pos'], fields['temperature'], fields['volume'],
                                       fields['valid'])
    boundary, size, enabled, owner = _gather(cx, sample, fields['boundary_pos'], fields['boundary_volume'],
                                              fields['boundary_valid'], fields['wall_id'])
    wall_temp, mode, conductivity, wall_valid = _gather(cx, fields['wall_id'], fields['wall_temperature'],
                                                       fields['wall_mode'], fields['wall_conductivity'],
                                                       fields['wall_valid'])
    active = cx.binary('mul', fields['pair_valid'], valid)
    cx.issue('mul', active, active, enabled)
    cx.issue('mul', wall_valid, wall_valid, fields['boundary_valid'])
    live, = _gather(cx, sample, wall_valid)
    cx.issue('mul', active, active, live)
    _release(cx, valid, enabled, live, wall_valid)
    cx.issue('sub', pos, pos, boundary)
    squared = emit_dot3(cx, pos, pos)
    _release(cx, pos, boundary)
    positive = cx.binary('ge', squared, 2.**-149)
    safe = cx.select(positive, squared, 1.)
    inverse = emit_rsqrt(cx, safe)
    cx.issue('mul', squared, squared, inverse)
    _release(cx, positive, safe, inverse)
    radius = fields['smoothing_length']
    gap = cx.binary('fill', squared, 1.)
    cx.issue('mul_rows', gap, gap, radius)
    cx.issue('sub', gap, gap, squared)
    cx.issue('fill', squared, squared, 0.)
    cx.issue('greater', squared, gap, squared)
    cx.issue('mul', active, active, squared)
    cx.issue('fill', squared, squared, 0.)
    cx.issue('copy_if', squared, temp, active)
    cx.release(temp)
    temp = squared
    cx.issue('mul', gap, gap, volume)
    weight = cx.select(active, gap, 0.)
    _release(cx, gap, volume)
    _ghost(cx, sample, weight, temp, wall_temp, mode)
    cx.release(wall_temp)
    ghost, coefficient, exchange = _gather(cx, sample, fields['ghost_temperature'], conductivity, mode)
    _release(cx, conductivity, mode)
    cx.issue('ge', exchange, exchange, 1)
    cx.issue('mul', active, active, exchange)
    cx.issue('sub', ghost, ghost, temp)
    cx.issue('mul', coefficient, coefficient, size)
    cx.issue('mul', coefficient, coefficient, weight)
    _release(cx, exchange, temp, size, weight)
    cube = cx.binary('mul', radius)
    cx.issue('mul', cube, cube, radius)
    cx.issue('mul', cube, cube)
    factor = cx.binary('fill', radius, 45 / pi)
    scale = emit_div(cx, factor, cube)
    cx.issue('mul_rows', coefficient, coefficient, scale)
    cx.issue('mul_rows', coefficient, coefficient, fields['dt'])
    cx.issue('mul', coefficient, coefficient, ghost)
    cx.issue('scale', coefficient, coefficient, .5)
    pair_heat = fields['pair_heat']
    cx.issue('fill', pair_heat, pair_heat, 0.)
    cx.issue('copy_if', pair_heat, coefficient, active)
    _release(cx, factor, cube, scale, ghost, coefficient, active)
    _reduce(cx, fields['fluid_heat'], particle, pair_heat)
    _reduce(cx, fields['wall_heat'], owner, pair_heat, 'sub')
    cx.release(owner)
    _advance(cx, fields['temperature'], fields['fluid_heat'], fields['heat_capacity'], fields['valid'])
    mask = cx.temp(*fields['wall_heat'].shape)
    for kind, state, capacity in ((2, 'wall_temperature', fields['wall_capacity']), (1, 'external_heat', None)):
        _vector(cx, 'equals_id', mask, fields['wall_mode'], kind)
        cx.issue('mul', mask, mask, fields['wall_valid'])
        _advance(cx, fields[state], fields['wall_heat'], capacity, mask)
    cx.release(mask)


def build(nparticle, nsample, nwall, nslot, G=1):
    if any(type(size) is not int or size < 1 for size in (nparticle, nsample, nwall, nslot)):
        raise ValueError('expected positive physical capacities')
    cx = _conv.Context(G)
    rows = _input_rows(nparticle, nsample, nwall, nslot) + [nsample, nslot, nparticle, nwall]
    for name, count in zip(BINDING.reads + BINDING.writes[:4], rows, strict=True):
        cx.fields[name] = cx.temp(count, _WIDTHS.get(name, 1), nl.int32 if name in _INT else nl.float32)
    emit(cx, None, ())
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(pos, temperature, heat_capacity, volume, valid, boundary_pos, boundary_volume, boundary_valid,
               wall_id, wall_temperature, wall_capacity, wall_conductivity, wall_mode, wall_valid, pair,
               pair_valid, smoothing_length, dt, external_heat):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, source in enumerate((pos, temperature, heat_capacity, volume, valid, boundary_pos,
                                        boundary_volume, boundary_valid, wall_id, wall_temperature, wall_capacity,
                                        wall_conductivity, wall_mode, wall_valid, pair, pair_valid, smoothing_length,
                                        dt, external_heat)):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    types = tuple(np.int32 if name in _INT else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(types)], types)


def _prepare(pos, temperature, heat_capacity, volume, valid, boundary_pos, boundary_volume, boundary_valid,
             wall_id, wall_temperature, wall_capacity, wall_conductivity, wall_mode, wall_valid, pair, pair_valid,
             smoothing_length, dt, external_heat=None, *, G=1):
    inputs = locals().copy()
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.dtype != np.float32 or pos.shape[2] != 3:
        raise ValueError('expected float32 pos (E,N,3)')
    nenv, particles = pos.shape[:2]
    sizes = []
    for value, tail in ((boundary_pos, (3,)), (wall_temperature, ()), (pair, (2,))):
        array = np.asarray(value)
        if array.ndim != 2 + len(tail) or array.shape[0] != nenv or array.shape[2:] != tail:
            raise ValueError('expected boundary_pos (E,B,3), wall_temperature (E,W), pair (E,P,2)')
        sizes.append(array.shape[1])
    samples, walls, slots = sizes
    radius = np.asarray(smoothing_length, np.float32)
    step = np.asarray(dt, np.float32)
    if radius.shape or not isfinite(radius) or radius <= 0:
        raise ValueError('expected positive finite smoothing_length')
    if step.shape not in ((), (nenv,)) or any(not isfinite(value) or value < 0 for value in step.flat):
        raise ValueError('expected nonnegative finite dt scalar or (E,)')
    inputs.update(smoothing_length=np.broadcast_to(radius, (nenv,)), dt=np.broadcast_to(step, (nenv,)))
    if external_heat is None:
        inputs['external_heat'] = np.zeros((nenv, walls), np.float32)
    data = SimpleNamespace(nenv=nenv)
    counts = _input_rows(particles, samples, walls, slots)
    for name, count in zip(BINDING.reads, counts, strict=True):
        dtype = None if name in _INT else np.float32
        array = np.asarray(inputs[name], bool if name.endswith('valid') else dtype)
        if name in ('pair', 'wall_id', 'wall_mode') and array.dtype.kind not in 'iu':
            raise ValueError(f'expected integer {name}')
        shape = (nenv, count)
        if name in _WIDTHS:
            shape += (_WIDTHS[name],)
        elif name in ('dt', 'smoothing_length'):
            shape = (nenv,)
        if array.shape != shape:
            raise ValueError(f'expected {name} {shape}')
        if not count:
            array = np.zeros((nenv, 1, *shape[2:]), array.dtype)
        setattr(data, name, array)
    for particle, sample in data.pair[data.pair_valid]:
        if not (0 <= particle < particles and 0 <= sample < samples):
            raise ValueError('pair endpoint out of range')
    if any(not 0 <= owner < walls for owner in data.wall_id[data.boundary_valid]):
        raise ValueError('wall_id out of range')
    if any(mode not in (0, 1, 2) for mode in data.wall_mode[data.wall_valid]):
        raise ValueError('unknown wall_mode')
    for values, mask in ((data.heat_capacity, data.valid), (data.volume, data.valid),
                         (data.boundary_volume, data.boundary_valid),
                         (data.wall_capacity, data.wall_valid & (data.wall_mode == 2))):
        if any(not isfinite(value) or value <= 0 for value in values[mask]):
            raise ValueError('expected positive finite volumes and capacities')
    if any(not isfinite(value) or value < 0 for value in data.wall_conductivity[data.wall_valid]):
        raise ValueError('expected nonnegative finite conductivity')
    kernel = build(*(max(1, size) for size in (particles, samples, walls, slots)), G=G)
    return kernel, data, (samples, slots, particles, walls, particles, walls, walls)


def sph_wall_heat(pos, temperature, heat_capacity, volume, valid, boundary_pos, boundary_volume, boundary_valid,
                  wall_id, wall_temperature, wall_capacity, wall_conductivity, wall_mode, wall_valid, pair,
                  pair_valid, smoothing_length, dt, external_heat=None, *, G=1):
    """Launch float32 batches and return the seven logical fields without padding."""
    kernel, data, counts = _prepare(pos, temperature, heat_capacity, volume, valid, boundary_pos, boundary_volume,
                                    boundary_valid, wall_id, wall_temperature, wall_capacity, wall_conductivity,
                                    wall_mode, wall_valid, pair, pair_valid, smoothing_length, dt, external_heat, G=G)
    result = {name: np.empty((data.nenv, count), np.float32)
              for name, count in zip(kernel.writes, counts, strict=True)}
    width = 128 * G
    for batch, args in enumerate(kernel.batches(data)):
        for target, output in zip(result.values(), kernel.simulate_batch(*args), strict=True):
            chunk = target[batch * width:(batch + 1) * width]
            chunk[:] = output.reshape(width, -1)[:len(chunk), :target.shape[1]]
    return result
