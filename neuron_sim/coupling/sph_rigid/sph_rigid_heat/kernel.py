"""Runtime SPH sample addressing and capacity-limited two-sided heat exchange."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding('sph_rigid_heat', (
    'pos', 'volume', 'temperature', 'conductivity', 'heat_capacity', 'valid',
    'boundary_local', 'boundary_volume', 'boundary_valid', 'body_id', 'xpos', 'xquat',
    'body_temperature', 'body_conductivity', 'body_heat_capacity', 'pair', 'pair_valid',
    'smoothing_length', 'dt', 'fixed'), (
    'boundary_pos', 'pair_heat', 'heat', 'body_heat', 'fixed_heat', 'temperature', 'body_temperature'))
_FLAGS = ('valid', 'boundary_valid', 'pair_valid', 'fixed')
_INT = (*_FLAGS, 'body_id', 'pair')


def _layout(particles, samples, bodies, slots):
    fields = {}
    for rows, names in ((particles, ('volume', 'temperature', 'conductivity', 'heat_capacity', 'valid', 'heat')),
                        (samples, ('boundary_volume', 'boundary_valid', 'body_id')),
                        (bodies, ('body_temperature', 'body_conductivity', 'body_heat_capacity', 'fixed',
                                  'body_heat', 'fixed_heat')),
                        (slots, ('pair_valid', 'pair_heat'))):
        fields.update(dict.fromkeys(names, (rows, 1)))
    fields.update(pos=(particles, 3), boundary_local=(samples, 3), boundary_pos=(samples, 3),
                  xpos=(bodies, 3), xquat=(bodies, 4), pair=(slots, 2), smoothing_length=(1, 1), dt=(1, 1))
    return fields


def _execute(slots, ops):
    for op, dest, left, right in ops:
        if op == 'match':
            nisa.tensor_scalar(dst=_conv._view(slots, dest), data=_conv._view(slots, left),
                               op0=nl.equal, operand0=right, engine=nisa.vector_engine)
        elif op == 'route':
            dst = _conv._view(slots, dest)
            src = _conv._view(slots, left)
            if src.shape[2] == 1:
                src = src.broadcast(2, dst.shape[2])
            mask = _conv._view(slots, right).view(nl.uint32)
            nisa.tensor_copy_predicated(dst=dst, src=src, predicate=mask.broadcast(3, dst.shape[3]))
        else:
            _conv.execute_ops(slots, ((op, dest, left, right),))


def _route(cx, dest, source, mask):
    cx.ops.append(('route', dest.ref(), source.ref(), mask.ref()))
    cx.instructions['Vector'] += 1


def _zeros(cx, rows, width=1, dtype=nl.float32):
    tile = cx.temp(rows, width, dtype)
    cx.issue('fill', tile, tile, 0)
    return tile


def _masked(cx, source, enabled):
    result = _zeros(cx, *source.shape)
    _route(cx, result, source, enabled)
    return result


def _matches(cx, index, count):
    masks = []
    for row in range(count):
        mask = cx.temp(*index.shape, nl.int32)
        cx.ops.append(('match', mask.ref(), index.ref(), row))
        cx.instructions['Vector'] += 1
        masks.append(mask)
    return masks


def _gather(cx, masks, source):
    result = _zeros(cx, masks[0].shape[0], source.shape[1], cx.dtypes[source.slot])
    for row, mask in enumerate(masks):
        _route(cx, result, source.rows(row, 1), mask)
    return result


def _sum(cx, masks, values, output, operation='add'):
    for row, mask in enumerate(masks):
        terms = cx.select(mask, values, 0.)
        total = output.rows(row, 1)
        cx.issue('fill', total, total, 0.)
        for slot in range(values.shape[0]):
            cx.issue(operation, total, total, terms.rows(slot, 1))
        cx.release(terms)


def _finite(cx, value):
    bits = cx.binary('mask_bits', value, 0x7f800000)
    cx.issue('lt', bits, bits, float('inf'))
    if value.shape[1] == 1:
        return bits
    result = cx.temp(value.shape[0], 1)
    cx.issue('min_cols', result, bits)
    cx.release(bits)
    return result


def _combine(cx, mask, *parts):
    for part in parts:
        cx.issue('mul', mask, mask, part)
        cx.release(part)
    return mask


def _positive(cx, value):
    zero = _zeros(cx, value.shape[0])
    positive = cx.binary('greater', value, zero)
    cx.release(zero)
    return _combine(cx, positive, _finite(cx, value))


def _boundary(cx, owners):
    fields = cx.fields
    local = fields['boundary_local']
    center = _gather(cx, owners, fields['xpos'])
    quat = _gather(cx, owners, fields['xquat'])
    magnitude = cx.binary('mask_bits', quat, 0x7fffffff)
    norm = cx.temp(local.shape[0], 1)
    cx.issue('sum_cols', norm, magnitude)
    cx.release(magnitude)
    zero = _zeros(cx, local.shape[0])
    pose = _combine(cx, cx.binary('greater', norm, zero), _finite(cx, quat), _finite(cx, local), _finite(cx, center))
    cx.release(norm)
    cx.release(zero)
    enabled = cx.select(fields['boundary_valid'], pose, 0.)
    cx.release(pose)
    rotation = _masked(cx, quat, enabled)
    point = _masked(cx, local, enabled)
    matrix = _math.emit_quat_to_mat(cx, rotation)
    offset = _math.emit_mat_vec(cx, matrix, point)
    dest = fields['boundary_pos']
    cx.issue('fill', dest, dest, 0.)
    _route(cx, dest, center, enabled)
    cx.issue('add', dest, dest, offset)
    for tile in (matrix, offset, center, quat, rotation, point):
        cx.release(tile)
    return _combine(cx, enabled, _positive(cx, fields['boundary_volume']))


def _kernel_weight(cx, delta):
    squared = _math.emit_dot3(cx, delta, delta)
    positive = _positive(cx, squared)
    safe = cx.select(positive, squared, 1.)
    distance = emit_rsqrt(cx, safe)
    cx.issue('mul', distance, distance, squared)
    radius = cx.fields['smoothing_length']
    expanded = cx.binary('fill', distance, 1.)
    cx.issue('mul_rows', expanded, expanded, radius)
    inside = cx.binary('greater', expanded, distance)
    cx.issue('sub', expanded, expanded, distance)
    weight = cx.select(inside, expanded, 0.)
    cube = cx.binary('mul', radius, radius)
    cx.issue('mul', cube, cube, radius)
    cx.issue('mul', cube, cube, cube)
    factor = cx.binary('fill', radius, 45. / np.pi)
    scale = emit_div(cx, factor, cube)
    cx.issue('mul_rows', weight, weight, scale)
    for tile in (squared, positive, safe, distance, expanded, inside, cube, factor, scale):
        cx.release(tile)
    return weight


def _endpoint(cx, prefix):
    fields = cx.fields
    temp, cond, capacity = (fields[prefix + name] for name in ('temperature', 'conductivity', 'heat_capacity'))
    active = _combine(cx, _finite(cx, temp), _positive(cx, cond), _positive(cx, capacity))
    if not prefix:
        _combine(cx, active, _finite(cx, fields['pos']), _positive(cx, fields['volume']))
        valid = cx.select(fields['valid'], active, 0.)
        cx.release(active)
        active = valid
    return active, cx.select(active, temp, 0.), cx.select(active, cond, 1.), cx.select(active, capacity, 1.)


def _load(cx, masks, weight, capacity, free):
    total = cx.temp(*capacity.shape)
    _sum(cx, masks, weight, total)
    load = emit_div(cx, total, capacity)
    cx.issue('mul', load, load, free)
    result = _gather(cx, masks, load)
    cx.release(total)
    cx.release(load)
    return result


def _commit(cx, masks, capacity, free, prefix):
    fields = cx.fields
    heat = fields[prefix + 'heat']
    _sum(cx, masks, fields['pair_heat'], heat, 'sub' if prefix else 'add')
    if prefix:
        fixed = fields['fixed_heat']
        cx.issue('fill', fixed, fixed, 0.)
        cx.issue('copy_if', fixed, heat, fields['fixed'])
    absolute = cx.binary('mask_bits', heat, 0x7fffffff)
    zero = _zeros(cx, heat.shape[0])
    moving = cx.binary('greater', absolute, zero)
    cx.issue('mul', moving, moving, free)
    update = emit_div(cx, heat, capacity)
    temperature = fields[prefix + 'temperature']
    cx.issue('add', update, update, temperature)
    cx.issue('copy_if', temperature, update, moving)
    for tile in (absolute, zero, moving, update):
        cx.release(tile)


def _weights(cx, particles, samples, bodies, enabled, left_cond, right_cond):
    fields = cx.fields
    position = _gather(cx, particles, fields['pos'])
    delta = _masked(cx, position, enabled)
    boundary = _gather(cx, samples, fields['boundary_pos'])
    cx.issue('sub', delta, delta, boundary)
    kernel = _kernel_weight(cx, delta)
    for tile in (position, delta, boundary):
        cx.release(tile)
    left = _gather(cx, particles, left_cond)
    right = _gather(cx, bodies, right_cond)
    numerator = cx.binary('scale', left, 2.)
    cx.issue('mul', numerator, numerator, right)
    denominator = cx.binary('add', left, right)
    safe = cx.select(enabled, denominator, 1.)
    mean = emit_div(cx, numerator, safe)
    cx.issue('mul_rows', mean, mean, fields['dt'])
    for masks, name in ((particles, 'volume'), (samples, 'boundary_volume')):
        volume = _gather(cx, masks, fields[name])
        _combine(cx, mean, cx.select(enabled, volume, 0.))
        cx.release(volume)
    _combine(cx, mean, kernel)
    for tile in (left, right, numerator, denominator, safe):
        cx.release(tile)
    return mean


def emit(cx, model, constants):
    fields = cx.fields
    owners = _matches(cx, fields['body_id'], fields['xpos'].shape[0])
    usable = _boundary(cx, owners)
    particles = _matches(cx, fields['pair'].cols(0), fields['pos'].shape[0])
    samples = _matches(cx, fields['pair'].cols(1), usable.shape[0])
    ids = _gather(cx, samples, fields['body_id'])
    bodies = _matches(cx, ids, len(owners))
    for tile in (*owners, ids):
        cx.release(tile)
    fluid, left_temp, left_cond, left_capacity = _endpoint(cx, '')
    solid, right_temp, right_cond, right_capacity = _endpoint(cx, 'body_')
    active = _combine(cx, _gather(cx, particles, fluid), _gather(cx, samples, usable), _gather(cx, bodies, solid))
    enabled = cx.select(fields['pair_valid'], active, 0.)
    free = cx.binary('copy', solid)
    zero = _zeros(cx, len(bodies))
    cx.issue('copy_if', free, zero, fields['fixed'])
    weight = _weights(cx, particles, samples, bodies, enabled, left_cond, right_cond)
    for tile in (*samples, usable, left_cond, right_cond, active, enabled, solid, zero):
        cx.release(tile)
    load = _load(cx, particles, weight, left_capacity, fluid)
    body_load = _load(cx, bodies, weight, right_capacity, free)
    cx.issue('add', load, load, body_load)
    limited = cx.binary('ge', load, 1.)
    divisor = cx.select(limited, load, 1.)
    rate = emit_div(cx, weight, divisor)
    difference = _gather(cx, bodies, right_temp)
    old = _gather(cx, particles, left_temp)
    cx.issue('sub', difference, difference, old)
    cx.issue('mul', rate, rate, difference)
    cx.issue('fill', fields['pair_heat'], fields['pair_heat'], 0.)
    nonzero = _positive(cx, weight)
    cx.issue('copy_if', fields['pair_heat'], rate, nonzero)
    cx.release(nonzero)
    _commit(cx, particles, left_capacity, fluid, '')
    _commit(cx, bodies, right_capacity, free, 'body_')
    for tile in (*particles, *bodies, fluid, left_temp, left_capacity, right_temp, right_capacity, free,
                 weight, load, body_load, limited, divisor, rate, difference, old):
        cx.release(tile)


def build(nparticle, nsample, nbody, nslot, G=1):
    sizes = nparticle, nsample, nbody, nslot
    if any(type(size) is not int or size < 1 for size in sizes):
        raise ValueError('expected positive physical capacities')
    layout = _layout(*sizes)
    cx = _conv.Context(G)
    for name in dict.fromkeys(BINDING.reads + BINDING.writes):
        cx.fields[name] = cx.temp(*layout[name], nl.int32 if name in _INT else nl.float32)
    emit(cx, None, ())
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(pos, volume, temperature, conductivity, heat_capacity, valid, boundary_local, boundary_volume,
               boundary_valid, body_id, xpos, xquat, body_temperature, body_conductivity, body_heat_capacity,
               pair, pair_valid, smoothing_length, dt, fixed):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        inputs = (pos, volume, temperature, conductivity, heat_capacity, valid, boundary_local, boundary_volume,
                  boundary_valid, body_id, xpos, xquat, body_temperature, body_conductivity, body_heat_capacity,
                  pair, pair_valid, smoothing_length, dt, fixed)
        for idx, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[idx], src=source)
        _execute(slots, ops)
        results = []
        for idx in outputs:
            result = nl.ndarray(shapes[idx], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[idx])
            results.append(result)
        return tuple(results)

    types = tuple(np.int32 if name in _INT else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(types)], types)


def prepare(pos, volume, temperature, conductivity, heat_capacity, valid, boundary_local, boundary_volume,
            boundary_valid, body_id, xpos, xquat, body_temperature, body_conductivity, body_heat_capacity,
            pair, pair_valid, smoothing_length, dt, *, fixed=False, G=1):
    """Validate the array port and pad zero-length axes with disabled physical rows."""
    inputs = locals()
    arrays = {name: np.asarray(inputs[name]) for name in BINDING.reads}
    if arrays['pos'].dtype != np.float32:
        raise TypeError('expected float32 pos')
    axes = ('pos', 'boundary_local', 'xpos', 'pair')
    if any(arrays[name].ndim != 3 for name in axes):
        raise ValueError('expected three axes for vectors and pair')
    count = len(arrays['pos'])
    sizes = tuple(arrays[name].shape[1] for name in axes)
    particles, samples, bodies, _ = sizes
    radius = np.asarray(smoothing_length, np.float32)
    step = np.asarray(dt, np.float32)
    if radius.ndim or not np.isfinite(radius) or radius <= 0:
        raise ValueError('expected a positive finite smoothing_length')
    if step.shape not in ((), (count,)) or not (np.isfinite(step) & (step >= 0)).all():
        raise ValueError('expected a nonnegative finite dt scalar or (E,)')
    arrays.update(fixed=np.broadcast_to(fixed, (count, bodies)), smoothing_length=np.broadcast_to(radius, (count,)),
                  dt=np.broadcast_to(step, (count,)))
    layout = _layout(*sizes)
    shapes = {}
    for name, (rows, width) in layout.items():
        shape = (count, rows) if width == 1 else (count, rows, width)
        if name in BINDING.writes:
            shapes[name] = shape
        if name in arrays and name not in ('dt', 'smoothing_length') and arrays[name].shape != shape:
            raise ValueError(f'expected {name} of shape {shape}')
    for name in _FLAGS:
        arrays[name] = arrays[name].astype(bool, copy=False)
    for name, flag, limits in (('body_id', 'boundary_valid', bodies), ('pair', 'pair_valid', (particles, samples))):
        indices = arrays[name][arrays[flag]]
        if indices.dtype.kind not in 'iu' or (indices < 0).any() or (indices >= limits).any():
            raise ValueError(f'invalid enabled {name}')
    for name, value in arrays.items():
        if layout[name][0] == 0:
            arrays[name] = np.zeros((count, 1, *value.shape[2:]), value.dtype)
    leaf = build(*(max(1, size) for size in sizes), G=G)
    return leaf, SimpleNamespace(nenv=count, **arrays), shapes


def run(*args, **kwargs):
    """Simulate the same array interface as the float32 reference."""
    leaf, data, shapes = prepare(*args, **kwargs)
    result = {name: np.empty(shape, np.float32) for name, shape in shapes.items()}
    width = 128 * leaf.G
    for batch, inputs in enumerate(leaf.batches(data)):
        outputs = leaf.simulate_batch(*inputs)
        for name, value in zip(leaf.writes, outputs, strict=True):
            chunk = result[name][batch * width:(batch + 1) * width]
            if chunk.size:
                chunk[:] = value.reshape(width, *chunk.shape[1:])[:len(chunk)]
    return result


sph_rigid_heat = run
