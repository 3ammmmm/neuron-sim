"""Resident Poly6 probe/particle tiles and normalized field derivatives."""

from math import pi
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import _release
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.sph.core.sph_multiscale_probe.static import BINDING


def _execute(slots, ops):
    for op, dest, left, right in ops:
        if op == 'particle':
            source = slots[left[0]]
            groups, count, width = source.shape[1:]
            pitch = count * width
            dst = _conv._view(slots, dest)
            view = source.ap(pattern=[[groups * pitch, 128], [pitch, groups], [0, dst.shape[2]], [width, dst.shape[3]]],
                             offset=left[1] * width + left[3])
            nisa.tensor_copy(dst=dst, src=view, engine=nisa.vector_engine)
        elif op == 'probe':
            dst = _conv._view(slots, dest)
            nisa.tensor_copy(dst=dst, src=_conv._view(slots, left).broadcast(3, dst.shape[3]),
                             engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, ((op, dest, left, right),))


def _expand(cx, kind, column, shape):
    result = cx.temp(*shape)
    cx.ops.append((kind, result.ref(), column.ref(), None))
    cx.instructions['Vector'] += 1
    return result


def _inverse(cx, source):
    return emit_recip(cx, source, seed=lambda ctx, arg: ctx.binary('recip_exact', arg), steps=0)


def _active(cx, positive, vectors):
    zero = cx.binary('fill', positive[0], 0.)
    mask = cx.binary('fill', zero, 1.)
    for column in positive:
        ok = cx.binary('greater', column, zero)
        cx.issue('mul', mask, mask, ok)
        cx.release(ok)
    cx.release(zero)
    for source in (*positive, *vectors):
        magnitude = cx.binary('abs', source)
        cx.issue('le', magnitude, magnitude, float(np.finfo(np.float32).max))
        for index in range(source.shape[1]):
            cx.issue('mul', mask, mask, magnitude.cols(index))
        cx.release(magnitude)
    return mask


def _weights(cx, pos, mass, density, valid, length, field, probe_pos, radius):
    shape = (radius.shape[0], mass.shape[0])
    active = _active(cx, (mass, density, length), (pos, field))
    cx.issue('mul', active, active, valid)
    enabled = _active(cx, (radius,), (probe_pos,))
    inside = _expand(cx, 'particle', active, shape)
    allowed = _expand(cx, 'probe', enabled, shape)
    cx.issue('mul', inside, inside, allowed)
    _release(cx, allowed, enabled)
    safe_density = cx.select(active, density, 1.)
    safe_mass = cx.select(active, mass, 0.)
    volume = _inverse(cx, safe_density)
    cx.issue('mul', volume, volume, safe_mass)
    _release(cx, safe_density, safe_mass, active)

    particle_h = _expand(cx, 'particle', length, shape)
    probe_h = _expand(cx, 'probe', radius, shape)
    larger = cx.binary('greater', particle_h, probe_h)
    cx.issue('copy_if', probe_h, particle_h, larger)
    scale = cx.select(inside, probe_h, 1.)
    _release(cx, particle_h, probe_h, larger)
    square = cx.binary('mul', scale)
    distance = cx.binary('fill', square, 0.)
    slopes = []
    for axis in range(3):
        point = _expand(cx, 'probe', probe_pos.cols(axis), shape)
        particle = _expand(cx, 'particle', pos.cols(axis), shape)
        delta = cx.select(inside, point, 0.)
        clean = cx.select(inside, particle, 0.)
        cx.issue('sub', delta, delta, clean)
        slopes.append(delta)
        cx.issue('mul', point, delta, delta)
        cx.issue('add', distance, distance, point)
        _release(cx, point, particle, clean)
    near = cx.binary('greater', square, distance)
    cx.issue('mul', inside, inside, near)
    cx.release(near)
    inv_square = _inverse(cx, square)
    cx.issue('mul', scale, square, scale)
    base = _inverse(cx, scale)
    cx.issue('scale', base, base, 315 / (64 * pi))
    volumes = _expand(cx, 'particle', volume, shape)
    cx.issue('mul', base, base, volumes)
    _release(cx, scale, square, volumes, volume)
    ratio = cx.select(inside, distance, 0.)
    cx.issue('mul', ratio, ratio, inv_square)
    factor = cx.binary('fill', distance, 1.)
    cx.issue('sub', factor, factor, ratio)
    _release(cx, distance, ratio)
    for _ in range(2):
        cx.issue('mul', base, base, factor)
    masked = cx.select(inside, base, 0.)
    weight = cx.binary('mul', masked, factor)
    cx.issue('scale', masked, masked, -6.)
    cx.issue('mul', masked, masked, inv_square)
    for delta in slopes:
        cx.issue('mul', delta, delta, masked)
    _release(cx, base, masked, factor, inv_square)
    return weight, slopes, inside


def emit(cx, pos, mass, density, valid, smoothing_length, field, probe_pos, radius):
    weight, slopes, inside = _weights(cx, pos, mass, density, valid, smoothing_length, field, probe_pos, radius)
    probes, count = weight.shape
    channels = field.shape[1]
    support = cx.temp(probes, 1)
    cx.issue('sum_cols', support, weight)
    peak = cx.binary('fill', support, 0.)
    enabled = cx.binary('greater', support, peak)
    probe_valid = cx.temp(probes, 1, nl.int32)
    cx.issue('copy', probe_valid, enabled)
    safe = cx.select(enabled, support, 1.)
    inverse = _inverse(cx, safe)
    _release(cx, enabled, safe)
    winners = cx.temp(probes, count)
    for index in range(count):
        cx.issue('greater', winners.cols(index), weight.cols(index), peak)
        cx.issue('copy_if', peak, weight.cols(index), winners.cols(index))
    cx.release(peak)
    value = cx.temp(probes, channels)
    gradient = cx.temp(probes, 3 * channels)
    for channel in range(channels):
        samples = _expand(cx, 'particle', field.cols(channel), weight.shape)
        anchor = value.cols(channel)
        cx.issue('fill', anchor, anchor, 0.)
        for index in range(count):
            cx.issue('copy_if', anchor, samples.cols(index), winners.cols(index))
        origin = _expand(cx, 'probe', anchor, weight.shape)
        offsets = cx.select(inside, samples, origin)
        cx.issue('sub', offsets, offsets, origin)
        _release(cx, samples, origin)
        terms = cx.binary('mul', weight, offsets)
        mean = cx.temp(probes, 1)
        cx.issue('sum_cols', mean, terms)
        cx.issue('mul', mean, mean, inverse)
        cx.issue('add', anchor, anchor, mean)
        shift = _expand(cx, 'probe', mean, weight.shape)
        cx.issue('sub', offsets, offsets, shift)
        _release(cx, mean, shift)
        for axis, slope in enumerate(slopes):
            result = gradient.cols(3 * channel + axis)
            cx.issue('mul', terms, offsets, slope)
            cx.issue('sum_cols', result, terms)
            cx.issue('mul', result, result, inverse)
        _release(cx, terms, offsets)
    _release(cx, winners, inverse, weight, inside, *slopes)
    return value, gradient, support, probe_valid


def build(m=None, G=1, *, count=1, probes=1, channels=1):
    if any(type(size) is not int or size < 1 for size in (count, probes, channels)):
        raise ValueError('expected positive particle, probe and channel counts')
    if m is not None:
        return m.cache((__name__, G, count, probes, channels),
                       lambda: build(G=G, count=count, probes=probes, channels=channels))
    cx = _conv.Context(G)
    inputs = (cx.temp(count, 3), cx.temp(count, 1), cx.temp(count, 1), cx.temp(count, 1, nl.int32),
              cx.temp(count, 1), cx.temp(count, channels), cx.temp(probes, 3), cx.temp(probes, 1))
    indices = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    cx.instructions['DMA'] = len(inputs) + len(indices)

    @nki.jit
    def kernel(pos, mass, density, valid, smoothing_length, field, probe_pos, radius):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        fields = (pos, mass, density, valid, smoothing_length, field, probe_pos, radius)
        for idx in range(len(fields)):
            nisa.dma_copy(dst=slots[idx], src=fields[idx])
        _execute(slots, ops)
        outputs = []
        for idx in indices:
            out = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[idx])
            outputs.append(out)
        return tuple(outputs)

    types = tuple(np.int32 if name == 'valid' else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], types)


def _pack(pos, mass, density, valid, smoothing_length, field, probe_pos, radius):
    pos = np.asarray(pos)
    if pos.dtype != np.float32 or pos.ndim != 3 or pos.shape[-1] != 3:
        raise ValueError('expected float32 pos (E,N,3)')
    mass, density, valid = np.asarray(mass, np.float32), np.asarray(density, np.float32), np.asarray(valid, bool)
    if not mass.shape == density.shape == valid.shape == pos.shape[:2]:
        raise ValueError('mass, density and valid must match pos (E,N)')
    field, probe_pos = np.asarray(field, np.float32), np.asarray(probe_pos, np.float32)
    if field.ndim != 3 or field.shape[:2] != mass.shape:
        raise ValueError('expected field (E,N,C)')
    if probe_pos.ndim != 3 or probe_pos.shape[0] != len(pos) or probe_pos.shape[-1] != 3:
        raise ValueError('expected probe_pos (E,P,3)')
    length = np.broadcast_to(np.asarray(smoothing_length, np.float32), mass.shape)
    radius = np.broadcast_to(np.asarray(radius, np.float32), probe_pos.shape[:2])
    return SimpleNamespace(nenv=len(pos), pos=pos, mass=mass, density=density, valid=valid,
                           smoothing_length=length, field=field, probe_pos=probe_pos, radius=radius)


def run(pos, mass, density, valid, smoothing_length, field, probe_pos, radius, *, G=1, kernel=None):
    """Pass a previously built kernel to reuse its graph across snapshots and batch sizes."""
    data = _pack(pos, mass, density, valid, smoothing_length, field, probe_pos, radius)
    count, probes, channels = data.mass.shape[1], data.radius.shape[1], data.field.shape[2]
    shape = data.radius.shape
    outputs = dict(value=np.zeros((*shape, channels), np.float32), gradient=np.zeros((*shape, channels, 3), np.float32),
                   support=np.zeros(shape, np.float32), probe_valid=np.zeros(shape, bool))
    if not data.nenv or not count or not probes:
        return outputs
    if not channels:
        data.field = np.zeros((*data.mass.shape, 1), np.float32)
    if kernel is None:
        kernel = build(G=G, count=count, probes=probes, channels=max(1, channels))
    elif kernel.shapes[5][2:] != data.field.shape[1:] or kernel.shapes[7][2] != probes:
        raise ValueError('kernel particle, channel or probe count does not match snapshot')
    width = 128 * kernel.G
    for batch, args in enumerate(kernel.batches(data)):
        for target, result in zip(outputs.values(), kernel.simulate_batch(*args), strict=True):
            chunk = target[batch * width:(batch + 1) * width]
            if chunk.size:
                chunk[:] = result.reshape(width, *target.shape[1:])[:len(chunk)]
    return outputs
