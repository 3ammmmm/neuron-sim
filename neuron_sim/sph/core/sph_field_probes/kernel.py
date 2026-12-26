"""Dynamic Poly6 probes, with independent support for missing field samples."""

from math import pi
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import _release
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.types import Binding

_FIELDS = ('vel', 'temperature', 'concentration')
BINDING = Binding('sph_field_probes', ('pos', 'mass', 'density', 'valid', 'probe_pos', 'radius', *_FIELDS),
                  ('density', 'support', 'valid', *(name + suffix for name in _FIELDS
                                                    for suffix in ('', '_support', '_valid'))))


def _execute(slots, ops):
    for instruction in ops:
        op, dest, left, right = instruction
        if op in ('particle', 'probe'):
            dst = _conv._view(slots, dest)
            src = _conv._view(slots, left)
            if op == 'particle':
                src = src.permute((0, 1, 3, 2)).broadcast(2, dst.shape[2])
            else:
                src = src.broadcast(3, dst.shape[3])
            nisa.tensor_copy(dst=dst, src=src, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def _grid(cx, shape, axis, column):
    grid = cx.temp(*shape)
    cx.ops.append((axis, grid.ref(), column.ref(), None))
    cx.instructions['Vector'] += 1
    return grid


def _finite(cx, value):
    bits = cx.binary('mask_bits', value, 0x7f800000)
    cx.issue('lt', bits, bits, float('inf'))
    if value.shape[1] == 1:
        return bits
    mask = cx.temp(value.shape[0], 1)
    cx.issue('min_cols', mask, bits)
    cx.release(bits)
    return mask


def _positive(cx, value):
    zero = cx.binary('fill', value, 0.)
    result = cx.binary('greater', value, zero)
    cx.release(zero)
    return result


def _active(cx, xyz, *scalars):
    mask = _finite(cx, xyz)
    for value in scalars:
        for check in (_finite, _positive):
            good = check(cx, value)
            cx.issue('mul', mask, mask, good)
            cx.release(good)
    return mask


def _exact(cx, value):
    return cx.binary('recip_exact', value)


def _weights(cx, pos, mass, density, valid, probe_pos, radius):
    shape = radius.shape[0], mass.shape[0]
    active = _active(cx, pos, mass, density)
    cx.issue('mul', active, active, valid)
    enabled = _active(cx, probe_pos, radius)
    length = cx.select(enabled, radius, 1.)
    limit = cx.binary('mul', length)
    distance = cx.temp(*shape)
    cx.issue('fill', distance, distance, 0.)
    for axis in range(3):
        particle = cx.select(active, pos.cols(axis), 0.)
        probe = cx.select(enabled, probe_pos.cols(axis), 0.)
        delta = _grid(cx, shape, 'particle', particle)
        center = _grid(cx, shape, 'probe', probe)
        cx.issue('sub', delta, delta, center)
        cx.issue('mul', delta, delta, delta)
        cx.issue('add', distance, distance, delta)
        _release(cx, particle, probe, delta, center)

    bound = _grid(cx, shape, 'probe', limit)
    inside = cx.binary('greater', bound, distance)
    cx.release(bound)
    for axis, mask in (('particle', active), ('probe', enabled)):
        flags = _grid(cx, shape, axis, mask)
        cx.issue('mul', inside, inside, flags)
        cx.release(flags)
    inverse = emit_recip(cx, limit, seed=_exact, steps=0)
    factor = _grid(cx, shape, 'probe', inverse)
    cx.issue('mul', factor, distance, factor)
    cx.issue('fill', distance, distance, 1.)
    cx.issue('sub', factor, distance, factor)
    cx.issue('mul', distance, factor, factor)
    cx.issue('mul', distance, distance, factor)
    _release(cx, factor, inverse, enabled)

    cx.issue('mul', limit, limit, length)
    cx.issue('fill', length, length, 315 / (64 * pi))
    scale = emit_div(cx, length, limit, seed=_exact, steps=0)
    clean_mass = cx.select(active, mass, 0.)
    rho = cx.select(active, density, 1.)
    volume = emit_div(cx, clean_mass, rho, seed=_exact, steps=0)
    for axis, value in (('probe', scale), ('particle', volume)):
        multiplier = _grid(cx, shape, axis, value)
        cx.issue('mul', distance, distance, multiplier)
        cx.release(multiplier)
    weights = cx.select(inside, distance, 0.)
    _release(cx, distance, inside, active, length, limit, scale, clean_mass, volume)
    return weights, rho


def _sample(cx, weights, field, output, support, valid, *, required=False):
    local = weights
    if not required:
        present = _finite(cx, field)
        mask = _grid(cx, weights.shape, 'particle', present)
        local = cx.select(mask, weights, 0.)
        cx.release(mask)
    cx.issue('sum_cols', support, local)
    positive = _positive(cx, support)
    cx.issue('copy', valid, positive)
    denominator = cx.select(positive, support, 1.)
    cx.release(positive)
    inverse = emit_recip(cx, denominator, seed=_exact, steps=0)
    for channel in range(field.shape[1]):
        column = field.cols(channel)
        if not required:
            column = cx.select(present, column, 0.)
        terms = _grid(cx, weights.shape, 'particle', column)
        cx.issue('mul', terms, terms, local)
        target = output.cols(channel)
        cx.issue('sum_cols', target, terms)
        cx.issue('mul', target, target, inverse)
        cx.release(terms)
        if not required:
            cx.release(column)
    _release(cx, denominator, inverse)
    if not required:
        _release(cx, local, present)


def emit(cx, pos, mass, density, valid, probe_pos, radius, vel, temperature, concentration):
    weights, rho = _weights(cx, pos, mass, density, valid, probe_pos, radius)
    probes = weights.shape[0]
    outputs = []
    for field in (rho, vel, temperature, concentration):
        width = field.shape[1]
        groups = width if field is concentration else 1
        values = cx.temp(probes, width)
        support = cx.temp(probes, groups)
        flags = cx.temp(probes, groups, nl.int32)
        if groups == 1:
            _sample(cx, weights, field, values, support, flags, required=field is rho)
        else:
            for index in range(groups):
                _sample(cx, weights, field.cols(index), values.cols(index), support.cols(index), flags.cols(index))
        outputs.extend((values, support, flags))
    _release(cx, weights, rho)
    return outputs


def build(m=None, G=1, *, count=1, probes=1, channels=1):
    if any(type(size) is not int or size < 1 for size in (count, probes, channels)):
        raise ValueError('expected positive particle, probe and channel counts')
    if m is not None:
        return m.cache((__name__, G, count, probes, channels),
                       lambda: build(G=G, count=count, probes=probes, channels=channels))
    cx = _conv.Context(G)
    inputs = (cx.temp(count, 3), cx.temp(count, 1), cx.temp(count, 1), cx.temp(count, 1, nl.int32),
              cx.temp(probes, 3), cx.temp(probes, 1), cx.temp(count, 3), cx.temp(count, 1), cx.temp(count, channels))
    indices = tuple(tile.slot for tile in emit(cx, *inputs))
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(indices)

    @nki.jit
    def kernel(pos, mass, density, valid, probe_pos, radius, vel, temperature, concentration):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        args = (pos, mass, density, valid, probe_pos, radius, vel, temperature, concentration)
        for idx in range(len(args)):
            nisa.dma_copy(dst=slots[idx], src=args[idx])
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


def run(pos, mass, density, valid, probe_pos, radius, *, vel=None, temperature=None, concentration=None,
        G=1, kernel=None, launch=None):
    """Sample a float32 snapshot; pass a matching build to reuse it across calls."""
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype != np.float32:
        raise ValueError('expected float32 pos (E,N,3)')
    envs, count = pos.shape[:2]
    probe_pos = np.asarray(probe_pos, np.float32)
    if probe_pos.ndim != 3 or probe_pos.shape[0] != envs or probe_pos.shape[2] != 3:
        raise ValueError('expected probe_pos (E,P,3)')
    shape = probe_pos.shape[:2]
    radius = np.broadcast_to(np.asarray(radius, np.float32), shape)
    mass, density, valid = np.asarray(mass, np.float32), np.asarray(density, np.float32), np.asarray(valid, bool)
    if not mass.shape == density.shape == valid.shape == (envs, count):
        raise ValueError('mass, density and valid must match pos')
    data = SimpleNamespace(nenv=envs, pos=pos, mass=mass, density=density, valid=valid,
                           probe_pos=probe_pos, radius=radius)
    result = dict(density=np.zeros(shape, np.float32), support=np.zeros(shape, np.float32), valid=np.zeros(shape, bool))
    channels = 1
    for name, field in zip(_FIELDS, (vel, temperature, concentration), strict=True):
        expected = pos.shape if name == 'vel' else mass.shape
        if field is None:
            setattr(data, name, np.zeros(expected, np.float32))
            continue
        field = np.asarray(field, np.float32)
        if name == 'concentration' and field.ndim == 3:
            channels = field.shape[2]
            expected = (*mass.shape, channels)
        if field.shape != expected:
            raise ValueError(f'invalid {name} shape')
        setattr(data, name, field if channels else np.zeros(mass.shape, np.float32))
        result[name] = np.zeros(shape + field.shape[2:], np.float32)
        status = shape if name == 'vel' else result[name].shape
        result[name + '_support'] = np.zeros(status, np.float32)
        result[name + '_valid'] = np.zeros(status, bool)
    if not envs or not count or not shape[1]:
        return result
    if kernel is None:
        kernel = build(G=G, count=count, probes=shape[1], channels=max(1, channels))
    if (kernel.shapes[0][2], kernel.shapes[4][2], kernel.shapes[-1][3]) != (count, shape[1], max(1, channels)):
        raise ValueError('kernel dimensions do not match snapshot')
    width = 128 * kernel.G
    for batch, args in enumerate(kernel.batches(data)):
        outputs = kernel.simulate_batch(*args) if launch is None else launch(kernel, args)
        for name, value in zip(kernel.writes, outputs, strict=True):
            if name in result and result[name].size:
                target = result[name][batch * width:(batch + 1) * width]
                target[:] = value.reshape(width, *target.shape[1:])[:len(target)]
    return result
