"""Periodic plane transfers, indexed by current particle slot."""

from math import gcd
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.sph.boundary.sph_periodic_section.static import BINDING, FRAME

_WIDE = ('particle_id', 'generation', 'crossings')
_BASE = 65536


def _repeat(cx, row, size):
    ones = cx.temp(size, row.shape[1])
    cx.issue('fill', ones, ones, 1.)
    result = cx.binary('mul_rows', ones, row)
    cx.release(ones)
    return result


def _match(cx, size):
    fields, op = cx.fields, cx.binary
    old = {}
    for name in ('valid', 'pos', 'crossings', 'mass', 'vel'):
        tile = cx.temp(*fields[name].shape)
        cx.issue('fill', tile, tile, 0.)
        old[name] = tile
    valid = op('copy', fields['valid'])
    for slot in range(size):
        def previous(name, index=slot):
            return _repeat(cx, fields['history_' + name].rows(index, 1), size)

        match = op('mul', valid, previous('valid'))
        for name in ('particle_id', 'generation'):
            mismatch = op('abs', op('sub', fields[name], previous(name)))
            distance = cx.temp(size, 1)
            cx.issue('sum_cols', distance, mismatch)
            match = op('mul', match, op('lt', distance, 1.))
        cx.issue('add', old['valid'], old['valid'], match)
        masks = {1: match}
        for name in ('pos', 'vel', 'mass', 'crossings'):
            width = old[name].shape[1]
            if width not in masks:
                masks[width] = cx.temp(size, width)
                for col in range(width):
                    cx.issue('copy', masks[width].cols(col), match)
            cx.issue('copy_if', old[name], previous(name), masks[width])
    return old


def _dot(cx, vectors, normal):
    products = cx.binary('mul_rows', vectors, normal)
    return cx.binary('add', cx.binary('add', products.cols(0), products.cols(1)), products.cols(2))


def _round(cx, value):
    integer = cx.temp(*value.shape, nl.int32)
    cx.issue('copy', integer, value)
    result = cx.binary('copy', integer)
    cx.release(integer)
    return result


def _bounds(cx, phase):
    rounded = _round(cx, phase)
    lower = cx.binary('sub', rounded, cx.binary('greater', rounded, phase))
    upper = cx.binary('add', rounded, cx.binary('greater', phase, rounded))
    return lower, upper


def _digits(cx, projected, offset):
    """Carry in base 2**16, keeping signed remainders for exact integer output."""
    op = cx.binary
    digits = []
    carry = offset
    for part in projected:
        total = op('add', part, carry)
        carry = _round(cx, op('scale', total, 1. / _BASE))
        digits.append(op('sub', total, op('scale', carry, float(_BASE))))
    value = carry
    for digit in reversed(digits):
        value = op('add', op('scale', value, float(_BASE)), digit)
    return digits, value


def _transfers(cx, before, after, projected, matched, dest):
    op = cx.binary
    low, high = _bounds(cx, before)
    last_low, last_high = _bounds(cx, after)
    forward = op('sub', last_low, low)
    reverse = op('sub', last_high, high)
    digits, value = _digits(cx, projected, forward)
    positive = op('ge', value, 1.)
    backward = op('add', value, op('sub', reverse, forward))
    negative = op('lt', backward, 0.)
    active = op('mul', matched, op('add', positive, negative))
    change = cx.select(negative, op('sub', reverse, forward), 0.)
    digits[0] = op('add', digits[0], change)
    for index, digit in enumerate(digits):
        cx.issue('copy', dest.cols(index), cx.select(active, digit, 0.))
    count = cx.select(active, cx.select(positive, value, backward), 0.)
    entry = cx.select(positive, op('sub', op('offset', low, 1.), before),
                      op('sub', before, op('offset', high, -1.)))
    gap = cx.select(positive, op('sub', after, last_low), op('sub', last_high, after))
    span = op('offset', op('abs', count), -1.)
    distance = cx.select(active, op('add', op('add', entry, span), gap), 1.)
    numerator = op('add', entry, op('scale', span, .5))
    weight = op('mul', numerator, emit_recip(cx, distance))
    endpoint = op('mul', op('lt', span, 1.), op('le', gap, 0.))
    return count, weight, op('add', endpoint, op('ge', weight, 1.)), active


def emit(cx, model, constants):
    fields, op = cx.fields, cx.binary
    size, sections = fields['pos'].shape[0], fields['center'].shape[0]
    old = _match(cx, size)
    delta = op('sub', fields['crossings'], old['crossings'])
    inverse = emit_recip(cx, fields['box_size'], seed=lambda ctx, tile: ctx.binary('recip_exact', tile), steps=0)
    fields['count'] = cx.temp(size, sections * 4, nl.int32)
    fields['mass_flux'] = cx.temp(sections, 1)
    fields['momentum_flux'] = cx.temp(sections, 3)
    amounts = [[frame['mass'], *(op('mul', frame['mass'], frame['vel'].cols(axis)) for axis in range(3))]
               for frame in (old, fields)]
    for section in range(sections):
        normal = fields['normal'].rows(section, 1)
        phases = []
        for frame, center in ((old, 'history_center'), (fields, 'center')):
            relative = op('sub', frame['pos'], _repeat(cx, fields[center].rows(section, 1), size))
            phases.append(_dot(cx, op('mul_rows', relative, inverse), normal))
        projected = [_dot(cx, delta.cols(index * 3, 3), normal) for index in range(4)]
        count, weight, endpoint, active = _transfers(cx, *phases, projected, old['valid'],
                                                    fields['count'].cols(section * 4, 4))
        for channel, (initial, final) in enumerate(zip(*amounts, strict=True)):
            interp = op('add', initial, op('mul', weight, op('sub', final, initial)))
            amount = cx.select(active, cx.select(endpoint, final, interp), 0.)
            terms = op('mul', count, amount)
            flux = fields['mass_flux'] if not channel else fields['momentum_flux'].cols(channel - 1)
            total = flux.rows(section, 1)
            cx.issue('copy', total, terms.rows(0, 1))
            for slot in range(1, size):
                cx.issue('add', total, total, terms.rows(slot, 1))
    for name in FRAME:
        fields['history_' + name] = fields[name]


class _SectionKernel(conv.Kernel):
    def simulate(self, data):
        if data.dtype != np.float32:
            raise TypeError('kernel simulation requires float32 Data')
        previous = {name: getattr(data, 'history_' + name) for name in FRAME}
        current = {name: getattr(data, name) for name in FRAME}
        result = run(self, previous, current, data.box_size, data.normal)
        history = result.pop('history')
        return data.replace(**result, **{'history_' + name: history[name] for name in FRAME})


def build(m, G=1):
    if hasattr(m, 'cache'):
        return m.cache((__name__, G), lambda: _build(m.nparticle, m.nsection, G))
    return _build(m.nparticle, m.nsection, G)


def _build(size, sections, group):
    if size < 1 or sections < 1:
        raise ValueError('positive particle and section dimensions required')
    cx = conv.Context(group)
    widths = dict(particle_id=4, generation=4, valid=1, mass=1, crossings=12)
    for port in BINDING.reads:
        name = port.removeprefix('history_')
        rows = sections if name in ('center', 'normal') else 1 if name == 'box_size' else size
        dtype = nl.int32 if name in (*_WIDE, 'valid') else nl.float32
        cx.fields[port] = cx.temp(rows, widths.get(name, 3), dtype)
    emit(cx, None, None)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    inputs = len(BINDING.reads)
    cx.instructions['DMA'] = inputs + len(outputs)

    @nki.jit
    def kernel(history_particle_id, history_generation, history_valid, history_pos, history_crossings,
               history_mass, history_vel, history_center, particle_id, generation, valid, pos, crossings,
               mass, vel, center, box_size, normal):
        slots = [nl.ndarray(shapes[index], dtype=types[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, source in enumerate((history_particle_id, history_generation, history_valid, history_pos,
                                        history_crossings, history_mass, history_vel, history_center, particle_id,
                                        generation, valid, pos, crossings, mass, vel, center, box_size, normal)):
            nisa.dma_copy(dst=slots[index], src=source)
        conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    dtypes = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in types[:inputs])
    return _SectionKernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.slot_bytes,
                          kernel, shapes[:inputs], dtypes)


def _encode(values):
    words = [(values >> shift) & 65535 for shift in (0, 16, 32)] + [values >> 48]
    return np.stack(words, axis=2).astype(np.int32)


def _decode(words):
    result = words[:, :, 3].astype(np.int64)
    for index in (2, 1, 0):
        result = (result << 16) + words[:, :, index]
    return result


def _primitive(normal):
    """Canonical integer coordinates for a fixed periodic plane family."""
    divisor = gcd(*normal)
    if not divisor:
        raise ValueError('zero section normal')
    return tuple(int(component) // divisor for component in normal)


def pack(history, current, box_size, normal):
    nenv, size = current['valid'].shape
    sections = current['center'].shape[1]
    data = SimpleNamespace(nenv=nenv)
    for prefix, frame in (('history_', history), ('', current)):
        for name in FRAME:
            array = frame[name]
            dtype = np.int64 if name in _WIDE else bool if name == 'valid' else np.float32
            shape = (nenv, sections, 3) if name == 'center' else (nenv, size)
            if name in ('pos', 'vel', 'crossings'):
                shape += (3,)
            if array.dtype != dtype or array.shape != shape:
                raise ValueError(f'incompatible {prefix}{name}')
            setattr(data, prefix + name, _encode(array) if name in _WIDE else array)
        valid = frame['valid']
        if not np.isfinite(frame['center']).all() or (frame['mass'][valid] <= 0).any():
            raise ValueError('expected finite centers and positive active mass')
        if not all(np.isfinite(frame[name][valid]).all() for name in ('mass', 'pos', 'vel')):
            raise ValueError('nonfinite active particle')
        if (frame['particle_id'][valid] < 0).any() or (frame['generation'][valid] < 0).any():
            raise ValueError('negative identity')
        for ids, mask in zip(frame['particle_id'], valid, strict=True):
            active = ids[mask]
            if len(set(active)) != len(active):
                raise ValueError('duplicate active ID')
    data.box_size = np.broadcast_to(np.asarray(box_size, np.float32), (nenv, 3))
    indices = np.broadcast_to(normal, (nenv, sections, 3))
    if indices.dtype.kind != 'i' or not (np.isfinite(data.box_size) & (data.box_size > 0)).all():
        raise ValueError('expected positive finite box and signed integer normals')
    data.normal = np.asarray([_primitive(row) for row in indices.reshape(-1, 3)], np.float32).reshape(indices.shape)
    return data


def run(kernel, history, current, box_size, normal, *, launch=None):
    data = pack(history, current, box_size, normal)
    nenv, size = current['valid'].shape
    sections = current['center'].shape[1]
    result = dict(count=np.zeros((nenv, size, sections), np.int64), mass_flux=np.zeros((nenv, sections), np.float32),
                  momentum_flux=np.zeros((nenv, sections, 3), np.float32), history={})
    if not nenv or not size or not sections:
        result['history'] = {name: current[name].copy() for name in FRAME}
        return result
    if kernel.shapes[0][2] != size or kernel.shapes[-1][2] != sections:
        raise ValueError('frame dimensions differ from the built section kernel')
    launch = launch or kernel.simulate_batch
    batches = [launch(*args) for args in kernel.batches(data)]
    for name, parts in zip(BINDING.writes, zip(*batches, strict=True), strict=True):
        raw = np.concatenate(parts).reshape(-1, *parts[0].shape[2:])[:nenv]
        if name == 'count':
            result[name] = _decode(raw.reshape(nenv, size, sections, 4).swapaxes(2, 3))
        elif name.startswith('history_'):
            key = name.removeprefix('history_')
            if key in _WIDE:
                raw = _decode(raw.reshape(nenv, size, 4, -1))
            result['history'][key] = raw.reshape(current[key].shape).astype(current[key].dtype, copy=False)
        else:
            result[name] = raw.reshape(result[name].shape)
    return result


def sph_periodic_section(history, current, box_size, normal, *, G=1):
    model = SimpleNamespace(nparticle=current['valid'].shape[1], nsection=current['center'].shape[1])
    kernel = build(model, G) if model.nparticle and model.nsection else None
    return run(kernel, history, current, box_size, normal)
