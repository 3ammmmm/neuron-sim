"""Grouped contact materials, with identity matching and commit in SBUF."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.types import Binding

FIELDS = ('geom_friction', 'geom_solref', 'geom_solimp')
BINDING = Binding('randomize_contact_material',
                  ('baseline', 'current', 'samples', 'lower', 'upper', 'env_ids', 'requests', 'valid', 'min_timeconst'),
                  ('material', 'status'))


def execute_ops(slots, ops):
    for instruction in ops:
        name, dest, left, right = instruction
        if not name.startswith('material_'):
            conv.execute_ops(slots, (instruction,))
            continue
        dst, data = (conv._view(slots, ref) for ref in (dest, left))
        if name == 'material_xor':
            ids = conv._view(slots, right).broadcast(2, 2).broadcast(3, data.shape[3])
            nisa.tensor_tensor(dst=dst, data1=data, data2=ids, op=nl.bitwise_xor, engine=nisa.vector_engine)
        elif name == 'material_zero':
            nisa.tensor_scalar(dst=dst, data=data, op0=nl.equal, operand0=0, engine=nisa.vector_engine)
        elif name == 'material_all':
            nisa.tensor_reduce(dst=dst, data=data, op=nl.min, axis=(2, 3), engine=nisa.vector_engine)
        elif name == 'material_expand':
            source = data.broadcast(2, dst.shape[2]).broadcast(3, dst.shape[3])
            nisa.tensor_copy(dst=dst, src=source, engine=nisa.vector_engine)
        else:
            func = nl.maximum if name == 'material_floor' else nl.minimum
            nisa.tensor_scalar(dst=dst, data=data, op0=func, operand0=right, engine=nisa.vector_engine)


def _issue(cx, name, dst, data, operand=None):
    right = operand.ref() if isinstance(operand, conv.Tile) else operand
    cx.ops.append(('material_' + name, dst.ref(), data.ref(), right))
    cx.instructions['Vector'] += 1


def _membership(cx):
    fields = cx.fields
    requests = fields['requests']
    bits = cx.temp(*requests.shape, nl.int32)
    hits = cx.temp(*requests.shape)
    _issue(cx, 'xor', bits, requests, fields['env_ids'])
    _issue(cx, 'zero', hits, bits)
    cx.issue('mul', hits, hits, fields['valid'])
    counts = cx.temp(2, 1)
    cx.issue('sum_cols', counts, hits)
    reset = cx.binary('ge', counts.rows(1, 1), 1.)
    active = cx.binary('ge', counts.rows(0, 1), 1.)
    cx.issue('sub', active, active, reset)
    cx.issue('ge', active, active, 1.)
    for tile in (bits, hits, counts):
        cx.release(tile)
    return active, reset


def _legalize(cx, raw):
    for start, width, minimum in ((0, 3, 0.), (5, 2, .0001), (7, 1, 0.), (8, 1, .0001), (9, 1, 1.)):
        part = raw.cols(start, width)
        _issue(cx, 'floor', part, part, minimum)
        if start in (5, 8):
            _issue(cx, 'ceiling', part, part, .9999)

    time, damping = raw.cols(3), raw.cols(4)
    first = cx.binary('le', time, 0.)
    second = cx.binary('le', damping, 0.)
    mixed = cx.binary('sub', first, second)
    cx.issue('mul', mixed, mixed, mixed)
    for part, default in ((time, .02), (damping, 1.)):
        cx.issue('fill', second, second, default)
        cx.issue('copy_if', part, second, mixed)
    _issue(cx, 'expand', second, cx.fields['min_timeconst'])
    cx.issue('fill', first, first, 0.)
    cx.issue('greater', first, time, first)
    cx.issue('greater', mixed, second, time)
    cx.issue('mul', mixed, mixed, first)
    cx.issue('copy_if', time, second, mixed)
    for tile in (first, second, mixed):
        cx.release(tile)


def emit(cx, model, constants):
    """Inline (group, slots, request capacity); status = updated, restored, invalid sample."""
    group, _, _ = model
    fields = cx.fields
    active, reset = _membership(cx)
    unit, low, high = (fields[name] for name in ('samples', 'lower', 'upper'))
    valid = cx.binary('ge', unit, 0.)
    limit = cx.binary('le', unit, 1.)
    cx.issue('mul', valid, valid, limit)
    used = conv.gather_static(cx, valid, group)
    invalid = cx.temp(1, 1)
    _issue(cx, 'all', invalid, used)
    cx.issue('lt', invalid, invalid, 1.)
    cx.issue('mul', invalid, invalid, active)
    cx.issue('sub', active, active, invalid)
    cx.release(used)
    for index, bit in enumerate((active, reset, invalid)):
        cx.issue('copy', fields['status'].rows(index, 1), bit)

    clean = cx.select(valid, unit, 0.)
    cx.issue('fill', limit, limit, 1.)
    cx.issue('sub', limit, limit, clean)
    cx.issue('mul', limit, limit, low)
    cx.issue('mul', clean, clean, high)
    cx.issue('add', limit, limit, clean)
    cx.issue('greater', valid, high, low)
    offsets = cx.select(valid, limit, low)
    raw = conv.gather_static(cx, offsets, group)
    for tile in (valid, limit, clean, offsets):
        cx.release(tile)
    cx.issue('add', raw, raw, fields['baseline'])
    _legalize(cx, raw)
    output = fields['material']
    mask = cx.temp(*output.shape)
    cx.issue('copy', output, fields['current'])
    for bit, source in ((active, raw), (reset, fields['baseline'])):
        _issue(cx, 'expand', mask, bit)
        cx.issue('copy_if', output, source, mask)
    for tile in (raw, mask, active, reset, invalid):
        cx.release(tile)


def build(m, G=1):
    """Build for static (geom-to-slot indices, sample slots, request capacity per mode)."""
    group, slots, capacity = m
    group = np.asarray(group)
    if (group.ndim != 1 or not group.size or group.dtype.kind not in 'iu' or (group < 0).any()
            or (group >= slots).any() or capacity < 1):
        raise ValueError('invalid material topology or capacity')
    cx = conv.Context(G)
    geom = (len(group), 10)
    sample = (slots, 10)
    request = (2, capacity)
    layout = (geom, geom, sample, sample, sample, (1, 1), request, request, (1, 1), geom, (3, 1))
    for name, shape in zip(BINDING.reads + BINDING.writes, layout, strict=True):
        dtype = nl.int32 if name in ('env_ids', 'requests', 'status') else nl.float32
        cx.fields[name] = cx.temp(*shape, dtype)
    emit(cx, (tuple(map(int, group)), slots, capacity), ())
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    inputs = len(BINDING.reads)
    cx.instructions['DMA'] += inputs + 2
    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError('material slots exceed SBUF capacity')

    @nki.jit
    def kernel(baseline, current, samples, lower, upper, env_ids, requests, valid, min_timeconst):
        args = (baseline, current, samples, lower, upper, env_ids, requests, valid, min_timeconst)
        tiles = [nl.ndarray(shapes[index], dtype=types[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(inputs):
            nisa.dma_copy(dst=tiles[index], src=args[index])
        execute_ops(tiles, ops)
        material = nl.ndarray(shapes[inputs], dtype=nl.float32, buffer=nl.shared_hbm)
        status = nl.ndarray(shapes[inputs + 1], dtype=nl.int32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=material, src=tiles[inputs])
        nisa.dma_copy(dst=status, src=tiles[inputs + 1])
        return material, status

    dtypes = tuple(np.int32 if name in ('env_ids', 'requests') else np.float32 for name in BINDING.reads)
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       kernel, shapes[:inputs], dtypes)


def _ids(values):
    ids = np.asarray(values)
    if (ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu') or (ids < 0).any() or (ids > 0xffffffff).any()):
        raise ValueError('expected uint32 identities')
    return ids.astype(np.uint32, copy=False).view(np.int32)


def prepare(geom_friction, geom_solref, geom_solimp, *, samples, ranges, env_ids, selected, restore=(),
            current=None, min_timeconst=0, capacity):
    """Pack raw inputs only; unused request slots have separate validity bits."""
    ids = _ids(env_ids)
    nenv, ngeom = len(ids), len(geom_friction)
    known = set(ids)
    if len(known) != nenv:
        raise ValueError('duplicate row identity')
    requests = np.zeros((2, capacity), np.int32)
    valid = np.zeros((2, capacity), np.float32)
    for mode, values in enumerate((selected, restore)):
        keys = _ids(values)
        if len(keys) > capacity or not known.issuperset(keys):
            raise ValueError('request capacity exceeded or unknown identity')
        requests[mode, :len(keys)] = keys
        valid[mode, :len(keys)] = 1

    def check(array, shape):
        if array.dtype != np.float32 or array.shape != shape:
            raise ValueError(f'expected float32 array of shape {shape}')

    def shared(array):
        return np.broadcast_to(array, (nenv, *array.shape))

    base = (geom_friction, geom_solref, geom_solimp)
    for name, field, width in zip(FIELDS, base, (3, 2, 5), strict=True):
        check(field, (ngeom, width))
        if current is not None:
            check(current[name], (nenv, ngeom, width))
    baseline = np.concatenate(base, axis=1)
    if samples.ndim != 3:
        raise ValueError('expected samples[E,S,10]')
    check(samples, (nenv, samples.shape[1], 10))
    check(ranges, (samples.shape[1], 10, 2))
    floor = np.asarray(min_timeconst, np.float32)
    if (floor.ndim or not np.isfinite(floor) or floor < 0 or not np.isfinite(baseline).all()
            or not np.isfinite(ranges).all() or (ranges[..., 0] > ranges[..., 1]).any()):
        raise ValueError('invalid baseline, bounds or minimum time constant')
    previous = shared(baseline) if current is None else np.concatenate([current[name] for name in FIELDS], axis=2)
    return SimpleNamespace(nenv=nenv, baseline=shared(baseline), current=previous, samples=samples,
                           lower=shared(ranges[..., 0]), upper=shared(ranges[..., 1]), env_ids=ids,
                           requests=shared(requests), valid=shared(valid), min_timeconst=shared(floor))


def randomize_contact_material(geom_friction, geom_solref, geom_solimp, *, group, samples, ranges, env_ids,
                               selected, restore=(), current=None, min_timeconst=0):
    """Run the float32 array interface on the NKI simulator."""
    capacity = max(1, len(selected), len(restore))
    frame = prepare(geom_friction, geom_solref, geom_solimp, samples=samples, ranges=ranges, env_ids=env_ids,
                    selected=selected, restore=restore, current=current, min_timeconst=min_timeconst, capacity=capacity)
    if np.shape(group) != (len(geom_friction),):
        raise ValueError('expected one group per geom')
    if not len(geom_friction) and np.asarray(group).dtype.kind in 'iu':
        return {name: field.copy() for name, field in zip(FIELDS, np.split(frame.current, (3, 5), axis=2), strict=True)}
    kernel = build((group, samples.shape[1], capacity))
    batches = []
    for args in kernel.batches(frame):
        material, status = kernel.simulate_batch(*args)
        if status[..., 2, 0].any():
            raise ValueError('expected active samples in [0,1]')
        batches.append(material[:, 0])
    packed = np.concatenate(batches)[:frame.nenv] if batches else frame.current
    return {name: field.copy() for name, field in zip(FIELDS, np.split(packed, (3, 5), axis=2), strict=True)}
