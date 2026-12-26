"""Fixed-capacity SPH adaptation with device-side identity arbitration."""

from dataclasses import dataclass
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding

STATE = ('pos', 'vel', 'mass', 'temperature', 'smoothing_length', 'material_id', 'material_params',
         'particle_id', 'valid', 'next_id')
BINDING = Binding('sph_split_merge', STATE + ('request', 'request_valid'),
                  STATE + ('status', 'kinetic_delta', 'overflow', 'neighbors_dirty'))
IDS = ('material_id', 'particle_id', 'next_id', 'request')
BITS = 21
BASE = 1 << BITS


def _broadcast(tile, shape):
    if tile.shape[2] != shape[2]:
        tile = tile.broadcast(2, shape[2])
    if tile.shape[3] != shape[3]:
        tile = tile.broadcast(3, shape[3])
    return tile


def _execute(slots, ops):
    for instruction in ops:
        name, dest, left, right = instruction
        dst = _conv._view(slots, dest)
        src = _conv._view(slots, left)
        if name in ('sum_rows', 'min_rows'):
            nisa.tensor_reduce(dst=dst.permute((0, 1, 3, 2)), data=src.permute((0, 1, 3, 2)),
                               axis=(3,), op=nl.add if name == 'sum_rows' else nl.min, engine=nisa.vector_engine)
        elif name == 'put':
            mask = _conv._view(slots, right).view(nl.uint32)
            nisa.tensor_copy_predicated(dst=dst, src=_broadcast(src, dst.shape),
                                        predicate=_broadcast(mask, dst.shape))
        elif name in ('times', 'same', 'plus', 'larger'):
            func = nl.multiply if name == 'times' else nl.equal
            if name == 'plus':
                func = nl.add
            if name == 'larger':
                func = nl.greater
            nisa.tensor_tensor(dst=dst, data1=_broadcast(src, dst.shape), op=func,
                               data2=_broadcast(_conv._view(slots, right), dst.shape), engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def _op(cx, name, dst, left, right=None):
    cx.ops.append((name, dst.ref(), left.ref(), None if right is None else right.ref()))
    cx.instructions['Vector'] += 1
    return dst


def _constant(cx, rows, value, width=1):
    tile = cx.temp(rows, width)
    cx.issue('fill', tile, tile, float(value))
    return tile


def _binary(cx, name, left, right):
    shape = tuple(map(max, left.shape, right.shape))
    return _op(cx, name, cx.temp(*shape), left, right)


def _all(cx, first, *rest):
    for tile in rest:
        first = _binary(cx, 'times', first, tile)
    return first


def _not(cx, mask):
    return cx.binary('lt', mask, 0.5)


def _sum(cx, tile):
    return _op(cx, 'sum_rows', cx.temp(1, tile.shape[1]), tile)


def _take(cx, tile, mask):
    return _sum(cx, _all(cx, tile, mask))


def _same(cx, left, right):
    equal = _binary(cx, 'same', left, right)
    result = cx.temp(equal.shape[0], 1)
    cx.issue('min_cols', result, equal)
    return result


def _greater_id(cx, left, right):
    greater = cx.binary('greater', left, right)
    equal = _binary(cx, 'same', left, right)
    result = greater.cols(2)
    for col in (1, 0):
        result = cx.binary('add', greater.cols(col), _all(cx, equal.cols(col), result))
    return result


def _ordinal(cx, count):
    tile = cx.temp(count, 1)
    for index in range(count):
        row = tile.rows(index, 1)
        cx.issue('fill', row, row, index)
    return tile


def _winner(cx, pending, keys):
    candidates = pending
    for key in keys:
        for index in range(key.shape[1]):
            column = key.cols(index)
            masked = cx.select(candidates, column, BASE * 2.)
            least = _op(cx, 'min_rows', cx.temp(1, 1), masked)
            candidates = _all(cx, candidates, _binary(cx, 'same', column, least))
    return candidates


def _advance(cx, cursor, increment):
    result = cx.temp(increment.shape[0], 3)
    carry = increment
    for col in (2, 1, 0):
        total = _binary(cx, 'plus', cursor.cols(col), carry)
        if col:
            carry = cx.binary('ge', total, BASE)
            cx.issue('sub', result.cols(col), total, cx.binary('scale', carry, BASE))
        else:
            cx.issue('copy', result.cols(col), total)
    return result


def _inverse(cx, value):
    return emit_recip(cx, value, seed=lambda context, tile: context.binary('recip_exact', tile), steps=0)


def _length(cx, left, right, merging):
    swap = cx.binary('greater', right, left)
    large = cx.select(merging, cx.select(swap, right, left), 1.)
    small = cx.select(merging, cx.select(swap, left, right), 0.)
    ratio = _all(cx, small, _inverse(cx, large))
    volume = cx.binary('offset', _all(cx, ratio, ratio, ratio), 1.)
    root = cx.binary('offset', cx.binary('scale', volume, 0.26), 0.74)
    for _ in range(3):
        quotient = _all(cx, volume, _inverse(cx, _all(cx, root, root)))
        root = cx.binary('scale', cx.binary('add', cx.binary('add', root), quotient), 1. / 3.)
    return _all(cx, large, root)


def _claims(cx, inputs, state, pending, keys, claimed, status, split_count):
    split, low, high, _ = keys
    chosen = _winner(cx, pending, keys)
    cx.issue('sub', pending, pending, chosen)
    splitting = _take(cx, split, chosen)
    merging = _not(cx, splitting)
    first = _take(cx, low, chosen)
    second = _take(cx, high, chosen)
    active = inputs['valid']
    left = _all(cx, active, _same(cx, inputs['particle_id'], first))
    right = _all(cx, active, _same(cx, inputs['particle_id'], second), merging)
    distinct = _not(cx, _same(cx, first, second))
    found = _all(cx, _sum(cx, chosen), _sum(cx, left), cx.binary('add', splitting,
                 _all(cx, _sum(cx, right), distinct)))
    material = _take(cx, inputs['material_id'], left)
    mismatch = _all(cx, merging, _not(cx, _same(cx, material, _take(cx, inputs['material_id'], right))))
    involved = cx.binary('add', left, right)
    conflict = cx.binary('ge', _take(cx, claimed, involved), 1.)
    free = _not(cx, state['valid'])
    ranks = free
    stride = 1
    while stride < free.shape[0]:
        width = free.shape[0] - stride
        updated = cx.temp(*free.shape)
        cx.issue('copy', updated.rows(0, stride), ranks.rows(0, stride))
        cx.issue('add', updated.rows(stride, width), ranks.rows(stride, width), ranks.rows(0, width))
        ranks = updated
        stride *= 2
    short = _all(cx, splitting, cx.binary('lt', ranks.rows(free.shape[0] - 1, 1), split_count - 1))
    code = _constant(cx, 1, 1)
    for mask, value in ((short, 5), (conflict, 4), (mismatch, 3), (_not(cx, found), 2)):
        _op(cx, 'put', code, _constant(cx, 1, value), mask)
    _op(cx, 'put', status, code, chosen)
    applied = cx.binary('lt', code, 1.5)
    merge = _all(cx, applied, merging)
    refine = _all(cx, applied, splitting)
    cx.issue('add', claimed, claimed, _all(cx, involved, applied))
    fresh = _all(cx, free, cx.binary('lt', ranks, split_count), refine)
    children = cx.binary('add', fresh, _all(cx, left, refine))
    retired = _all(cx, right, merge)
    cx.issue('sub', state['valid'], state['valid'], retired)
    cx.issue('add', state['valid'], state['valid'], fresh)
    cursor = state['next_id']
    delta = cx.binary('offset', ranks, -1.)
    _op(cx, 'put', state['particle_id'], _advance(cx, cursor, delta), fresh)
    _op(cx, 'put', state['material_id'], material, fresh)
    cx.issue('copy', cursor, _advance(cx, cursor, cx.binary('scale', refine, split_count - 1)))
    return chosen, left, right, merge, children, _all(cx, fresh, ranks)


def _migrate(cx, state, energy, chosen, left, right, merge, children, rank, split_count):
    survivor = _all(cx, left, merge)
    mass = state['mass']
    first, second = _take(cx, mass, left), _take(cx, mass, right)
    total = cx.binary('add', first, second)
    inverse = _inverse(cx, cx.select(merge, total, 1.))
    _op(cx, 'put', mass, total, survivor)
    _op(cx, 'put', mass, cx.binary('scale', first, 1. / split_count), children)
    length = state['smoothing_length']
    radius = _take(cx, length, left)
    combined = _length(cx, radius, _take(cx, length, right), merge)
    _op(cx, 'put', length, combined, survivor)
    _op(cx, 'put', length, cx.binary('scale', radius, split_count ** (-1. / 3.)), children)
    for name in ('pos', 'vel', 'temperature', 'material_params'):
        field = state[name]
        origin, other = _take(cx, field, left), _take(cx, field, right)
        weighted = cx.binary('add', _all(cx, first, origin), _all(cx, second, other))
        _op(cx, 'put', field, _all(cx, weighted, inverse), survivor)
        _op(cx, 'put', field, origin, children)
        if name == 'vel':
            diff = cx.binary('sub', origin, other)
            speed2 = cx.temp(1, 1)
            cx.issue('sum_cols', speed2, cx.binary('mul', diff))
            loss = cx.binary('scale', _all(cx, first, second, inverse, speed2), -0.5)
            _op(cx, 'put', energy, loss, _all(cx, chosen, merge))
        if name == 'pos':
            quarter = cx.binary('scale', radius, 0.25)
            for axis in range(1 if split_count == 2 else 3):
                sign = _constant(cx, rank.shape[0], -1)
                for child in range(1, split_count):
                    if child & (split_count >> (axis + 1)):
                        match = _binary(cx, 'same', rank, _constant(cx, 1, child))
                        _op(cx, 'put', sign, _constant(cx, 1, 1), match)
                shifted = _binary(cx, 'plus', origin.cols(axis), _all(cx, sign, quarter))
                _op(cx, 'put', field.cols(axis), shifted, children)


def emit(cx, split_count):
    """Emit all request rounds, reusing the same scratch slots across rounds."""
    inputs = {name: cx.binary('copy', cx.fields[name]) if name in IDS or name.endswith('valid') else cx.fields[name]
              for name in BINDING.reads}
    particles = inputs['valid'].shape[0]
    requests = inputs['request'].shape[0]
    state = {name: cx.binary('copy', inputs[name]) for name in STATE}
    for name in ('pos', 'vel', 'mass', 'temperature', 'smoothing_length', 'material_params'):
        _op(cx, 'put', state[name], _constant(cx, 1, 0), _not(cx, state['valid']))
    pending = cx.binary('copy', inputs['request_valid'])
    first, second = inputs['request'].cols(0, 3), inputs['request'].cols(3, 3)
    minus_one = _constant(cx, 1, BASE - 1, 3)
    cx.issue('fill', minus_one.cols(0), minus_one.cols(0), -1.)
    split = _same(cx, second, minus_one)
    swap = _all(cx, _not(cx, split), _greater_id(cx, first, second))
    low, high = cx.binary('copy', first), cx.binary('copy', second)
    _op(cx, 'put', low, second, swap)
    _op(cx, 'put', high, first, swap)
    keys = split, low, high, _ordinal(cx, requests)
    claimed = _constant(cx, particles, 0)
    status, energy = _constant(cx, requests, 0), _constant(cx, requests, 0)
    start = len(cx.ops)
    before = cx.instructions.copy()
    decision = _claims(cx, inputs, state, pending, keys, claimed, status, split_count)
    _migrate(cx, state, energy, *decision, split_count)
    cx.ops.extend(cx.ops[start:] * (requests - 1))
    for engine, count in before.items():
        cx.instructions[engine] += (cx.instructions[engine] - count) * (requests - 1)
    empty = _not(cx, state['valid'])
    for name in STATE:
        if name not in ('valid', 'next_id'):
            _op(cx, 'put', state[name], minus_one if name in IDS else _constant(cx, 1, 0), empty)
    state.update(status=status, kinetic_delta=energy,
                 overflow=cx.binary('ge', _sum(cx, cx.binary('ge', status, 5)), 1.),
                 neighbors_dirty=cx.binary('ge', _sum(cx, claimed), 1.))
    for name in ('valid', 'status', 'overflow', 'neighbors_dirty', 'material_id', 'particle_id', 'next_id'):
        tile = state[name]
        state[name] = cx.temp(*tile.shape, nl.int32)
        cx.issue('copy', state[name], tile)
    cx.fields.update(state)


@dataclass
class _Adapter(_conv.Kernel):
    split_count: int = 2

    def batches(self, data):
        arrays = {name: getattr(data, name) for name in self.reads}
        for name in IDS:
            arrays[name] = _pack(arrays[name])
        yield from super().batches(SimpleNamespace(nenv=data.nenv, **arrays))

    def simulate(self, data):
        inputs = {name: getattr(data, name) for name in self.reads}
        return data.replace(**run(**inputs, kernel=self, split_count=self.split_count))


def build(m=None, G=1, *, count=1, requests=1, params=2, split_count=2):
    """Specialize capacities only; the recurrent body consumes one runtime winner per iteration."""
    if any(type(size) is not int or size < 1 for size in (count, requests, params)):
        raise ValueError('expected positive physical capacities')
    if not isinstance(split_count, (int, np.integer)) or split_count not in (2, 8):
        raise ValueError('split_count must be 2 or 8')
    if m is not None:
        return m.cache((__name__, G, count, requests, params, split_count), lambda: build(
            G=G, count=count, requests=requests, params=params, split_count=split_count))
    cx = _conv.Context(G)
    widths = (3, 3, 1, 1, 1, 3, params, 3, 1, 3, 6, 1)
    for name, width in zip(BINDING.reads, widths, strict=True):
        rows = requests if name.startswith('request') else (1 if name == 'next_id' else count)
        integer = name.endswith('valid') or name in IDS
        cx.fields[name] = cx.temp(rows, width, nl.int32 if integer else nl.float32)
    emit(cx, int(split_count))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    cx.instructions['DMA'] = len(widths) + len(outputs)

    @nki.jit
    def kernel(pos, vel, mass, temperature, smoothing_length, material_id, material_params, particle_id,
               valid, next_id, request, request_valid):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        for idx, source in enumerate((pos, vel, mass, temperature, smoothing_length, material_id, material_params,
                                      particle_id, valid, next_id, request, request_valid)):
            nisa.dma_copy(dst=slots[idx], src=source)
        _execute(slots, ops)
        results = []
        for idx in outputs:
            result = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[idx])
            results.append(result)
        return tuple(results)

    physical = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:len(widths)])
    return _Adapter(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                    kernel, shapes[:len(widths)], physical, split_count=int(split_count))


def _pack(values):
    """Transport signed int64 as three exact base-2^21 digits, most significant first."""
    if values.dtype.kind != 'i':
        raise ValueError('expected signed IDs')
    values = values.astype(np.int64, copy=False)
    return np.stack((values >> (2 * BITS), (values >> BITS) & (BASE - 1), values & (BASE - 1)), axis=-1)


def _unpack(values):
    words = values.astype(np.int64)
    if not np.array_equal(words, values) or np.any(words[..., 1:] < 0) or np.any(words[..., 1:] >= BASE):
        raise ValueError('invalid ID digits')
    if np.any(words[..., 0] >= BASE):
        raise ValueError('next_id exhausted')
    return (words[..., 0] * BASE + words[..., 1]) * BASE + words[..., 2]


def run(pos, vel, mass, temperature, smoothing_length, material_id, material_params, particle_id, valid,
        next_id, request, request_valid, *, split_count=2, G=1, kernel=None, launch=None):
    """Run the arrays, optionally reusing a build and a physical-batch launch function."""
    arrays = dict(zip(BINDING.reads, map(np.asarray, (pos, vel, mass, temperature, smoothing_length, material_id,
                       material_params, particle_id, valid, next_id, request, request_valid)), strict=True))
    pos = arrays['pos']
    if pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype != np.float32:
        raise ValueError('expected float32 pos (E,N,3)')
    nenv, count = pos.shape[:2]
    if arrays['request_valid'].ndim != 2 or arrays['material_params'].ndim != 3:
        raise ValueError('invalid request or material dimensions')
    requests, params = arrays['request_valid'].shape[1], arrays['material_params'].shape[2]
    shapes = dict.fromkeys(STATE, (nenv, count))
    shapes.update(pos=pos.shape, vel=pos.shape, material_params=(nenv, count, params), next_id=(nenv,),
                  request=(nenv, requests, 2), request_valid=(nenv, requests), status=(nenv, requests),
                  kinetic_delta=(nenv, requests), overflow=(nenv,), neighbors_dirty=(nenv,))
    if any(values.shape != shapes[name] for name, values in arrays.items()):
        raise ValueError('inconsistent array shapes')
    active = arrays['valid'].astype(bool)
    for name in ('mass', 'smoothing_length', 'pos', 'vel', 'temperature', 'material_params'):
        values = arrays[name].astype(np.float32, copy=False)[active]
        if not np.isfinite(values).all() or (name in ('mass', 'smoothing_length') and np.any(values <= 0)):
            raise ValueError(f'invalid {name}')
    if np.any(arrays['material_id'][active] < 0):
        raise ValueError('negative material ID')
    for env in range(nenv):
        ids = arrays['particle_id'][env, active[env]]
        cursor = arrays['next_id'][env]
        if cursor < 0 or np.any(ids < 0) or np.any(ids >= cursor) or len(np.unique(ids)) != len(ids):
            raise ValueError('expected unique nonnegative particle IDs below next_id')
    for name, values in arrays.items():
        if name.endswith('valid'):
            values = values.astype(bool)
        if 0 in values.shape[1:]:
            values = np.zeros((nenv, *(max(1, size) for size in values.shape[1:])), values.dtype)
        arrays[name] = values
    data = SimpleNamespace(nenv=nenv, **arrays)
    if kernel is None:
        kernel = build(G=G, count=max(1, count), requests=max(1, requests), params=max(1, params),
                       split_count=split_count)
    elif kernel.split_count != split_count:
        raise ValueError('split_count differs from build')
    results = {}
    for name in BINDING.writes:
        dtype = np.int64 if name in IDS else np.float32
        if name in ('valid', 'overflow', 'neighbors_dirty'):
            dtype = bool
        results[name] = np.empty(shapes[name], np.int32 if name == 'status' else dtype)
    batch = 128 * kernel.G
    for index, args in enumerate(kernel.batches(data)):
        outputs = kernel.simulate_batch(*args) if launch is None else launch(kernel, args)
        for name, output in zip(kernel.writes, outputs, strict=True):
            target = results[name][index * batch:(index + 1) * batch]
            if not target.size:
                continue
            if name in IDS:
                output = _unpack(output)
            if target.dtype == bool and not np.isin(output, (0, 1)).all():
                raise ValueError('invalid mask')
            target[:] = output.reshape(batch, *target.shape[1:])[:len(target)]
    return results
