"""Slot-parallel SPH transfer. Identity words are little-endian, radix 65536."""

from itertools import product
from math import cbrt
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

_STATE = ('pos', 'vel', 'mass', 'temperature', 'smoothing_length', 'material_id', 'material_params',
          'particle_id', 'valid', 'next_id')
BINDING = Binding('sph_thermal_resample', _STATE + ('request', 'request_valid', 'heat_capacity',
                  'concentration', 'pair', 'pair_valid'), _STATE + ('heat_capacity', 'concentration',
                  'status', 'kinetic_delta', 'overflow', 'neighbors_dirty'))


def _expand(tile, dst):
    if tile.shape[2] != dst.shape[2]:
        tile = tile.broadcast(2, dst.shape[2])
    if tile.shape[3] != dst.shape[3]:
        tile = tile.broadcast(3, dst.shape[3])
    return tile


def _execute(slots, ops):
    for instruction in ops:
        name, dest, left, right = instruction
        if name in ('plus', 'minus', 'times', 'eq', 'gt', 'min', 'max', 'put'):
            dst = _conv._view(slots, dest)
            lhs = _expand(_conv._view(slots, left), dst)
            rhs = _expand(_conv._view(slots, right), dst)
            if name == 'put':
                nisa.tensor_copy_predicated(dst=dst, src=lhs, predicate=rhs.view(nl.uint32))
            else:
                op = nl.add
                if name == 'minus':
                    op = nl.subtract
                elif name == 'times':
                    op = nl.multiply
                elif name == 'eq':
                    op = nl.equal
                elif name == 'gt':
                    op = nl.greater
                elif name == 'min':
                    op = nl.minimum
                elif name == 'max':
                    op = nl.maximum
                nisa.tensor_tensor(dst=dst, data1=lhs, data2=rhs, op=op, engine=nisa.vector_engine)
        elif name in ('row_min', 'col_max'):
            src = _conv._view(slots, left)
            if name == 'row_min':
                nisa.tensor_reduce(dst=_conv._view(slots, dest).permute((0, 1, 3, 2)),
                                   data=src.permute((0, 1, 3, 2)), axis=(3,), op=nl.min)
            else:
                nisa.tensor_reduce(dst=_conv._view(slots, dest), data=src, axis=(3,), op=nl.max)
        else:
            _conv.execute_ops(slots, (instruction,))


class _Tiles(_conv.Context):
    """Broadcast over channels and slots, never over independent environments."""

    def op(self, name, left, right=None, dst=None):
        if dst is None:
            dst = self.temp(*(max(pair) for pair in zip(left.shape, right.shape, strict=True)))
        self.ops.append((name, dst.ref(), left.ref(), right.ref() if right else None))
        self.instructions['Vector'] += 1
        return dst

    def const(self, value, rows=1, width=1):
        tile = self.temp(rows, width)
        self.issue('fill', tile, tile, float(value))
        return tile

    def stack(self, *parts):
        dst = self.temp(sum(part.shape[0] for part in parts), parts[0].shape[1])
        start = 0
        for part in parts:
            self.issue('copy', dst.rows(start, part.shape[0]), part)
            start += part.shape[0]
        return dst

    def put(self, dst, mask, value):
        self.op('put', value, mask, dst)

    def choose(self, mask, yes, no):
        dst = self.binary('copy', no) if isinstance(no, _conv.Tile) else self.const(no, *yes.shape)
        self.put(dst, mask, yes)
        return dst

    def total(self, value):
        dst = self.temp(value.shape[0], 1)
        self.issue('sum_cols', dst, value)
        return dst

    def gather(self, values, mask):
        return self.total(self.mul(values, mask))

    def same(self, left, right):
        equal = self.op('eq', left, right)
        return self.op('row_min', equal, dst=self.temp(1, equal.shape[1]))

    def add(self, left, right):
        return self.op('plus', left, right)

    def sub(self, left, right):
        return self.op('minus', left, right)

    def mul(self, left, *others):
        for right in others:
            left = self.op('times', left, right)
        return left

    def inv(self, value):
        return emit_recip(self, value, seed=lambda cx, arg: cx.binary('recip_exact', arg), steps=0)

    def indices(self, count):
        tile = self.temp(1, count)
        for index in range(count):
            self.issue('fill', tile.cols(index), tile.cols(index), float(index))
        return tile


def _order(cx, requests):
    count = requests.shape[1]
    first, second = requests.rows(0, 4), requests.rows(4, 4)
    split = cx.same(second, cx.const(65535, 4))
    delta = cx.sub(first, second)
    larger = cx.op('gt', first, second)
    swap = larger.rows(0, 1)
    for digit in range(1, 4):
        swap = cx.choose(cx.op('eq', delta.rows(digit, 1), cx.const(0)), swap, larger.rows(digit, 1))
    low, high = cx.choose(swap, second, first), cx.choose(swap, first, second)
    keys = cx.stack(high, low, split)
    rank = cx.const(0, 1, count)
    indices = cx.indices(count)
    for index in range(count):
        other = keys.cols(index)
        equal, greater = cx.op('eq', keys, other), cx.op('gt', keys, other)
        after = cx.op('gt', indices, indices.cols(index))
        for digit in range(9):
            after = cx.choose(equal.rows(digit, 1), after, greater.rows(digit, 1))
        cx.issue('add', rank, rank, after)
    return cx.stack(low, high, split, requests.rows(8, 1)), rank


def _advance(cx, cursor, increment):
    result = cx.temp(4, increment.shape[1])
    carry = increment
    for digit in range(4):
        value = cx.add(cursor.rows(digit, 1), carry)
        carry = cx.binary('ge', value, 65536.)
        cx.op('minus', value, cx.binary('scale', carry, 65536.), result.rows(digit, 1))
    return result


def _merge(cx, left, right, thermal):
    weights = cx.add(left.rows(9, 3), right.rows(9, 3))
    inv = cx.inv(cx.choose(weights, weights, 1.))
    mass_inv = inv.rows(0, 1)
    mass_left, mass_right = left.rows(9, 1), right.rows(9, 1)
    result = cx.binary('copy', left)
    cx.issue('copy', result.rows(9, 3), weights)
    length = cx.op('max', left.rows(10, 1), right.rows(10, 1))
    ratio = cx.mul(cx.op('min', left.rows(10, 1), right.rows(10, 1)), cx.inv(cx.choose(length, length, 1.)))
    volume = cx.binary('offset', cx.mul(ratio, ratio, ratio), 1.)
    root = cx.const(1.13)
    for _ in range(4):
        quotient = cx.mul(volume, cx.inv(cx.mul(root, root)))
        root = cx.binary('scale', cx.add(cx.add(root, root), quotient), 1 / 3)
    cx.op('times', length, root, result.rows(10, 1))
    width = left.shape[0] - 12
    weighted = cx.add(cx.mul(left.rows(12, width), mass_left), cx.mul(right.rows(12, width), mass_right))
    cx.op('times', weighted, mass_inv, result.rows(12, width))
    heat = cx.add(cx.mul(left.rows(thermal, 1), left.rows(11, 1)), cx.mul(right.rows(thermal, 1), right.rows(11, 1)))
    cx.op('times', heat, inv.rows(2, 1), result.rows(thermal, 1))
    species = result.rows(thermal + 1, left.shape[0] - thermal - 1)
    cx.op('min', species, cx.const(1), species)
    relative = cx.sub(left.rows(15, 3), right.rows(15, 3))
    square = cx.mul(relative, relative)
    speed2 = cx.add(cx.add(square.rows(0, 1), square.rows(1, 1)), square.rows(2, 1))
    return result, cx.binary('scale', cx.mul(mass_left, mass_right, mass_inv, speed2), -0.5)


def _full_rank(cx, trace, minor, determinant):
    """Test positivity after shifting by 3 eps times the leading eigenvalue.

    At the rank boundary the third eigenvalue is negligible in the quadratic
    for the two leading ones. Use both shifted minor and determinant so that
    a pair of small eigenvalues cannot pass by having a positive product.
    """
    discriminant = cx.op('max', cx.sub(cx.mul(trace, trace), cx.binary('scale', minor, 4.)), cx.const(0))
    safe = cx.choose(discriminant, discriminant, 1.)
    inverse = emit_rsqrt(cx, safe, seed=lambda ctx, arg: ctx.binary('rsqrt_exact', arg), steps=0)
    shift = cx.binary('scale', cx.add(trace, cx.mul(discriminant, inverse)), 1.5 * float(np.finfo(np.float32).eps))
    cutoff = cx.mul(shift, cx.sub(minor, cx.mul(shift, cx.sub(trace, shift))))
    minor_cutoff = cx.mul(shift, cx.sub(cx.add(trace, trace), cx.binary('scale', shift, 3.)))
    return cx.mul(cx.op('gt', determinant, cutoff), cx.op('gt', minor, minor_cutoff))


def _fit(cx, old, center, slots, source, pairs, thermal):
    start, end = pairs.rows(0, 1), pairs.rows(1, 1)
    origin = cx.gather(slots, source)
    forward, backward = cx.op('eq', start, origin), cx.op('eq', end, origin)
    neighbor = cx.choose(forward, end, start)
    enabled = cx.mul(cx.add(forward, backward), pairs.rows(2, 1))
    weights = cx.const(0, *slots.shape)
    for edge in range(pairs.shape[1]):
        match = cx.mul(cx.op('eq', slots, neighbor.cols(edge)), enabled.cols(edge))
        cx.issue('add', weights, weights, match)
    weights = cx.mul(weights, old.rows(0, 1))
    offsets = cx.choose(weights, cx.sub(old.rows(12, 3), center.rows(12, 3)), 0.)
    extent = cx.op('col_max', cx.binary('abs', offsets), dst=cx.temp(3, 1))
    longest = cx.op('max', extent.rows(0, 1), cx.op('max', extent.rows(1, 1), extent.rows(2, 1)))
    scale = cx.inv(cx.choose(longest, longest, 1.))
    offsets = cx.mul(offsets, scale)
    weighted = cx.mul(offsets, weights)
    channels = old.shape[0] - thermal
    parent = center.rows(thermal, channels)
    samples = cx.binary('copy', old.rows(thermal, channels))
    cx.put(samples, cx.op('eq', weights, cx.const(0)), parent)
    lower = cx.temp(channels, 1)
    cx.issue('min_cols', lower, samples)
    upper = cx.op('col_max', samples, dst=cx.temp(channels, 1))
    radius = cx.op('min', cx.sub(upper, parent), cx.sub(parent, lower))
    samples = cx.sub(samples, parent)
    moment = [[cx.gather(offsets.rows(axis, 1), weighted.rows(other, 1)) for other in range(3)]
              for axis in range(3)]
    rhs = [cx.gather(samples, weighted.rows(axis, 1)) for axis in range(3)]
    cofactors = []
    for axis in range(3):
        first, second = moment[(axis + 1) % 3], moment[(axis + 2) % 3]
        cofactors.append([cx.sub(cx.mul(first[col - 2], second[col - 1]), cx.mul(first[col - 1], second[col - 2]))
                          for col in range(3)])

    def dot(row, column):
        terms = [cx.mul(entry, value) for entry, value in zip(row, column, strict=True)]
        return cx.add(cx.add(terms[0], terms[1]), terms[2])

    determinant = dot(moment[0], cofactors[0])
    trace = cx.add(cx.add(moment[0][0], moment[1][1]), moment[2][2])
    minor = cx.add(cx.add(cofactors[0][0], cofactors[1][1]), cofactors[2][2])
    full = cx.mul(cx.binary('ge', cx.total(weights), 3.), _full_rank(cx, trace, minor, determinant))
    inverse = cx.choose(full, cx.mul(scale, cx.inv(cx.choose(full, determinant, 1.))), 0.)
    return [cx.mul(dot(row, rhs), inverse) for row in cofactors], radius, lower, upper


def _split(cx, old, center, slots, source, pairs, thermal, count, free, cursor, active, output):
    gradient, radius, lower, upper = _fit(cx, old, center, slots, source, pairs, thermal)
    ordinal = cx.binary('copy', free)
    for index in range(1, slots.shape[1]):
        cx.issue('add', ordinal.cols(index), ordinal.cols(index - 1), free.cols(index))
    fresh = cx.mul(active, free, cx.binary('lt', ordinal, float(count)))
    child = cx.binary('copy', center)
    cx.issue('scale', child.rows(9, 3), center.rows(9, 3), 1 / count)
    cx.issue('scale', child.rows(10, 1), center.rows(10, 1), 1 / cbrt(count))
    directions = [(-1, 0, 0)] if count == 2 else list(product([-1], [-1, 1], [-1, 1]))
    quarter = cx.binary('scale', center.rows(10, 1), 0.25)
    channels = old.shape[0] - thermal
    for index, direction in enumerate(directions):
        offset = cx.stack(*(cx.binary('scale', quarter, float(sign)) for sign in direction))
        first, last = cx.add(center.rows(12, 3), offset), cx.sub(center.rows(12, 3), offset)
        half = cx.binary('scale', cx.sub(first, last), 0.5)
        terms = [cx.mul(half.rows(axis, 1), gradient[axis]) for axis in range(3)]
        delta = cx.add(cx.add(terms[0], terms[1]), terms[2])
        delta = cx.op('max', cx.binary('neg', radius), cx.op('min', radius, delta))
        for number, position, op in ((index, first, 'plus'), (count - index - 1, last, 'minus')):
            mask = cx.mul(active, source) if not number else cx.mul(fresh, cx.op('eq', ordinal, cx.const(number)))
            cx.issue('copy', child.rows(12, 3), position)
            value = cx.op(op, center.rows(thermal, channels), delta)
            cx.op('max', lower, cx.op('min', upper, value), child.rows(thermal, channels))
            cx.put(output, mask, child)
    ids = _advance(cx, cursor, cx.binary('offset', ordinal, -1.))
    cx.put(output.rows(1, 4), fresh, ids)
    return _advance(cx, cursor, cx.binary('scale', active, float(count - 1)))


def emit(cx, snapshot, cursor, requests, pairs, thermal, split_count):
    slots = cx.indices(snapshot.shape[1])
    valid = snapshot.rows(0, 1)
    old = cx.choose(valid, snapshot, 0.)
    output = cx.binary('copy', old)
    records, rank = _order(cx, requests)
    claimed = cx.const(0, *valid.shape)
    report = cx.const(0, 2, requests.shape[1])
    flags = cx.const(0, 2)
    zero, one = cx.const(0), cx.const(1)
    persistent = set(range(len(cx.shapes))) - cx.free
    for index in range(requests.shape[1]):
        selected = cx.op('eq', rank, cx.const(index))
        record = cx.gather(records, selected)
        split, enabled = record.rows(8, 1), record.rows(9, 1)
        merge = cx.sub(one, split)
        first, second = record.rows(0, 4), record.rows(4, 4)
        source = cx.mul(valid, cx.same(old.rows(1, 4), first))
        target = cx.mul(valid, cx.same(old.rows(1, 4), second))
        left, right = cx.gather(old, source), cx.gather(old, target)
        occupied = cx.add(source, target)
        free = cx.sub(one, output.rows(0, 1))
        status = cx.const(1)
        cx.put(status, cx.mul(split, cx.binary('lt', cx.total(free), float(split_count - 1))), cx.const(5))
        cx.put(status, cx.gather(claimed, occupied), cx.const(4))
        mismatch = cx.sub(one, cx.same(left.rows(5, 4), right.rows(5, 4)))
        cx.put(status, cx.mul(merge, mismatch), cx.const(3))
        exists = cx.mul(left.rows(0, 1), cx.add(split, right.rows(0, 1)), cx.sub(one, cx.same(first, second)))
        cx.put(status, cx.sub(one, exists), cx.const(2))
        cx.issue('mul', status, status, enabled)
        applied = cx.op('eq', status, one)
        merging = cx.mul(applied, merge)
        cx.put(flags.rows(0, 1), cx.op('eq', status, cx.const(5)), one)
        cx.put(flags.rows(1, 1), applied, one)
        cx.put(claimed, cx.mul(applied, occupied), one)
        merged, loss = _merge(cx, left, right, thermal)
        cx.put(report, selected, cx.stack(status, cx.choose(merging, loss, 0.)))
        cx.put(output, cx.mul(merging, source), merged)
        cx.put(output, cx.mul(merging, target), zero)
        cursor = _split(cx, old, left, slots, source, pairs, thermal, split_count, free, cursor,
                        cx.mul(applied, split), output)
        for slot in set(range(len(cx.shapes))) - persistent - cx.free - {cursor.slot}:
            cx.release(_conv.Tile(slot, 0, cx.shapes[slot][2], 0, cx.shapes[slot][3]))
    cx.put(output.rows(1, 8), cx.sub(one, output.rows(0, 1)), cx.const(65535))
    return output, cursor, report, flags


def build(m=None, G=1, *, count=1, requests=1, pairs=0, params=1, channels=1, split_count=2):
    sizes = count, requests, pairs, params, channels, split_count
    if m is not None:
        return m.cache((__name__, G, *sizes), lambda: build(G=G, count=count, requests=requests, pairs=pairs,
                       params=params, channels=channels, split_count=split_count))
    if min(count, channels) < 1 or min(params, requests, pairs) < 0 or split_count not in (2, 8):
        raise ValueError('invalid SPH dimensions')
    cx = _Tiles(G)
    inputs = (cx.temp(19 + params + channels, count), cx.temp(4, 1), cx.temp(9, max(1, requests)),
              cx.temp(3, max(1, pairs)))
    indices = tuple(tile.slot for tile in emit(cx, *inputs, 18 + params, split_count))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    cx.instructions['DMA'] = 8

    @nki.jit
    def kernel(state, cursor, records, edges):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[0], src=state)
        nisa.dma_copy(dst=slots[1], src=cursor)
        nisa.dma_copy(dst=slots[2], src=records)
        nisa.dma_copy(dst=slots[3], src=edges)
        _execute(slots, ops)
        outputs = []
        for index in indices:
            out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            outputs.append(out)
        return tuple(outputs)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:4], input_names=('state', 'cursor', 'records', 'edges'),
                        output_names=('state', 'cursor', 'report', 'flags'))


def _words(values):
    array = np.ascontiguousarray(values, dtype='<i8')
    return array.reshape(*array.shape, 1).view('<u2')


def _identity(words):
    return np.ascontiguousarray(words, dtype='<u2').view('<i8')[..., 0]


def _pack(data):
    def pack(*parts):
        return np.concatenate([part[..., None] if part.ndim == 2 else part for part in parts], axis=2,
                              dtype=np.float32).swapaxes(1, 2)

    state = pack(data.valid, _words(data.particle_id), _words(data.material_id), data.mass, data.smoothing_length,
                 data.heat_capacity, data.pos, data.vel, data.material_params, data.temperature, data.concentration)
    if not state.shape[2]:
        state = np.zeros((*state.shape[:2], 1), np.float32)
    records = pack(_words(data.request[..., 0]), _words(data.request[..., 1]), data.request_valid)
    edges = pack(data.pair, data.pair_valid)
    if not records.shape[2]:
        records = np.zeros((data.nenv, 9, 1), np.float32)
    if not edges.shape[2]:
        edges = np.zeros((data.nenv, 3, 1), np.float32)
    return SimpleNamespace(nenv=data.nenv, state=state, cursor=_words(data.next_id), records=records, edges=edges)


def _unpack(state, cursor, report, flags, params, requests):
    state = state.swapaxes(1, 2)
    thermal = 18 + params
    next_id = _identity(cursor[..., 0])
    if (next_id < 0).any():
        raise ValueError('next_id exhausted')
    return dict(valid=state[..., 0].astype(bool), particle_id=_identity(state[..., 1:5]),
                material_id=_identity(state[..., 5:9]), mass=state[..., 9], smoothing_length=state[..., 10],
                heat_capacity=state[..., 11], pos=state[..., 12:15], vel=state[..., 15:18],
                material_params=state[..., 18:thermal], temperature=state[..., thermal],
                concentration=state[..., thermal + 1:], next_id=next_id,
                status=report[:, 0, :requests].astype(np.int32),
                kinetic_delta=report[:, 1, :requests], overflow=flags[:, 0, 0].astype(bool),
                neighbors_dirty=flags[:, 1, 0].astype(bool))


def _run(data, split_count, group, launch):
    count, requests, pairs = data.valid.shape[1], data.request_valid.shape[1], data.pair_valid.shape[1]
    params, channels = data.material_params.shape[2], data.concentration.shape[2]
    kernel = build(G=group, count=max(1, count), requests=requests, pairs=pairs, params=params, channels=channels,
                   split_count=split_count)
    packed = _pack(data)
    results = [np.empty((data.nenv, *shape[2:]), np.float32) for shape in
               (*kernel.shapes[:2], (128, group, 2, max(1, requests)), (128, group, 2, 1))]
    width = 128 * group
    for batch, args in enumerate(kernel.batches(packed)):
        for dest, tile in zip(results, launch(kernel, args), strict=True):
            part = dest[batch * width:(batch + 1) * width]
            part[:] = tile.reshape(width, *dest.shape[1:])[:len(part)]
    results[0] = results[0][:, :, :count]
    return _unpack(*results, params, requests)


def _validate(data):
    for name in ('valid', 'request_valid', 'pair_valid'):
        mask = np.asarray(getattr(data, name), bool)
        if mask.ndim != 2 or len(mask) != data.nenv:
            raise ValueError(name)
        setattr(data, name, mask)
    shape = data.valid.shape
    if data.pos.dtype != np.float32 or data.pos.shape != (*shape, 3):
        raise ValueError('expected float32 pos (E,N,3)')
    for name in ('pos', 'vel', 'mass', 'temperature', 'smoothing_length', 'heat_capacity', 'material_params',
                 'concentration'):
        field = getattr(data, name)
        if name in ('material_params', 'concentration'):
            if field.ndim != 3 or field.shape[:2] != shape or (name == 'concentration' and not field.shape[2]):
                raise ValueError(name)
        elif field.shape != (data.pos.shape if name in ('pos', 'vel') else shape):
            raise ValueError(name)
        active = field[data.valid]
        if not np.isfinite(active).all():
            raise ValueError(name)
        if name in ('mass', 'smoothing_length', 'heat_capacity') and (active <= 0).any():
            raise ValueError(name)
        if name == 'concentration' and ((active < 0) | (active > 1)).any():
            raise ValueError(name)
    for name, expected in (('particle_id', shape), ('material_id', shape), ('next_id', shape[:1]),
                           ('request', (*data.request_valid.shape, 2))):
        field = getattr(data, name)
        if field.shape != expected or field.dtype.kind != 'i':
            raise ValueError(name)
    if (data.material_id[data.valid] < 0).any() or (data.next_id < 0).any():
        raise ValueError('negative material_id or next_id')
    for ids, mask, cursor in zip(data.particle_id, data.valid, data.next_id, strict=True):
        active = ids[mask]
        if len(set(active)) != len(active) or ((active < 0) | (active >= cursor)).any():
            raise ValueError('invalid particle_id')
    if data.pair.shape != (*data.pair_valid.shape, 2) or data.pair.dtype.kind not in 'iu':
        raise ValueError('pair')
    edges = data.pair[data.pair_valid]
    if ((edges < 0) | (edges >= shape[1])).any() or (edges[:, 0] == edges[:, 1]).any():
        raise ValueError('invalid enabled pair')


def run(pos, vel, mass, temperature, smoothing_length, material_id, material_params, particle_id, valid,
        next_id, request, request_valid, heat_capacity, concentration, pair, pair_valid, *, split_count=2, G=1):
    """Simulate physical batches for the float32 thermal-resample array interface."""
    values = locals()
    data = SimpleNamespace(nenv=len(pos), **{name: np.asarray(values[name]) for name in BINDING.reads})
    _validate(data)
    return _run(data, split_count, G, lambda kernel, args: kernel.simulate_batch(*args))


sph_thermal_resample = run
