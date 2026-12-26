"""Identity-keyed target commits and wake propagation on a fixed-capacity graph."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

BINDING = Binding('sleep_constraint_target',
                  ('current', 'history', 'body_island', 'quiet_time', 'asleep', 'edges', 'valid', 'selected'),
                  ('history', 'changed', 'removed', 'source', 'wake', 'resumed', 'body_island', 'quiet_time', 'asleep'))


class TargetWake(NamedTuple):
    history: tuple
    changed: np.ndarray
    removed: np.ndarray
    source: np.ndarray
    wake: np.ndarray
    resumed: np.ndarray
    body_island: np.ndarray
    quiet_time: np.ndarray
    asleep: np.ndarray


def _op(cx, name, dst, left, right=None):
    cx.ops.append((name, dst.ref(), left.ref(), right.ref() if right is not None else None))
    cx.instructions['Vector'] += 1
    return dst


def _execute(tiles, ops):
    for instruction in ops:
        name, dest, left, right = instruction
        dst = _conv._view(tiles, dest)
        src = _conv._view(tiles, left)
        if name in ('outer_eq', 'outer_mul', 'outer_gt', 'outer_xor'):
            rhs = _conv._view(tiles, right).permute((0, 1, 3, 2))
            func = nl.equal if name == 'outer_eq' else nl.multiply
            if name == 'outer_gt':
                func = nl.greater
            elif name == 'outer_xor':
                func = nl.bitwise_xor
            nisa.tensor_tensor(dst=dst, data1=src.broadcast(3, dst.shape[3]),
                               data2=rhs.broadcast(2, dst.shape[2]), op=func, engine=nisa.vector_engine)
        elif name == 'outer_float_eq':
            rhs = _conv._view(tiles, right).view(nl.float32).permute((0, 1, 3, 2))
            nisa.tensor_tensor(dst=dst, data1=src.view(nl.float32).broadcast(3, dst.shape[3]),
                               data2=rhs.broadcast(2, dst.shape[2]), op=nl.equal, engine=nisa.vector_engine)
        elif name == 'put':
            mask = _conv._view(tiles, right).view(nl.uint32)
            nisa.tensor_copy_predicated(dst=dst, src=src,
                                        predicate=mask.broadcast(2, dst.shape[2]).broadcast(3, dst.shape[3]))
        elif name == 'zero':
            nisa.tensor_scalar(dst=dst, data=src, op0=nl.equal, operand0=0, engine=nisa.vector_engine)
        elif name in ('any', 'any_rows'):
            data = src.permute((0, 1, 3, 2)) if name == 'any_rows' else src
            nisa.tensor_reduce(dst=dst, data=data, axis=(3,), op=nl.max, engine=nisa.vector_engine)
        elif name in ('max', 'scale_rows', 'scale_cols'):
            rhs = _conv._view(tiles, right)
            if name == 'scale_cols':
                rhs = rhs.permute((0, 1, 3, 2)).broadcast(2, dst.shape[2])
            elif name == 'scale_rows':
                rhs = rhs.broadcast(3, dst.shape[3])
            nisa.tensor_tensor(dst=dst, data1=src, data2=rhs, op=nl.maximum if name == 'max' else nl.multiply,
                               engine=nisa.vector_engine)
        else:
            _conv.execute_ops(tiles, (instruction,))


def _outer(cx, name, left, right, dtype=nl.float32):
    return _op(cx, 'outer_' + name, cx.temp(left.shape[0], right.shape[0], dtype), left, right)


def _any(cx, matrix, rows=False):
    return _op(cx, 'any_rows' if rows else 'any', cx.temp(matrix.shape[int(rows)], 1), matrix)


def _commit(cx, current, prior, selected):
    result = cx.temp(*prior.shape, nl.int32)
    cx.issue('copy', result, prior)
    return _op(cx, 'put', result, current, selected)


def _events(cx, current, history, selected):
    active, prior = (cx.binary('mul_rows', records.cols(6), selected) for records in (current, history))
    same = _outer(cx, 'mul', active, prior)
    for column in range(6):
        new, old = current.cols(column), history.cols(column)
        if column < 2:
            bits = _outer(cx, 'xor', new, old, nl.int32)
            equal = _op(cx, 'zero', cx.temp(*same.shape), bits)
            cx.release(bits)
        else:
            equal = _outer(cx, 'eq' if column < 4 else 'float_eq', new, old)
        cx.issue('mul', same, same, equal)
        cx.release(equal)
        if column == 1:
            claimed = _any(cx, same, rows=True)
            removed = cx.binary('sub', prior, claimed)
            cx.release(claimed)
    unchanged, retained = _any(cx, same), _any(cx, same, rows=True)
    changed = cx.binary('sub', active, unchanged)
    old_hits = cx.binary('sub', prior, retained)
    for tile in (same, active, prior, unchanged, retained):
        cx.release(tile)
    return changed, removed, old_hits


def _incidence(cx, bodies, pairs, mask):
    left, right = (_outer(cx, 'eq', bodies, pairs.cols(index)) for index in range(2))
    _op(cx, 'max', left, left, right)
    cx.release(right)
    return _op(cx, 'scale_cols', left, left, mask)


def _components(cx, bodies, edges, valid, selected):
    size = bodies.shape[0]
    live = cx.binary('mul_rows', valid, selected)
    ends = _incidence(cx, bodies, edges, live)
    cx.release(live)
    reach = _outer(cx, 'eq', bodies, bodies)
    for field in (ends, reach):
        for index in range(field.shape[1]):
            column = field.cols(index)
            through = _outer(cx, 'mul', column, column)
            _op(cx, 'max', reach, reach, through)
            cx.release(through)
    cx.release(ends)
    offsets = cx.binary('offset', bodies, -size)
    candidates = _op(cx, 'scale_cols', cx.temp(size, size), reach, offsets)
    cx.release(offsets)
    root = cx.temp(size, 1)
    cx.issue('min_cols', root, candidates)
    cx.issue('offset', root, root, size)
    cx.release(candidates)
    first = cx.binary('sub', bodies, root)
    cx.issue('lt', first, first, 1.)
    earlier = _outer(cx, 'gt', root, bodies)
    _op(cx, 'scale_cols', earlier, earlier, first)
    labels = cx.temp(size, 1, nl.int32)
    cx.issue('sum_cols', labels, earlier)
    for tile in (root, first, earlier):
        cx.release(tile)
    return reach, labels


def emit(cx):
    """Read resident fields, returning the committed snapshot and slot/body events."""
    current, history, labels, timers, asleep, edges, valid, selected = (cx.fields[key] for key in BINDING.reads)
    bodies = cx.temp(*labels.shape)
    for index in range(labels.shape[0]):
        row = bodies.rows(index, 1)
        cx.issue('fill', row, row, index)
    changed, removed, old_hits = _events(cx, current, history, selected)
    source = cx.temp(*labels.shape)
    cx.issue('fill', source, source, 0)
    for records, mask in ((current, changed), (history, old_hits)):
        incidence = _incidence(cx, bodies, records.cols(2, 2), mask)
        hits = _any(cx, incidence)
        _op(cx, 'max', source, source, hits)
        cx.release(incidence)
        cx.release(hits)
    cx.release(old_hits)
    reach, numbers = _components(cx, bodies, edges, valid, selected)
    cx.release(bodies)
    committed = _commit(cx, numbers, labels, selected)
    cx.release(numbers)
    awake = cx.binary('lt', asleep, 1.)
    propagated = []
    for mask in (source, asleep, awake):
        members = _op(cx, 'scale_cols', cx.temp(*reach.shape), reach, mask)
        propagated.append(_any(cx, members))
        cx.release(members)
    wake, sleepers, moving = propagated
    cx.issue('mul', sleepers, sleepers, moving)
    _op(cx, 'max', wake, wake, sleepers)
    for tile in (reach, awake, sleepers, moving):
        cx.release(tile)
    resumed = cx.binary('mul', asleep, wake)
    remaining = cx.binary('sub', asleep, resumed)
    retain = cx.binary('lt', wake, 1.)
    quiet = cx.select(retain, timers, 0.)
    cx.release(retain)
    masks = []
    for flag in (changed, removed, source, wake, resumed, remaining):
        output = cx.temp(*flag.shape, nl.int32)
        cx.issue('copy', output, flag)
        masks.append(output)
        cx.release(flag)
    return _commit(cx, current, history, selected), *masks[:5], committed, quiet, masks[5]


def build(m=None, G=1, *, nslot, nbody, nedge):
    if m is not None:
        return m.cache((__name__, G, nslot, nbody, nedge),
                       lambda: build(G=G, nslot=nslot, nbody=nbody, nedge=nedge))
    if min(nslot, nedge) < 0 or nbody < 1:
        raise ValueError('invalid graph capacity')
    cx = _conv.Context(G)
    slots, links = max(1, nslot), max(1, nedge)
    sizes = ((slots, 7), (slots, 7), (nbody, 1), (nbody, 1), (nbody, 1), (links, 2), (links, 1), (1, 1))
    for name, shape in zip(BINDING.reads, sizes, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.float32 if name == 'quiet_time' else nl.int32)
    outputs = tuple(tile.slot for tile in emit(cx))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(cx.slot_bytes)

    @nki.jit
    def kernel(current, history, body_island, quiet_time, asleep, edges, valid, selected):
        tiles = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (current, history, body_island, quiet_time, asleep, edges, valid, selected)
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=tiles[index], src=field)
        _execute(tiles, ops)
        result = tuple(nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm) for index in outputs)
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=tiles[slot])
        return result

    count = len(sizes)
    cx.instructions['DMA'] = count + len(outputs)
    types = tuple(np.float32 if name == 'quiet_time' else np.int32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:count], types)


def _pack(records, selected, nbody):
    ids, pairs, position, velocity, enabled = records
    nenv, slots = enabled.shape
    if (ids.shape != enabled.shape or ids.dtype.kind not in 'iu' or pairs.shape != (nenv, slots, 2)
            or pairs.dtype.kind != 'i' or enabled.dtype != np.bool_):
        raise ValueError('expected integer IDs, signed body pairs and boolean enabled mask')
    if any(field.shape != enabled.shape or field.dtype != np.float32 for field in (position, velocity)):
        raise TypeError('expected float32 targets')
    for env in np.flatnonzero(selected):
        live = enabled[env]
        keys = ids[env, live]
        if (keys < 0).any() or np.unique(keys).size != keys.size:
            raise ValueError('expected unique nonnegative enabled constraint IDs')
        ends = pairs[env, live]
        if (ends < -1).any() or (ends >= nbody).any():
            raise ValueError('invalid constraint endpoint')
        if not all(np.isfinite(field[env, live]).all() for field in (position, velocity)):
            raise ValueError('expected finite enabled targets')
    if not np.array_equal(pairs, pairs.astype(np.int32)):
        raise ValueError('endpoint payload must fit int32')
    words = np.zeros((nenv, max(1, slots), 7), np.int32)
    if slots:
        words[..., :2] = np.ascontiguousarray(ids, np.int64).view(np.int32).reshape(nenv, slots, 2)
        words[..., 2:4] = pairs
        words[..., 4] = position.view(np.int32)
        words[..., 5] = velocity.view(np.int32)
        words[..., 6] = enabled
    return words


def bind(current, history, body_island, quiet_time, asleep, edges, valid, *, selected=True):
    """Validate each snapshot separately and serialize raw fields, without matching rows."""
    nenv, nbody = body_island.shape
    selected = np.broadcast_to(selected, (nenv,))
    if (body_island.dtype.kind != 'i' or not np.array_equal(body_island, body_island.astype(np.int32))
            or quiet_time.dtype != np.float32 or quiet_time.shape != body_island.shape
            or asleep.shape != body_island.shape or asleep.dtype != np.bool_ or selected.dtype != np.bool_):
        raise ValueError('expected int32 labels, float32 timers and boolean masks')
    if len(current.enabled) != nenv or any(new.shape != old.shape or new.dtype != old.dtype
                                           for new, old in zip(current, history, strict=True)):
        raise ValueError('inconsistent target batches')
    if (valid.ndim != 2 or len(valid) != nenv or valid.dtype != np.bool_ or edges.shape != (*valid.shape, 2)
            or edges.dtype.kind not in 'iu'):
        raise ValueError('invalid edge layout')
    live = edges[valid & selected[:, None]]
    if (live < 0).any() or (live >= nbody).any():
        raise ValueError('invalid edge endpoint')
    if not valid.shape[1]:
        edges, valid = np.zeros((nenv, 1, 2), np.int32), np.zeros((nenv, 1), bool)
    return SimpleNamespace(nenv=nenv, current=_pack(current, selected, nbody), history=_pack(history, selected, nbody),
                           body_island=body_island, quiet_time=quiet_time, asleep=asleep,
                           edges=edges, valid=valid, selected=selected)


def run(current, history, body_island, quiet_time, asleep, edges, valid, *, selected=True, kernel=None, launch=None):
    """Run an independent target batch, optionally reusing a built kernel and physical launcher."""
    frame = bind(current, history, body_island, quiet_time, asleep, edges, valid, selected=selected)
    nenv, slots = current.enabled.shape
    if not nenv:
        return TargetWake(type(current)(*(field.copy() for field in current)), current.enabled.copy(),
                          history.enabled.copy(), asleep.copy(), asleep.copy(), asleep.copy(), body_island.copy(),
                          quiet_time.copy(), asleep.copy())
    if kernel is None:
        kernel = build(nslot=slots, nbody=body_island.shape[1], nedge=valid.shape[1])
    if launch is None:
        launch = kernel.simulate_batch
    batches = [launch(*args) for args in kernel.batches(frame)]
    words, *fields = (np.concatenate(parts).reshape(-1, *parts[0].shape[2:])[:nenv]
                      for parts in zip(*batches, strict=True))
    words = words[:, :slots]
    ids = np.ascontiguousarray(words[..., :2]).view(np.int64).reshape(nenv, slots)
    snapshot = type(current)(ids.astype(current.constraint_id.dtype), words[..., 2:4].astype(current.body.dtype),
                             words[..., 4].view(np.float32), words[..., 5].view(np.float32), words[..., 6].astype(bool))
    changed, removed, source, wake, resumed, labels, quiet, remaining = (field[..., 0] for field in fields)
    return TargetWake(snapshot, changed[:, :slots].astype(bool), removed[:, :slots].astype(bool), source.astype(bool),
                      wake.astype(bool), resumed.astype(bool), labels.astype(body_island.dtype), quiet,
                      remaining.astype(bool))
