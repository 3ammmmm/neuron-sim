"""Runtime joint-history matching and two-ended impulse replay on NKI."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.types import Binding

_FRAME = ('joint_id', 'joint_type', 'body_id', 'valid', 'frame', 'active')
BINDING = Binding('maximal_joint_warmstart',
                  tuple('old_' + name for name in _FRAME) + ('old_impulse',) + _FRAME +
                  ('arm', 'lower', 'upper', 'inv_mass', 'inv_inertia', 'velocity'),
                  ('source', 'updated') + tuple('next_' + name for name in _FRAME) + ('impulse',))


class WarmStart(NamedTuple):
    source: np.ndarray
    velocity: np.ndarray
    history: object


def _issue(cx, op, dst, left, right):
    cx.ops.append((op, dst.ref(), left.ref(), right.ref()))
    cx.instructions['Vector'] += 1


def _execute(slots, ops):
    for op, dest, left, right in ops:
        if op in ('choose', 'equal', 'xor', 'min', 'max'):
            dst = _conv._view(slots, dest)
            lhs = _conv._view(slots, left)
            rhs = _conv._view(slots, right)
            if op == 'choose':
                if lhs.shape[2] != dst.shape[2]:
                    lhs = lhs.broadcast(2, dst.shape[2])
                mask = rhs.view(nl.uint32)
                if mask.shape[3] != dst.shape[3]:
                    mask = mask.broadcast(3, dst.shape[3])
                nisa.tensor_copy_predicated(dst=dst, src=lhs, predicate=mask)
            else:
                if rhs.shape[2] != dst.shape[2]:
                    rhs = rhs.broadcast(2, dst.shape[2])
                func = {'equal': nl.equal, 'xor': nl.bitwise_xor, 'min': nl.minimum, 'max': nl.maximum}[op]
                nisa.tensor_tensor(dst=dst, data1=lhs, data2=rhs, op=func, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, ((op, dest, left, right),))


def _filled(cx, rows, width=1, value=0, dtype=nl.float32):
    tile = cx.temp(rows, width, dtype)
    cx.issue('fill', tile, tile, value)
    return tile


def _match(cx, keys, candidate, slot, live):
    """Compare all requested rows with one candidate, keeping the direction bit."""
    rows = live.shape[0]
    match = cx.binary('mul_rows', live, candidate[3].rows(slot, 1))
    zero = _filled(cx, rows)
    difference = cx.temp(rows, 1, nl.int32)
    for field in (0, 1):
        _issue(cx, 'xor', difference, keys[field], candidate[field].rows(slot, 1))
        cx.issue('copy_if', match, zero, difference)
    cx.release(difference)
    cx.release(zero)
    pair = candidate[2].rows(slot, 1)
    same, flipped, other = (cx.temp(rows, 1) for _ in range(3))
    for end, direction in enumerate((same, flipped)):
        _issue(cx, 'equal', direction, keys[2].cols(0), pair.cols(end))
        _issue(cx, 'equal', other, keys[2].cols(1), pair.cols(1 - end))
        cx.issue('mul', direction, direction, other)
    cx.issue('add', same, same, flipped)
    cx.issue('mul', match, match, same)
    cx.release(same)
    cx.release(other)
    return match, flipped


def _snapshot(cx, current, saved, ordinal):
    mass, inertia = cx.fields['inv_mass'], cx.fields['inv_inertia']
    rows = current[0].shape[0]
    mobile = _filled(cx, ordinal.shape[0])
    one = _filled(cx, ordinal.shape[0], value=1)
    for field in (mass, inertia):
        bits = cx.binary('mask_bits', field, 0x7fffffff)
        for col in range(field.shape[1]):
            cx.issue('copy_if', mobile, one, bits.cols(col))
        cx.release(bits)
    cx.release(one)
    response = _filled(cx, rows)
    owner = cx.temp(rows, 1)
    for body in range(ordinal.shape[0]):
        for end in range(2):
            _issue(cx, 'equal', owner, current[2].cols(end), ordinal.rows(body, 1))
            cx.issue('mul_rows', owner, owner, mobile.rows(body, 1))
            cx.issue('copy_if', response, owner, owner)
    cx.release(owner)
    cx.release(mobile)
    active = cx.temp(rows, 1)
    cx.issue('sum_cols', active, current[5])
    live = cx.binary('ge', current[0], 0)
    cx.issue('mul', live, live, current[3])
    cx.issue('ge', active, active, 1)
    cx.issue('mul', live, live, active)
    cx.issue('mul', live, live, response)
    cx.release(active)
    cx.release(response)
    zero = _filled(cx, rows)
    for slot in range(rows - 1):
        match, flipped = _match(cx, current, (*current[:3], live), slot, live)
        count = rows - slot - 1
        cx.issue('copy_if', live.rows(slot + 1, count), zero.rows(0, count), match.rows(slot + 1, count))
        cx.release(match)
        cx.release(flipped)
    cx.release(zero)
    for src, dst in zip(current, saved, strict=True):
        cx.issue('fill', dst, dst, 0)
        _issue(cx, 'choose', dst, src, live)
    return live


def _rotate(cx, frame, vector, to_world):
    transform = _math.emit_mat_t_vec if to_world else _math.emit_mat_vec
    result = cx.temp(*vector.shape)
    for offset in (0, 3):
        part = transform(cx, frame, vector.cols(offset, 3))
        cx.issue('copy', result.cols(offset, 3), part)
        cx.release(part)
    return result


def _transfer(cx, old, current, live, source, seed):
    fields = cx.fields
    local = cx.select(old[5], fields['old_impulse'], 0.)
    world = _rotate(cx, old[4], local, True)
    cx.release(local)
    rows = live.shape[0]
    selected = _filled(cx, rows, 6)
    reverse = _filled(cx, rows)
    index = cx.temp(rows, 1, nl.int32)
    cx.issue('fill', source, source, -1)
    for slot in reversed(range(world.shape[0])):
        match, flipped = _match(cx, current, old, slot, live)
        cx.issue('fill', index, index, slot)
        cx.issue('copy_if', source, index, match)
        cx.issue('copy_if', reverse, flipped, match)
        _issue(cx, 'choose', selected, world.rows(slot, 1), match)
        cx.release(match)
        cx.release(flipped)
    cx.release(index)
    cx.release(world)
    negative = cx.binary('neg', selected)
    _issue(cx, 'choose', selected, negative, reverse)
    cx.release(negative)
    cx.release(reverse)
    projected = _rotate(cx, current[4], selected, False)
    cx.release(selected)
    # Clip by compare-and-copy: vector max/min ignore NaN, so a diverged impulse would become a finite bound.
    # A comparison with NaN is false, so NaN stays; finite values match min(max(x, lower), upper).
    outside = cx.temp(*projected.shape)
    cx.issue('greater', outside, fields['lower'], projected)
    _issue(cx, 'choose', projected, fields['lower'], outside)
    cx.issue('greater', outside, projected, fields['upper'])
    _issue(cx, 'choose', projected, fields['upper'], outside)
    cx.release(outside)
    found = cx.binary('ge', source, 0)
    cx.issue('fill', seed, seed, 0.)
    cx.issue('copy_if', seed, projected, current[5])
    cx.issue('fill', projected, projected, 0.)
    _issue(cx, 'choose', projected, seed, found)
    cx.issue('copy', seed, projected)
    cx.release(projected)
    return found


def _commit(cx, current, seed, found, ordinal):
    fields = cx.fields
    bodies = ordinal.shape[0]
    applied = _rotate(cx, current[4], seed, True)
    total = _filled(cx, bodies, 6)
    owner = cx.temp(bodies, 1)
    term = cx.temp(bodies, 6)
    for end, operation in enumerate(('sub', 'add')):
        arm = fields['arm'].cols(end * 3, 3)
        torque = _math.emit_cross(cx, arm, applied.cols(0, 3))
        impulse = cx.binary('copy', applied)
        cx.issue('add', impulse.cols(3, 3), torque, applied.cols(3, 3))
        cx.release(torque)
        for slot in range(seed.shape[0]):
            _issue(cx, 'equal', owner, ordinal, current[2].rows(slot, 1).cols(end))
            cx.issue('mul_rows', owner, owner, found.rows(slot, 1))
            cx.issue('fill', term, term, 0.)
            _issue(cx, 'choose', term, impulse.rows(slot, 1), owner)
            cx.issue(operation, total, total, term)
        cx.release(impulse)
    for tile in (owner, term, applied):
        cx.release(tile)
    angular = _math.emit_mat_vec(cx, fields['inv_inertia'], total.cols(3, 3))
    cx.issue('copy', total.cols(3, 3), angular)
    cx.release(angular)
    for col in range(3):
        cx.issue('mul', total.cols(col), total.cols(col), fields['inv_mass'])
    changed = cx.binary('mask_bits', total, 0x7fffffff)
    cx.issue('add', total, fields['velocity'], total)
    cx.issue('copy', fields['updated'], fields['velocity'])
    cx.issue('copy_if', fields['updated'], total, changed)
    cx.release(changed)
    cx.release(total)


def emit(cx, model, constants):
    old, current, saved = [[cx.fields[prefix + name] for name in _FRAME] for prefix in ('old_', '', 'next_')]
    ordinal = cx.temp(cx.fields['velocity'].shape[0], 1, nl.int32)
    for body in range(ordinal.shape[0]):
        row = ordinal.rows(body, 1)
        cx.issue('fill', row, row, body)
    live = _snapshot(cx, current, saved, ordinal)
    found = _transfer(cx, old, saved, live, cx.fields['source'], cx.fields['impulse'])
    cx.release(live)
    _commit(cx, saved, cx.fields['impulse'], found, ordinal)
    cx.release(found)
    cx.release(ordinal)


def build(m=None, G=1, *, nold=None, nslot=None, nbody=None):
    if m is not None:
        nslot = m.njnt if nslot is None else nslot
        nbody = m.nbody if nbody is None else nbody
        return m.cache((__name__, G, nold, nslot, nbody), lambda: build(G=G, nold=nold, nslot=nslot, nbody=nbody))
    nold = nslot if nold is None else nold
    if any(type(size) is not int or size < 1 for size in (nold, nslot, nbody)):
        raise ValueError('expected positive physical slot and body counts')
    cx = _conv.Context(G)

    def frame(count):
        return [cx.temp(count, width, nl.float32 if width == 9 else nl.int32) for width in (1, 1, 2, 1, 9, 6)]

    inputs = frame(nold) + [cx.temp(nold, 6)] + frame(nslot) + [cx.temp(nslot, 6) for _ in range(3)]
    inputs.extend(cx.temp(nbody, width) for width in (1, 9, 6))
    results = [cx.temp(nslot, 1, nl.int32), cx.temp(nbody, 6), *frame(nslot), cx.temp(nslot, 6)]
    cx.fields.update(zip(BINDING.reads + BINDING.writes, inputs + results, strict=True))
    emit(cx, m, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(tile.slot for tile in results)
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(old_id, old_type, old_body, old_valid, old_frame, old_active, old_impulse,
               joint_id, joint_type, body_id, valid, frame, active, arm, lower, upper, inv_mass, inv_inertia, velocity):
        slots = [nl.ndarray(shape, dtypes[idx], buffer=nl.sbuf) for idx, shape in enumerate(shapes)]
        sources = (old_id, old_type, old_body, old_valid, old_frame, old_active, old_impulse,
                   joint_id, joint_type, body_id, valid, frame, active, arm, lower, upper,
                   inv_mass, inv_inertia, velocity)
        for idx, src in enumerate(sources):
            nisa.dma_copy(dst=slots[idx], src=src)
        _execute(slots, ops)
        result = []
        for idx in outputs:
            target = nl.ndarray(shapes[idx], dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[idx])
            result.append(target)
        return tuple(result)

    types = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:len(inputs)])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], types)


def run(history, joints, arm, lower, upper, inv_mass, inv_inertia, velocity, *, G=1):
    """Simulate independent physical batches; no previous or current buffer is overwritten."""
    nenv, nslot = joints.valid.shape
    nold = history.joints.valid.shape[1]
    nbody = velocity.shape[1]
    if velocity.dtype != np.float32:
        raise TypeError('expected float32 velocity')
    for record in (history.joints, joints):
        for field in record[:3]:
            if field.dtype.kind not in 'iu' or (field < -2**31).any() or (field >= 2**31).any():
                raise ValueError('expected int32-compatible joint keys')
    ends = joints.body_id[joints.valid & (joints.joint_id >= 0) & joints.active.any(axis=-1)]
    if ((ends < 0) | (ends >= nbody)).any() or (ends[:, 0] == ends[:, 1]).any():
        raise ValueError('expected distinct in-range endpoints')
    if not nenv or not nslot:
        snapshot = type(joints)(*(field.copy() for field in joints))
        return WarmStart(np.empty((nenv, nslot), np.int64), velocity.copy(),
                         type(history)(snapshot, np.empty(joints.active.shape, np.float32)))
    old = (*history.joints, history.impulse)
    if not nold:
        old = tuple(np.zeros((nenv, 1, *field.shape[2:]), field.dtype) for field in old)
    bounds = tuple(np.broadcast_to(limit, joints.active.shape) for limit in (lower, upper))
    inputs = (*old, *joints, arm, *bounds, inv_mass, inv_inertia, velocity)
    data = SimpleNamespace(nenv=nenv, **dict(zip(BINDING.reads, inputs, strict=True)))
    kernel = build(G=G, nold=max(nold, 1), nslot=nslot, nbody=nbody)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    templates = (np.empty((nenv, nslot), np.int64), velocity, *joints, np.empty(joints.active.shape, np.float32))
    source, updated, *saved, seed = [np.concatenate(parts).reshape(-1, *template.shape[1:])[:nenv].astype(
        template.dtype, copy=False) for parts, template in zip(zip(*batches, strict=True), templates, strict=True)]
    return WarmStart(source, updated, type(history)(type(joints)(*saved), seed))
