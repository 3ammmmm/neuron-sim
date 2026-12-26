"""Batched, stateful reference-frame handover on resident NKI tiles."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.types import Binding, make_data_class


class HandoverState(NamedTuple):
    anchor: np.ndarray
    compensation: np.ndarray
    world_to_view: np.ndarray
    relative: np.ndarray
    bridges: np.ndarray
    known: np.ndarray


class HandoverResult(NamedTuple):
    source: np.ndarray
    valid: np.ndarray
    compensation: np.ndarray
    relative: np.ndarray
    state: HandoverState


BINDING = Binding('view_frame_handover', ('frames', 'target', 'visible', 'priority', 'reset', *HandoverState._fields),
                  ('source', 'valid', *HandoverState._fields))
_Data = make_data_class(BINDING.reads + ('source', 'valid'))


def bind(frames, target, valid, priority, *, state=None, reset_ids=()):
    frames, target, valid, priority = map(np.asarray, (frames, target, valid, priority))
    if frames.ndim != 3 or not frames.shape[1] or frames.shape[2] != 7:
        raise ValueError('expected frames[E,C,7] with C > 0')
    size, count = frames.shape[:2]
    if frames.dtype != np.float32 or target.dtype != np.float32 or target.shape != (size, 7):
        raise ValueError('expected float32 frames and target[E,7]')
    if valid.dtype != bool or valid.shape != (size, count):
        raise ValueError('expected boolean valid[E,C]')
    expected = set(range(count))
    if (priority.shape not in ((count,), valid.shape) or priority.dtype.kind not in 'iu'
            or any(set(row) != expected for row in priority.reshape(-1, count))):
        raise ValueError('priority must permute the frame IDs')
    ids = np.asarray(reset_ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu'):
        raise ValueError('expected integer reset IDs')
    if (ids < 0).any() or (ids >= size).any():
        raise IndexError('reset_ids outside batch')
    reset = np.full(size, state is None, bool)
    reset[ids.astype(np.int64)] = True
    if state is None:
        state = HandoverState(np.zeros(size, np.int64), *(np.zeros_like(target) for _ in range(3)),
                              np.zeros_like(frames), np.zeros_like(valid))
    if (state.anchor.shape != (size,) or state.anchor.dtype.kind not in 'iu' or state.known.shape != valid.shape
            or state.known.dtype != bool or any(pose.shape != shape or pose.dtype != np.float32 for pose, shape in
                                               zip(state[1:5], [target.shape] * 3 + [frames.shape], strict=True))):
        raise ValueError('state must match batch, candidate count and precision')
    return _Data(size, np.float32, frames, target, valid, np.broadcast_to(priority, valid.shape), reset, *state,
                 np.empty(size, np.int64), np.empty(size, bool))


def unpack(data):
    state = HandoverState(*(getattr(data, name) for name in HandoverState._fields))
    return HandoverResult(data.source, data.valid, state.compensation, state.relative, state)


def _execute(slots, ops):
    for instruction in ops:
        op, dest, left, right = instruction
        if op == 'equal_id':
            nisa.tensor_scalar(dst=_conv._view(slots, dest), data=_conv._view(slots, left), op0=nl.equal,
                               operand0=right, engine=nisa.vector_engine)
        elif op == 'commit':
            dst = _conv._view(slots, dest)
            src = _conv._view(slots, left)
            mask = _conv._view(slots, right).view(nl.uint32)
            for axis in (2, 3):
                if src.shape[axis] != dst.shape[axis]:
                    src = src.broadcast(axis, dst.shape[axis])
                if mask.shape[axis] != dst.shape[axis]:
                    mask = mask.broadcast(axis, dst.shape[axis])
            nisa.tensor_copy_predicated(dst=dst, src=src, predicate=mask)
        else:
            _conv.execute_ops(slots, (instruction,))


def _commit(cx, dst, value, mask):
    cx.ops.append(('commit', dst.ref(), value.ref(), mask.ref()))
    cx.instructions['Vector'] += 1


def _equal(cx, value, index):
    result = cx.temp(*value.shape)
    cx.ops.append(('equal_id', result.ref(), value.ref(), index))
    cx.instructions['Vector'] += 1
    return result


def _compose(cx, left, right):
    rotation = left.cols(3, 4)
    position = _math.emit_rotate(cx, right.cols(0, 3), rotation)
    cx.issue('add', position, position, left.cols(0, 3))
    product = _math.emit_quat_mul(cx, rotation, right.cols(3, 4))
    unit = _math._normalize_quat(cx, product)
    result = _math._join(cx, position, unit)
    _math._release(cx, position, product, unit)
    return result


def _inverse(cx, pose):
    rotation = _math.emit_quat_inv(cx, pose.cols(3, 4))
    position = _math.emit_rotate(cx, pose.cols(0, 3), rotation)
    cx.issue('neg', position, position)
    result = _math._join(cx, position, rotation)
    _math._release(cx, position, rotation)
    return result


def _choose(cx, count):
    fields = cx.fields
    order, source = fields['priority'], fields['source']
    ordered = cx.temp(1, count, nl.int32)
    cx.issue('fill', ordered, ordered, 0)
    for index in range(count):
        match = _equal(cx, order, index)
        _commit(cx, ordered, fields['visible'].rows(index, 1), match)
        cx.release(match)
    cx.issue('fill', source, source, -1)
    for rank in reversed(range(count)):
        cx.issue('copy_if', source, order.cols(rank), ordered.cols(rank))
    cx.release(ordered)
    cx.issue('ge', fields['valid'], source, 0)


def emit(cx):
    fields = cx.fields
    frames, visible, reset = fields['frames'], fields['visible'], fields['reset']
    anchor, compensation, world, relative, bridges, known = (fields[name] for name in HandoverState._fields)
    count = frames.shape[0]
    source, active = fields['source'], fields['valid']
    _choose(cx, count)
    identity = cx.binary('fill', world, 0.)
    cx.issue('fill', identity.cols(3), identity.cols(3), 1.)
    for pose in (compensation, world, relative, bridges):
        _commit(cx, pose, identity, reset)
    clear = cx.temp(1, 1, nl.int32)
    cx.issue('fill', clear, clear, -1)
    cx.issue('copy_if', anchor, clear, reset)
    cx.issue('fill', clear, clear, 0)
    zero = cx.binary('fill', anchor, 0.)
    _commit(cx, known, clear, reset)

    selected, old, bridge = (cx.binary('copy', identity) for _ in range(3))
    old_visible, cached = (cx.temp(1, 1, nl.int32) for _ in range(2))
    observed = cx.temp(count, 1, nl.int32)
    cx.issue('copy', observed, visible)
    for flag in (old_visible, cached):
        cx.issue('fill', flag, flag, 0)
    for index in range(count):
        new_id, old_id = _equal(cx, source, index), _equal(cx, anchor, index)
        frame = frames.rows(index, 1)
        _commit(cx, selected, frame, new_id)
        _commit(cx, old, frame, old_id)
        _commit(cx, bridge, bridges.rows(index, 1), new_id)
        cx.issue('copy_if', cached, known.rows(index, 1), new_id)
        cx.issue('copy_if', old_visible, visible.rows(index, 1), old_id)
        cx.issue('copy_if', observed.rows(index, 1), clear, new_id)
        _math._release(cx, new_id, old_id)

    delta = cx.binary('sub', source, anchor)
    same = _equal(cx, delta, 0)
    changed = cx.binary('ge', anchor, 0)
    cx.issue('mul', changed, changed, active)
    cx.issue('copy_if', changed, zero, same)
    overlap = cx.binary('mul', changed, old_visible)
    cx.issue('mul', cached, cached, changed)
    cx.issue('copy_if', cached, clear, overlap)
    rebase = cx.binary('sub', changed, cached)
    _math._release(cx, delta, same, old_visible)
    _commit(cx, compensation, bridge, cached)
    _math._release(cx, bridge, cached)

    reference = cx.binary('copy', selected)
    _commit(cx, reference, old, overlap)
    inverse = _inverse(cx, reference)
    candidate = _compose(cx, compensation, inverse)
    moving = cx.binary('sub', active, rebase)
    cx.issue('add', moving, moving, overlap)
    _commit(cx, world, candidate, moving)
    _math._release(cx, reference, old, inverse, candidate, moving, overlap)
    rebased = _compose(cx, world, selected)
    _commit(cx, compensation, rebased, rebase)
    _math._release(cx, selected, rebased, rebase)
    cx.issue('copy_if', anchor, source, active)
    _commit(cx, known, clear, changed)
    _math._release(cx, clear, zero, changed)

    worlds = cx.temp(count, 7)
    for index in range(count):
        cx.issue('copy', worlds.rows(index, 1), world)
    fresh = _compose(cx, worlds, frames)
    _commit(cx, bridges, fresh, observed)
    cx.issue('copy_if', known, visible, observed)
    _math._release(cx, worlds, fresh, observed, identity)

    current = _compose(cx, world, fields['target'])
    quat = current.cols(3, 4)
    dot = cx.temp(1, 1)
    _math._products(cx, dot, ((quat.cols(col), relative.cols(col + 3)) for col in range(4)))
    flip = cx.binary('lt', dot, 0.)
    opposite = cx.binary('neg', quat)
    _commit(cx, quat, opposite, flip)
    _commit(cx, relative, current, active)
    _math._release(cx, dot, flip, opposite, current)


def build(count, G=1):
    if count < 1:
        raise ValueError('expected a positive candidate count')
    cx = _conv.Context(G)
    integers = ('visible', 'priority', 'reset', 'anchor', 'known', 'source', 'valid')
    for name in BINDING.reads + ('source', 'valid'):
        rows = count if name in ('frames', 'visible', 'bridges', 'known') else 1
        width = count if name == 'priority' else (1 if name in integers else 7)
        cx.fields[name] = cx.temp(rows, width, nl.int32 if name in integers else nl.float32)
    emit(cx)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    targets = tuple(cx.fields[name].slot for name in BINDING.writes)
    inputs = tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads)
    cx.instructions['DMA'] = len(inputs) + len(targets)

    @nki.jit
    def kernel(frames, target, visible, priority, reset, anchor, compensation, world_to_view, relative, bridges, known):
        args = (frames, target, visible, priority, reset, anchor, compensation, world_to_view, relative, bridges, known)
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(len(args)):
            nisa.dma_copy(dst=slots[index], src=args[index])
        _execute(slots, ops)
        results = tuple(nl.ndarray(shapes[slot], dtypes[slot], buffer=nl.shared_hbm) for slot in targets)
        for index, slot in enumerate(targets):
            nisa.dma_copy(dst=results[index], src=slots[slot])
        return results

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], inputs)


def view_frame_handover(frames, target, valid, priority, *, state=None, reset_ids=(), kernel=None):
    data = bind(frames, target, valid, priority, state=state, reset_ids=reset_ids)
    if kernel is None:
        kernel = build(data.frames.shape[1])
    return unpack(kernel.simulate(data))
