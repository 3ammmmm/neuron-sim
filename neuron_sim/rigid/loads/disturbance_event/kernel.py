"""Scheduled body wrenches. Count selects a live prefix of each fixed-size event row."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math.kernel import emit_cross, emit_rotate
from neuron_sim.types import Binding

BINDING = Binding('disturbance_event',
                  ('step', 'start', 'stop', 'body_id', 'count', 'reset', 'local_pos', 'force', 'torque',
                   'xpos', 'xquat', 'xipos', 'xfrc_applied', 'prev_user', 'prev_disturbance'),
                  ('total', 'active', 'user', 'disturbance'))


def execute_ops(slots, ops):
    for instruction in ops:
        op, dest, left, right = instruction
        if op == 'before':
            nisa.tensor_tensor(dst=conv._view(slots, dest), data1=conv._view(slots, left),
                               data2=conv._view(slots, right), op=nl.less, engine=nisa.engine.gpsimd)
        elif op == 'expand':
            dst = conv._view(slots, dest)
            src = conv._view(slots, left).broadcast(right, dst.shape[right])
            nisa.tensor_copy(dst=dst, src=src, engine=nisa.vector_engine)
        else:
            conv.execute_ops(slots, (instruction,))


def _expand(cx, source, axis, size):
    shape = list(source.shape)
    shape[axis] = size
    result = cx.temp(*shape, cx.dtypes[source.slot])
    cx.ops.append(('expand', result.ref(), source.ref(), axis + 2))
    cx.instructions['Vector'] += 1
    return result


def _schedule(cx, capacity):
    fields = cx.fields
    tick = _expand(cx, fields['step'], 0, capacity)
    before = cx.temp(capacity, 1, nl.int32)
    enabled = cx.temp(capacity, 1)
    for slot in range(capacity):
        cx.issue('ge', enabled.rows(slot, 1), fields['count'], slot + 1)
    for name in ('start', 'stop'):
        cx.ops.append(('before', before.ref(), tick.ref(), fields[name].ref()))
        cx.instructions['GpSimd'] += 1
        mask = cx.binary('copy', before)
        if name == 'start':
            cx.issue('lt', mask, mask, 1.)
        cx.issue('mul', enabled, enabled, mask)
        cx.release(mask)
    cx.release(tick)
    cx.release(before)
    return enabled


def _baseline(cx):
    fields = cx.fields
    old, delta = fields['prev_user'], fields['prev_disturbance']
    applied, user = fields['xfrc_applied'], fields['user']
    keep = cx.binary('lt', fields['reset'], 1)
    row = _expand(cx, keep, 1, 6)
    carried = cx.binary('abs', delta)
    cx.issue('le', carried, carried, 0.)
    cx.issue('lt', carried, carried, 1.)
    cx.issue('mul_rows', carried, carried, row)
    cx.issue('add', user, old, delta)
    cx.issue('sub', user, applied, user)
    cx.issue('add', user, old, user)
    cx.issue('lt', carried, carried, 1.)
    cx.issue('copy_if', user, applied, carried)
    for tile in (keep, row, carried):
        cx.release(tile)


def emit(cx, nbody, capacity):
    fields = cx.fields
    _baseline(cx)
    enabled = _schedule(cx, capacity)
    offset = cx.binary('sub', fields['xpos'], fields['xipos'])
    arm, quat = cx.temp(capacity, 3), cx.temp(capacity, 4)
    active = cx.temp(capacity, 1)
    loads = fields['disturbance']
    for tile in (arm, quat, active, loads):
        cx.issue('fill', tile, tile, 0.)
    targets = []
    for body in range(1, nbody):
        match = cx.binary('ge', fields['body_id'], body)
        upper = cx.binary('lt', fields['body_id'], body + 1)
        cx.issue('mul', match, match, upper)
        cx.release(upper)
        cx.issue('mul', match, match, enabled)
        cx.issue('add', active, active, match)
        targets.append(match)
        for dest, pose in ((arm, offset), (quat, fields['xquat'])):
            source = _expand(cx, pose.rows(body, 1), 0, capacity)
            predicate = _expand(cx, match, 1, dest.shape[1])
            cx.issue('copy_if', dest, source, predicate)
            cx.release(source)
            cx.release(predicate)
    cx.release(offset)
    cx.release(enabled)
    cx.issue('copy', fields['active'], active)
    valid = _expand(cx, active, 1, 3)
    cx.release(active)
    point, force, torque = (cx.select(valid, fields[name], 0.) for name in ('local_pos', 'force', 'torque'))
    cx.release(valid)
    rotated = emit_rotate(cx, point, quat)
    cx.issue('add', arm, arm, rotated)
    moment = emit_cross(cx, arm, force)
    cx.issue('add', moment, torque, moment)
    for tile in (point, quat, rotated, arm, torque):
        cx.release(tile)
    wrench = cx.temp(capacity, 6)
    cx.issue('copy', wrench.cols(0, 3), force)
    cx.issue('copy', wrench.cols(3, 3), moment)
    cx.release(force)
    cx.release(moment)
    for body, match in enumerate(targets, 1):
        predicate = _expand(cx, match, 1, 6)
        selected = cx.select(predicate, wrench, 0.)
        dest = loads.rows(body, 1)
        for slot in range(capacity):
            cx.issue('add', dest, dest, selected.rows(slot, 1))
        for tile in (predicate, selected, match):
            cx.release(tile)
    cx.release(wrench)
    cx.issue('add', fields['total'], fields['user'], loads)


def build(nbody, capacity, G=1):
    """Build for a body count (or Model) and a positive fixed capacity.

    Use int32 clocks, targets and counts, a 0/1 reset per environment and zero
    history on the first frame. Feed total back as xfrc_applied on later frames.
    """
    if hasattr(nbody, 'nbody'):
        model = nbody
        return model.cache((__name__, capacity, G), lambda: build(model.nbody, capacity, G))
    if nbody < 1 or capacity < 1:
        raise ValueError('expected positive body and slot counts')
    cx = conv.Context(G)
    integers = ('step', 'start', 'stop', 'body_id', 'count', 'reset', 'active')
    for name in (*BINDING.reads, *BINDING.writes):
        if name in ('step', 'count', 'reset'):
            shape = (1, 1)
        elif name in integers:
            shape = (capacity, 1)
        elif name in ('local_pos', 'force', 'torque'):
            shape = (capacity, 3)
        elif name in ('xpos', 'xquat', 'xipos'):
            shape = (nbody, 4 if name == 'xquat' else 3)
        else:
            shape = (nbody, 6)
        cx.fields[name] = cx.temp(*shape, nl.int32 if name in integers else nl.float32)
    emit(cx, nbody, capacity)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(step, start, stop, body_id, count, reset, local_pos, force, torque, xpos, xquat, xipos,
               xfrc_applied, prev_user, prev_disturbance):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((step, start, stop, body_id, count, reset, local_pos, force, torque,
                                        xpos, xquat, xipos, xfrc_applied, prev_user, prev_disturbance)):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm) for index in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        return result[0], result[1], result[2], result[3]

    inputs = tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads)
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       kernel, shapes[:len(inputs)], inputs)
