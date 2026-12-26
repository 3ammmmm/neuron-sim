# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_sensor.c (MuJoCo 4.1.0).
# Changes: resident masked reduction.
"""Select one current contact slot without decoding or writing sensor records."""

import nki.isa as nisa
import nki.language as nl

from neuron_sim.runtime import conv as _conv


def execute_ops(slots, ops, lower=_conv.execute_ops):
    for op, dest, left, right in ops:
        if op in ('force_equal', 'contact_id_less'):
            integer = op == 'contact_id_less'
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right), op=nl.less if integer else nl.equal,
                               engine=nisa.engine.gpsimd if integer else nisa.vector_engine)
        else:
            lower(slots, ((op, dest, left, right),))


def emit(cx, matched, forcetorque, contact_id=None):
    """Borrow mask[S,K], wrench[K,6], optional int32 C ids[K,1]; own slot/valid[S,1]."""
    sensors, count = matched.shape
    if forcetorque.shape != (count, 6) or cx.dtypes[forcetorque.slot] != nl.float32:
        raise ValueError('expected float32 forcetorque[K,6]')
    if contact_id is not None and (contact_id.shape != (count, 1) or cx.dtypes[contact_id.slot] != nl.int32):
        raise ValueError('expected int32 contact_id[K,1]')
    slot, valid = cx.temp(sensors, 1, nl.int32), cx.temp(sensors, 1)
    if not sensors:
        return slot, valid
    cx.issue('fill', slot, slot, -1)
    cx.issue('fill', valid, valid, 0)
    if not count:
        return slot, valid

    score = cx.binary('mul', forcetorque.cols(0))
    for axis in (1, 2):
        square = cx.binary('mul', forcetorque.cols(axis))
        cx.issue('add', score, score, square)
        cx.release(square)

    best, index = cx.temp(1, 1), cx.temp(1, 1, nl.int32)
    take = cx.temp(1, 1)
    if contact_id is not None:
        best_id, earlier = cx.temp(1, 1, nl.int32), cx.temp(1, 1, nl.int32)
        equal = cx.temp(1, 1)
    for sensor in range(sensors):
        target = slot.rows(sensor, 1)
        cx.issue('fill', best, best, -1)
        if contact_id is not None:
            cx.issue('fill', best_id, best_id, 0)
        for current in range(count):
            value = score.rows(current, 1)
            cx.issue('greater', take, value, best)
            if contact_id is not None:
                original = contact_id.rows(current, 1)
                cx.ops.append(('force_equal', equal.ref(), value.ref(), best.ref()))
                cx.ops.append(('contact_id_less', earlier.ref(), original.ref(), best_id.ref()))
                cx.instructions['Vector'] += 1
                cx.instructions['GpSimd'] += 1
                cx.issue('mul', equal, equal, earlier)
                cx.issue('add', take, take, equal)
            cx.issue('mul', take, take, matched.rows(sensor, 1).cols(current))
            cx.issue('copy_if', best, value, take)
            if contact_id is not None:
                cx.issue('copy_if', best_id, original, take)
            cx.issue('fill', index, index, current)
            cx.issue('copy_if', target, index, take)
        cx.issue('ge', valid.rows(sensor, 1), best, 0)
    for tile in (score, best, index, take):
        cx.release(tile)
    if contact_id is not None:
        for tile in (best_id, earlier, equal):
            cx.release(tile)
    return slot, valid
