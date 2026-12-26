# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_sensor.c (MuJoCo 4.1.0).
# Changes: resident masked reduction. Batched single-slot REDUCE_MINDIST.
"""Select the source slot of each sensor's nearest matching contact."""

import nki.isa as nisa
import nki.language as nl

from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.slots.sensor_contact_match import kernel as _sensor_contact_match


def execute_ops(slots, ops, lower=_sensor_contact_match.execute_ops):
    """Lower the reduction inline, including any upstream contact matching ops."""
    for op, dest, left, right in ops:
        if op == 'mindist_slots':
            dst = _conv._view(slots, dest)
            nisa.iota(dst=dst, pattern=[[0, dst.shape[1]], [1, dst.shape[3]]])
        elif op == 'mindist_equal':
            dist = _conv._view(slots, left)
            minimum = _conv._view(slots, right).broadcast(3, dist.shape[3])
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=dist, data2=minimum, op=nl.equal,
                               engine=nisa.vector_engine)
        else:
            lower(slots, ((op, dest, left, right),))


def emit(cx, mask, contact_dist):
    """Borrow [S,K] match bits and [K,1] distances; return owned [S,1] (0/1, int32 slot)."""
    sensors, count = mask.shape
    if contact_dist.shape != (count, 1):
        raise ValueError('expected mask[S,K] and contact_dist[K,1]')
    valid = cx.temp(sensors, 1)
    index = cx.temp(sensors, 1, nl.int32)
    if not sensors:
        return valid, index
    if not count:
        for tile in (valid, index):
            cx.issue('fill', tile, tile, 0)
        return valid, index

    distances = _sensor_contact_match._slot_row(cx, contact_dist)
    slots = cx.temp(1, count)
    cx.ops.append(('mindist_slots', slots.ref(), None, None))
    cx.instructions['GpSimd'] += 1
    for sensor in range(sensors):
        matches = mask.rows(sensor, 1)
        masked = cx.select(matches, distances, float('inf'))
        minimum = cx.temp(1, 1)
        cx.issue('min_cols', minimum, masked)
        cx.ops.append(('mindist_equal', masked.ref(), distances.ref(), minimum.ref()))
        cx.instructions['Vector'] += 1
        cx.issue('mul', masked, masked, matches)
        candidates = cx.select(masked, slots, count)
        cx.issue('min_cols', minimum, candidates)
        active = valid.rows(sensor, 1)
        cx.issue('lt', active, minimum, count)
        cx.issue('mul', index.rows(sensor, 1), minimum, active)
        for tile in (candidates, minimum, masked):
            cx.release(tile)
    cx.release(slots)
    cx.release(distances)
    return valid, index
