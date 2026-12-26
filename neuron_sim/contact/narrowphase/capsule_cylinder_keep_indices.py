# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c (MuJoCo 4.1.0).
# Changes: batched ordered queries.
"""Select distinct legacy CCD contacts from four ordered queries in caller SBUF."""

import nki.language as nl

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="capsule_cylinder_keep_indices",
    summary="Select distinct legacy capsule-cylinder contacts from four ordered queries.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)


def emit(cx, main_pos, valid, pos, tolerance):
    """Borrow [1,3], [4,1] hit bits, [4,3], [1,1] nonnegative distance tiles.

    Return owned int32 [5,1] original indices (-1 padding) and [1,1] prefix length.
    Source zero is the main contact and is always present.
    """
    limit = cx.binary('mul', tolerance, tolerance)
    points = [main_pos, *(pos.rows(query, 1) for query in range(4))]
    history = []
    count = cx.temp(1, 1, nl.int32)
    cx.issue('fill', count, count, 1)
    for source in range(1, 5):
        keep = cx.binary('copy', valid.rows(source - 1, 1))
        for previous in range(source):
            delta = cx.binary('sub', points[source], points[previous])
            cx.issue('mul', delta, delta, delta)
            squared = cx.temp(1, 1)
            cx.issue('sum_cols', squared, delta)
            cx.release(delta)
            far = cx.binary('greater', squared, limit)
            cx.release(squared)
            if previous:
                cx.issue('mul', far, keep, far)
                cx.issue('copy_if', keep, far, history[previous - 1])
            else:
                cx.issue('mul', keep, keep, far)
            cx.release(far)
        history.append(keep)
    cx.release(limit)

    indices = cx.temp(5, 1, nl.int32)
    cx.issue('fill', indices, indices, -1)
    cx.issue('fill', indices.rows(0, 1), count, 0)
    label = cx.temp(1, 1, nl.int32)
    increment = cx.temp(1, 1, nl.int32)
    for source in range(4, 0, -1):
        keep = history[source - 1]
        for slot in range(5 - source, 1, -1):
            cx.issue('copy_if', indices.rows(slot, 1), indices.rows(slot - 1, 1), keep)
        cx.issue('fill', label, label, source)
        cx.issue('copy_if', indices.rows(1, 1), label, keep)
        cx.issue('copy', increment, keep)
        cx.issue('add', count, count, increment)
        cx.release(keep)
    cx.release(increment)
    cx.release(label)
    return indices, count
