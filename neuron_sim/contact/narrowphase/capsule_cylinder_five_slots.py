# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c (MuJoCo 4.1.0).
# Changes: dispatch batched pairs.
"""NKI port of the pair-local candidate write."""

from operator import index

from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="capsule_cylinder_five_slots",
    summary="Write up to five capsule-cylinder records into a five-slot candidate interval.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)


def emit(cx, cand_dist, cand_pos, cand_frame, interval, count, valid, dist, pos, frame):
    """Replace (start, 5) in disjoint resident tables; never pack across holes.

    count specifies how many marked records to consume per environment (0..5).
    valid contains 0/1 flags; padding after the last record need not be cleared.
    All inputs are borrowed. The caller retains the updated SBUF tables.
    """
    start, width = map(index, interval)
    capacity = cand_dist.shape[0]
    if width != 5 or start < 0 or start + width > capacity:
        raise ValueError('expected a five-slot interval inside the candidate table')
    rows = valid.shape[0]
    fields = ((cand_dist, dist, 1, CONTACT_INACTIVE_DIST), (cand_pos, pos, 3, 0), (cand_frame, frame, 9, 0))
    if (count.shape != (1, 1) or valid.shape != (rows, 1) or rows > width
            or any(table.shape != (capacity, cols) or local.shape != (rows, cols) for table, local, cols, _ in fields)):
        raise ValueError('candidate table or local record shape mismatch')

    for table, _, _, fill in fields:
        target = table.rows(start, width)
        cx.issue('fill', target, target, fill)
    if rows:
        remaining = cx.temp(1, 1)
        cx.issue('copy', remaining, count)
        mask = cx.temp(rows, 1)
        for row in range(rows):
            active = mask.rows(row, 1)
            cx.issue('ge', active, remaining, 1)
            cx.issue('mul', active, active, valid.rows(row, 1))
            if row + 1 < rows:
                cx.issue('sub', remaining, remaining, active)
        cx.release(remaining)
        for table, local, cols, _ in fields:
            target = table.rows(start, rows)
            for col in range(cols):
                cx.issue('copy_if', target.cols(col), local.cols(col), mask)
        cx.release(mask)
