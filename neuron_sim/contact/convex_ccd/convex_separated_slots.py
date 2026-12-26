# Copyright 2023 DeepMind Technologies Limited
# Copyright 2024 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/collision_convex.py, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0).
# Changes: batched hull pairs; batched feature clipping.
"""NKI slot fill from the separated branch of the narrowphase_convex_convex reference."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="convex_separated_slots",
    summary="NKI slot fill from the separated branch of the convex pair narrowphase.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)


def emit(cx, depth, pos, frame, margin):
    """Expand one already-separated world-space record; margin is static per pair.

    Inputs are single SBUF rows. Return caller-owned four-row cand_dist,
    cand_pos and cand_frame tiles (widths 1, 3 and 9, respectively).
    """
    if (depth.shape, pos.shape, frame.shape) != ((1, 1), (1, 3), (1, 9)):
        raise ValueError('expected one distance, world position and flattened frame per environment')
    cand_dist, cand_pos, cand_frame = (cx.temp(4, width) for width in (1, 3, 9))
    cx.issue('copy', cand_dist.rows(0, 1), depth)
    empty = cand_dist.rows(1, 3)
    cx.issue('fill', empty, empty, max(1., float(margin)))
    for slot in range(4):
        cx.issue('copy', cand_pos.rows(slot, 1), pos)
        cx.issue('copy', cand_frame.rows(slot, 1), frame)
    return cand_dist, cand_pos, cand_frame
