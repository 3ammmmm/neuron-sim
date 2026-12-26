# Copyright 2024 DeepMind Technologies Limited
# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_gjk.c, src/engine/engine_collision_convex.c (MuJoCo 4.1.0).
# Changes: batched support pairs; uncached vertex search.
"""World-space support witnesses for pairs of convex vertex sets."""

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="convex_support_pair",
    summary="World-space support witnesses for pairs of convex vertex sets.",
    reference=("support_pair",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def _support(vert, pos, mat, direction):
    local_dir = (mat * direction[..., :, None]).sum(axis=-2)
    index = (vert * local_dir[..., None, :]).sum(axis=-1).argmax(axis=-1)
    vert = np.broadcast_to(vert, index.shape + vert.shape[-2:])
    point = np.take_along_axis(vert, index[..., None, None], axis=-2)[..., 0, :]
    return pos + (mat * point[..., None, :]).sum(axis=-1), index


def support_pair(vert_a, pos_a, mat_a, vert_b, pos_b, mat_b, direction):
    """Return (point_a, point_b, index_a, index_b) for world directions +d, -d.

    Each nonempty (..., V, 3) local vertex array has its own vertex count.
    Positions, local-to-world matrices, and direction end in (3,), (3, 3),
    and (3,). Leading axes broadcast; all inputs share a floating dtype.
    Exact ties select the first local vertex, including for a zero direction.
    """
    batch = np.broadcast_shapes(vert_a.shape[:-2], pos_a.shape[:-1], mat_a.shape[:-2],
                                vert_b.shape[:-2], pos_b.shape[:-1], mat_b.shape[:-2], direction.shape[:-1])
    direction = np.broadcast_to(direction, batch + (3,))
    point_a, index_a = _support(vert_a, pos_a, mat_a, direction)
    point_b, index_b = _support(vert_b, pos_b, mat_b, -direction)
    return point_a, point_b, index_a, index_b
