# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c (MuJoCo 4.1.0).
# Changes: dispatch batched pairs.
"""Write one precomputed capsule–cylinder query into the candidate table."""

import numpy as np

from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="capsule_cylinder_slot_write",
    summary="Write one capsule-cylinder query into five candidate slots.",
    reference=("write_slots",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def write_slots(start, valid, dist, pos, frame, *, cand_dist, cand_pos, cand_frame):
    """Replace five slots in place. Query column i belongs to slot start+i, even after a hole."""
    if start < 0 or start + 5 > cand_dist.shape[1]:
        raise ValueError('five candidate slots required at start')
    if valid.ndim != 2 or valid.shape[1] > 5 or valid.shape[0] != cand_dist.shape[0]:
        raise ValueError('expected at most five query columns per environment')
    slots = slice(start, start + 5)
    cand_dist[:, slots] = CONTACT_INACTIVE_DIST
    cand_pos[:, slots] = 0
    cand_frame[:, slots] = 0
    env, local = np.nonzero(valid)
    cand_dist[env, start + local] = dist[env, local]
    cand_pos[env, start + local] = pos[env, local]
    cand_frame[env, start + local] = frame[env, local]
