# Copyright 2021 DeepMind Technologies Limited
# Copyright 2024 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0).
# Changes: batched support points; batched EPA face map.
"""Candidate writeback extracted from narrowphase_ellipsoid_cylinder.candidates."""

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST

OPERATOR = Operator(
    name="ellipsoid_cylinder_slot_write",
    summary="Write one batched ellipsoid-cylinder pair record into its candidate slot of a new Data.",
    reference=("ellipsoid_cylinder_slot_write",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def ellipsoid_cylinder_slot_write(data, slots: slice, valid, dist, pos, frame):
    """Write a batched pair record into its one-slot interval in a new Data."""
    slot = slots.start
    if (slot is None or not 0 <= slot < data.cand_dist.shape[1]
            or slots.stop != slot + 1 or slots.step not in (None, 1)):
        raise ValueError('expected a one-slot candidate interval')
    cand_dist, cand_pos, cand_frame = data.cand_dist.copy(), data.cand_pos.copy(), data.cand_frame.copy()
    cand_dist[:, slot] = np.where(valid, dist, CONTACT_INACTIVE_DIST)
    cand_pos[:, slot] = np.where(valid[:, None], pos, 0)
    cand_frame[:, slot] = np.where(valid[:, None, None], frame, 0)
    return data.replace(cand_dist=cand_dist, cand_pos=cand_pos, cand_frame=cand_frame)
