# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
# Changes: batched point writes.
"""Write the actual paths recorded by mj_tendon."""

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="tendon_path_pair_write",
    summary="Write the actual tendon paths recorded by mj_tendon.",
    reference=("tendon_path_pair_write",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def tendon_path_pair_write(ten_wrapadr, ten_wrapnum, path_obj, path_xpos, wrap_obj, wrap_xpos):
    """Write valid prefixes of (env, tendon, point) IDs and matching XYZs in place.

    Addresses count points. Each destination row holds two IDs or six coordinates;
    disjoint segments must fit in the tables. Slots outside the segments are untouched.
    """
    env, tendon, point = np.nonzero(np.arange(path_obj.shape[2]) < ten_wrapnum[..., None])
    row, slot = np.divmod(ten_wrapadr[env, tendon] + point, 2)
    wrap_obj[env, row, slot] = path_obj[env, tendon, point]
    wrap_xpos[env[:, None], row[:, None], 3 * slot[:, None] + np.arange(3)] = path_xpos[env, tendon, point]
