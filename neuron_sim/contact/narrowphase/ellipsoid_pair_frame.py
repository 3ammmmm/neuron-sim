# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_util_spatial.c (MuJoCo 4.1.0).
# Changes: batched normal-only makeFrame.
"""Complete an already oriented ellipsoid contact frame."""

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="ellipsoid_pair_frame",
    summary="Complete an already oriented ellipsoid contact frame from its normal.",
    reference=("ellipsoid_pair_frame",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def ellipsoid_pair_frame(normal):
    """Return (..., 3, 3) frame rows for (..., 3) world normals from geom 1 to 2."""
    normal = np.asarray(normal)
    length = np.sqrt(np.sum(normal * normal, axis=-1, keepdims=True))
    if np.any(length < 0.5):
        raise ValueError('contact normal must have length at least 0.5')
    normal = normal * (1 / length)
    use_y = np.abs(normal[..., 1]) < 0.5
    seed = np.zeros_like(normal)
    seed[..., 1] = use_y
    seed[..., 2] = ~use_y
    tangent = np.cross(np.cross(normal, seed), normal)
    tangent *= 1 / np.sqrt(np.sum(tangent * tangent, axis=-1, keepdims=True))
    return np.stack((normal, tangent, np.cross(normal, tangent)), axis=-2)
