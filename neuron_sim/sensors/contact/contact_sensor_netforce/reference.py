# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_sensor.c (MuJoCo 4.1.0).
# Changes: batched force-only reduction.
"""Force component of MuJoCo's netforce contact sensor."""

import numpy as np


def netforce(selected, flip, contact_frame, contact_force):
    """Return world forces [env, sensor, 3] for already selected records.

    selected and flip are boolean [env, sensor, slot]; flip denotes a reverse
    match. Frame rows [env, slot, 3, 3] are local axes in world coordinates.
    contact_force [env, slot, 6] is the decoded contact-frame wrench.
    """
    world = np.einsum('...ij,...i->...j', contact_frame, contact_force[..., :3])
    directed = np.where(flip[..., None], -world[:, None], world[:, None])
    return np.where(selected[..., None], directed, 0).sum(axis=2)
