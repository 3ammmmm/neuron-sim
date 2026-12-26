# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/passive.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, model-cached inertia boxes.
"""Model-cached inertia boxes shared by the fluid reference functions and kernel builds."""

import numpy as np

from neuron_sim.types import Binding

BINDING = Binding(
    segment="passive_fluid",
    reads=("xipos", "ximat", "cvel", "subtree_com", "cdof"),
    writes=("qfrc_fluid",),
)


def inertia_boxes(m):
    """Return read-only massive-body indices and full inertia-box side lengths."""
    def build():
        if np.any(m.geom_fluid[:, 0] != 0):
            raise NotImplementedError("passive_fluid: geom_fluid ellipsoid model")
        bodies = np.flatnonzero(m.body_mass >= 1e-15).astype(np.int32)
        inertia = m.body_inertia[bodies]
        box = np.stack((inertia[:, 1] + inertia[:, 2] - inertia[:, 0],
                        inertia[:, 0] + inertia[:, 2] - inertia[:, 1],
                        inertia[:, 0] + inertia[:, 1] - inertia[:, 2]), axis=-1)
        box = np.sqrt(np.maximum(box, np.asarray(1e-15, dtype=m.dtype)) / m.body_mass[bodies, None] * 6.0)
        bodies.flags.writeable = False
        box.flags.writeable = False
        return bodies, box

    return m.cache(("passive_fluid", "inertia_boxes"), build)
