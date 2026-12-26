# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
# Changes: C -> NumPy, explicit environment axis, static loops.
"""Backward force pass of mj_rnePostConstraint."""

import numpy as np

from neuron_sim.types import Model


def postconstraint_force_scan(model: Model, net_force: np.ndarray) -> np.ndarray:
    """Sum (nenv, nbody, 6) body-minus-external wrenches into cfrc_int.

    Moments precede forces, in world axes about each tree's root subtree COM.
    World has no local wrench; its output sums the tree roots without shifting.
    """
    cfrc_int = net_force.copy()
    cfrc_int[:, 0] = 0
    for body in range(model.nbody - 1, 0, -1):
        cfrc_int[:, model.body_parentid[body]] += cfrc_int[:, body]
    return cfrc_int
