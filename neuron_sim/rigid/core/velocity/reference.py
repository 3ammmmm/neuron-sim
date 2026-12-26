# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/forward.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, batched axis.
"""Tendon and actuator velocities from batched transmission Jacobians."""

import numpy as np

from neuron_sim.rigid.core.velocity.static import BINDING as BINDING
from neuron_sim.types import Data, DisableBit, Model


def run(m: Model, d: Data) -> Data:
    ten_velocity = np.einsum("etv,ev->et", d.ten_J, d.qvel)
    if m.opt.disableflags & DisableBit.ACTUATION:
        actuator_velocity = np.zeros(d.actuator_moment.shape[:2], dtype=d.dtype)
    else:
        actuator_velocity = np.einsum("euv,ev->eu", d.actuator_moment, d.qvel)
    return d.replace(ten_velocity=ten_velocity, actuator_velocity=actuator_velocity)
