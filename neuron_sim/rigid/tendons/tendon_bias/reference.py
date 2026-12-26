# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/smooth.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, explicit environment axis, static loops.
"""Add tendon-armature bias after recursive Newton-Euler forces."""

import numpy as np

from neuron_sim.rigid.tendons.tendon_bias.static import BINDING as BINDING
from neuron_sim.rigid.tendons.tendon_bias.static import tables
from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.primitives.support import reference as _support
from neuron_sim.types import Data, Model


def tendon_dot(m: Model, d: Data) -> np.ndarray:
    """Return dense tendon Jacobian derivatives, for tendons with armature."""
    _, tendons, sites0, sites1, divisors = tables(m)
    ten_Jdot = np.zeros((d.nenv, m.ntendon, m.nv), dtype=d.dtype)
    if not tendons.size:
        return ten_Jdot
    body0, body1 = m.site_bodyid[sites0], m.site_bodyid[sites1]
    point0, point1 = d.site_xpos[:, sites0], d.site_xpos[:, sites1]
    offset0 = point0 - d.subtree_com[:, m.body_rootid[body0]]
    offset1 = point1 - d.subtree_com[:, m.body_rootid[body1]]
    vel0 = d.cvel[:, body0, 3:] + np.cross(d.cvel[:, body0, :3], offset0)
    vel1 = d.cvel[:, body1, 3:] + np.cross(d.cvel[:, body1, :3], offset1)
    direction, length = _math.normalize_with_norm(point1 - point0)
    dvel = vel1 - vel0
    dvel = dvel - direction * np.sum(direction * dvel, axis=-1, keepdims=True)
    inverse_length = np.divide(1, length, out=np.zeros_like(length), where=length > 1e-15)
    dvel = dvel * inverse_length[..., None]
    jacdot0, _ = _support.jac_dot(m, d, point0, body0)
    jacdot1, _ = _support.jac_dot(m, d, point1, body1)
    jac0, _ = _support.jac(m, d, point0, body0)
    jac1, _ = _support.jac(m, d, point1, body1)
    momentdot = np.sum((jacdot1 - jacdot0) * direction[:, :, None, :], axis=-1)
    momentdot += np.sum((jac1 - jac0) * dvel[:, :, None, :], axis=-1)
    momentdot /= divisors[None, :, None]
    np.add.at(ten_Jdot.swapaxes(0, 1), tendons, momentdot.swapaxes(0, 1))
    return ten_Jdot


def run(m: Model, d: Data) -> Data:
    """Add sum(armature * (Jdot @ qvel) * J), without modifying input."""
    active, *_ = tables(m)
    if not active.size:
        return d
    ten_Jdot = tendon_dot(m, d)[:, active]
    coef = m.tendon_armature[active] * np.sum(ten_Jdot * d.qvel[:, None, :], axis=-1)
    return d.replace(qfrc_bias=d.qfrc_bias + np.sum(coef[..., None] * d.ten_J[:, active], axis=1))
