# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/smooth.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, explicit environment axis, static loops.
"""Composite rigid-body inertia and lower-CSR mass, including tendon armature."""

import numpy as np

from neuron_sim.rigid.core.crb.static import BINDING as BINDING
from neuron_sim.rigid.core.crb.static import indices
from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.primitives import scan as _scan
from neuron_sim.types import Data, EnableBit, Model


def run(m: Model, d: Data) -> Data:
    """Compute mj_makeM without mutating any input arrays."""
    if m.opt.enableflags & EnableBit.SLEEP:
        raise NotImplementedError("crb: enableflags SLEEP (awake-body filtering)")
    if np.any(m.actuator_armature):
        raise NotImplementedError("crb: actuator_armature")

    def crb_fn(body_ids, carry):
        value = d.cinert[:, body_ids].swapaxes(0, 1)
        return value if carry is None else value + carry

    crb = _scan.sweep_up(m, crb_fn).swapaxes(0, 1)
    crb[:, 0] = d.cinert[:, 0]
    rows, cols, diag, simple, tendons = indices(m)
    crb_cdof = _math.inert_mul(crb[:, m.dof_bodyid], d.cdof)
    mass = np.sum(crb_cdof[:, rows] * d.cdof[:, cols], axis=-1)
    mass[:, diag] += m.dof_armature
    mass[:, diag[simple]] = m.dof_M0[simple]
    for tendon in tendons:
        mass += (m.tendon_armature[tendon] * d.ten_J[:, tendon, rows]) * d.ten_J[:, tendon, cols]
    return d.replace(crb=crb, M=mass)
