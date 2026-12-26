# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/constraint.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, explicit environment axis, static loops.
"""One scalar equality row per constrained joint or joint pair."""

import numpy as np

from neuron_sim.constraint.core.constraint_equality_joint.static import BINDING as BINDING
from neuron_sim.constraint.core.constraint_equality_joint.static import joint_rows
from neuron_sim.types import Data, Model


def run(m: Model, d: Data) -> Data:
    table = joint_rows(m)
    if table is None:
        return d
    active = d.eq_active[:, table.eq_id]
    pos = d.qpos[:, table.qpos1] - table.ref1 - table.offset
    dif = d.qpos[:, table.qpos2] - table.ref2
    linear, quadratic, cubic, quartic = table.coef
    pos[:, table.paired] -= dif * (linear + dif * (quadratic + dif * (cubic + dif * quartic)))
    deriv = linear + dif * (2 * quadratic + dif * (3 * cubic + dif * 4 * quartic))
    jac = np.zeros((*pos.shape, m.nv), dtype=d.dtype)
    jac[:, table.local, table.dof1] = 1
    jac[:, table.paired, table.dof2] -= deriv

    pos *= active
    values = dict(efc_J=jac * active[..., None], efc_pos=pos, efc_pos_imp=pos,
                  efc_active=active, efc_margin=0, efc_frictionloss=0, efc_invweight=table.invweight * active,
                  efc_solref=table.solref * active[..., None], efc_solimp=table.solimp * active[..., None])
    outputs = {}
    for name, value in values.items():
        outputs[name] = getattr(d, name).copy()
        outputs[name][:, table.rows] = value
    return d.replace(**outputs)
