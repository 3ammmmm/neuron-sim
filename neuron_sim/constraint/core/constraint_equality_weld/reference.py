# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/constraint.py (MuJoCo 4.1.0).
# Changes: explicit environment axis.
"""Six constraint rows for each weld, in public layout order."""

import numpy as np

from neuron_sim.constraint.core.constraint_equality_weld.static import BINDING, groups
from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.primitives.support import reference as _support
from neuron_sim.types import Data, Model, ObjType


def run(m: Model, d: Data) -> Data:
    welds = groups(m)
    if not welds:
        return d
    out = {name: getattr(d, name).copy() for name in BINDING.writes}
    for kind, rows, eq, obj1, obj2, body1, body2, weight in welds:
        data = m.eq_data[eq]
        scale = data[:, 10, None]
        if kind == ObjType.SITE:
            pos1, pos2 = d.site_xpos[:, obj1], d.site_xpos[:, obj2]
            quat1 = _math.quat_mul(d.xquat[:, body1], m.site_quat[obj1])
            quat2 = _math.quat_mul(d.xquat[:, body2], m.site_quat[obj2])
        else:
            pos1 = d.xpos[:, body1] + np.einsum("ewij,wj->ewi", d.xmat[:, body1], data[:, 3:6])
            pos2 = d.xpos[:, body2] + np.einsum("ewij,wj->ewi", d.xmat[:, body2], data[:, :3])
            quat1 = _math.quat_mul(d.xquat[:, body1], data[:, 6:10])
            quat2 = d.xquat[:, body2]
        inverse = _math.quat_inv(quat2)
        pos = np.concatenate((pos1 - pos2, scale * _math.quat_mul(inverse, quat1)[..., 1:]), axis=-1)
        jacp1, jacr1 = _support.jac(m, d, pos1, body1)
        jacp2, jacr2 = _support.jac(m, d, pos2, body2)
        angular = _math.quat_mul_axis(inverse[:, :, None], jacr1 - jacr2)
        jacr = _math.quat_mul(angular, quat1[:, :, None])[..., 1:] * (0.5 * scale[:, None])
        jac = np.concatenate((jacp1 - jacp2, jacr), axis=-1).swapaxes(-1, -2)
        active = d.eq_active[:, eq, None]
        out["efc_active"][:, rows] = active
        out["efc_J"][:, rows] = jac * active[..., None]
        out["efc_pos"][:, rows] = pos * active
        out["efc_pos_imp"][:, rows] = np.linalg.norm(pos, axis=-1, keepdims=True) * active
        out["efc_invweight"][:, rows] = weight * active
        out["efc_solref"][:, rows] = m.eq_solref[eq, None] * active[..., None]
        out["efc_solimp"][:, rows] = m.eq_solimp[eq, None] * active[..., None]
        out["efc_margin"][:, rows] = 0
        out["efc_frictionloss"][:, rows] = 0
    return d.replace(**out)
