# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_constraint.c (MuJoCo 4.1.0).
# Changes: batched fixed rows.
"""MuJoCo mj_Jdotv for connect and weld reference accelerations."""

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.constraint.core.constraint_equality_connect.static import connect_table
from neuron_sim.constraint.core.constraint_equality_weld.static import groups
from neuron_sim.primitives.vector_math.reference import quat_inv, quat_mul, quat_mul_axis
from neuron_sim.primitives.support.reference import jac_dot
from neuron_sim.types import ObjType

OPERATOR = Operator(
    name="jdotv",
    summary="Jacobian time derivative times velocity for connect and weld reference accelerations.",
    reference=("subtract",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def _anchor(d, bodies, local):
    return d.xpos[:, bodies] + np.einsum('ebij,bj->ebi', d.xmat[:, bodies], local)


def _point(m, d, bodies, pos):
    jacp, jacr = jac_dot(m, d, pos, bodies)
    return (np.einsum('ebvc,ev->ebc', jacp, d.qvel), np.einsum('ebvc,ev->ebc', jacr, d.qvel))


def _deriv(quat, omega):
    return 0.5 * quat_mul(np.concatenate((np.zeros_like(omega[..., :1]), omega), axis=-1), quat)


def subtract(m, d, aref):
    """Subtract Jdot*v in place before finish masks inactive rows."""
    if not m.nv or not m.neq:
        return
    table = connect_table(m)
    if table is not None:
        rows, _, sites, ends, *_ = table

        def endpoint(bodies, local, site_ids):
            pos = _anchor(d, bodies, local)
            pos[:, sites] = d.site_xpos[:, site_ids]
            jacp, _ = jac_dot(m, d, pos, bodies)
            return np.einsum('ebvc,ev->ebc', jacp, d.qvel)

        aref[:, rows] -= endpoint(*ends[0]) - endpoint(*ends[1])

    for kind, rows, eq, obj1, obj2, body1, body2, _ in groups(m):
        data = m.eq_data[eq]
        omega1, omega2 = d.cvel[:, body1, :3], d.cvel[:, body2, :3]
        if kind == ObjType.SITE:
            pos1, pos2 = d.site_xpos[:, obj1], d.site_xpos[:, obj2]
            quat1 = quat_mul(d.xquat[:, body1], m.site_quat[obj1])
            quat2 = quat_mul(d.xquat[:, body2], m.site_quat[obj2])
            dot1 = _deriv(quat1, omega1)
        else:
            pos1 = _anchor(d, body1, data[:, 3:6])
            pos2 = _anchor(d, body2, data[:, :3])
            quat1 = quat_mul(d.xquat[:, body1], data[:, 6:10])
            quat2 = d.xquat[:, body2]
            dot1 = quat_mul(_deriv(d.xquat[:, body1], omega1), data[:, 6:10])

        linear1, angular1 = _point(m, d, body1, pos1)
        linear2, angular2 = _point(m, d, body2, pos2)
        aref[:, rows[:, :3]] -= linear1 - linear2

        inverse = quat_inv(quat2)
        domega = omega1 - omega2
        left = quat_mul(quat_mul_axis(quat_inv(_deriv(quat2, omega2)), domega), quat1)
        middle = quat_mul(quat_mul_axis(inverse, angular1 - angular2), quat1)
        right = quat_mul(quat_mul_axis(inverse, domega), dot1)
        aref[:, rows[:, 3:]] -= 0.5 * (left + middle + right)[..., 1:] * data[:, 10, None]
