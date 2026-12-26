# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
# Changes: C -> NumPy, explicit environment axis, static loops.
"""External body wrenches from the connect and weld branches of mj_rnePostConstraint."""

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.types import EqType, ObjType

OPERATOR = Operator(
    name="equality_body_force",
    summary="External body wrenches of connect and weld equality constraints about each root centre of mass.",
    reference=("equality_body_force",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def equality_body_force(m, efc_force, xpos, xquat, subtree_com):
    """Return (env, body, torque:force) about each body's root subtree COM.

    efc_force uses the public fixed row layout, with zero multipliers in inactive slots.
    xpos, xquat and subtree_com are batched world-frame fields.
    """
    m = m.cast(efc_force.dtype)
    result = np.zeros((*xpos.shape[:2], 6), dtype=efc_force.dtype)
    layout = make_constraint_layout(m)
    for family in layout.families:
        if family.name not in ("equality_connect", "equality_weld"):
            continue
        width = 3 if family.name == "equality_connect" else 6
        for row in range(family.rows.start, family.rows.stop, width):
            eq = layout.efc_id[row]
            weld = m.eq_type[eq] == EqType.WELD
            data = m.eq_data[eq]
            obj1, obj2 = m.eq_obj1id[eq], m.eq_obj2id[eq]
            if m.eq_objtype[eq] == ObjType.SITE:
                body1, body2 = m.site_bodyid[[obj1, obj2]]
                anchor1, anchor2 = m.site_pos[[obj1, obj2]]
                if weld:
                    quat1 = _math.quat_mul(xquat[:, body1], m.site_quat[obj1])
                    quat2 = _math.quat_mul(xquat[:, body2], m.site_quat[obj2])
            else:
                body1, body2 = obj1, obj2
                anchor1, anchor2 = (data[3:6], data[:3]) if weld else (data[:3], data[3:6])
                if weld:
                    quat1 = _math.quat_mul(xquat[:, body1], data[6:10])
                    quat2 = xquat[:, body2]

            force = efc_force[:, row:row + 3]
            if weld:
                angular = _math.quat_mul_axis(quat2, efc_force[:, row + 3:row + 6])
                torque = (0.5 * data[10]) * _math.quat_mul(angular, _math.quat_inv(quat1))[:, 1:]
            else:
                torque = 0
            for body, anchor, sign in ((body1, anchor1, 1), (body2, anchor2, -1)):
                if body:
                    point = xpos[:, body] + _math.rotate(anchor, xquat[:, body])
                    arm = point - subtree_com[:, m.body_rootid[body]]
                    result[:, body, :3] += sign * (np.cross(arm, force) + torque)
                    result[:, body, 3:] += sign * force
    return result
