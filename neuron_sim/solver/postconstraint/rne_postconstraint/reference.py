# Copyright 2021 DeepMind Technologies Limited
# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c, mjx/mujoco/mjx/_src/smooth.py (MuJoCo 4.1.0).
# Changes: batched mj_rnePostConstraint; batched arrays and fixed solver slots.
"""Rigid-body accelerations and wrenches after the constraint solve."""

import numpy as np

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.solver.postconstraint.rne_postconstraint.static import BINDING as BINDING
from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.rigid.core.post_cacc_from_motion import post_cacc_from_motion
from neuron_sim.rigid.core.postconstraint_adhesion import postconstraint_adhesion
from neuron_sim.rigid.core.postconstraint_force_handoff import postconstraint_force_handoff
from neuron_sim.rigid.tendons.spatial_tendon_body_force import spatial_tendon_body_force
from neuron_sim.rigid.core.passive.reference import cable_tension
from neuron_sim.rigid.tendons.tendon_bias.reference import tendon_dot
from neuron_sim.types import Data, DisableBit, Model, ObjType, TendonType, TrnType


def _equality_wrench(model, data, rows):
    """Use the snapshot's xmat for anchors and xquat for the weld adjoint."""
    result = np.zeros((data.nenv, model.nbody, 6), dtype=data.dtype)
    layout = make_constraint_layout(model)
    for family in layout.families:
        if family.name not in ("equality_connect", "equality_weld"):
            continue
        weld = family.name == "equality_weld"
        for row in range(family.rows.start, family.rows.stop, 6 if weld else 3):
            eq = layout.efc_id[row]
            params = model.eq_data[eq]
            first, second = model.eq_obj1id[eq], model.eq_obj2id[eq]
            if model.eq_objtype[eq] == ObjType.SITE:
                anchors = model.site_pos[[first, second]]
                bodies = model.site_bodyid[[first, second]]
                if weld:
                    quat1 = _math.quat_mul(data.xquat[:, bodies[0]], model.site_quat[first])
                    quat2 = _math.quat_mul(data.xquat[:, bodies[1]], model.site_quat[second])
            else:
                bodies = first, second
                anchors = (params[3:6], params[:3]) if weld else (params[:3], params[3:6])
                if weld:
                    quat1 = _math.quat_mul(data.xquat[:, first], params[6:10])
                    quat2 = data.xquat[:, second]
            force = rows[:, row:row + 3]
            torque = 0
            if weld:
                angular = _math.quat_mul_axis(quat2, rows[:, row + 3:row + 6])
                torque = (0.5 * params[10]) * _math.quat_mul(angular, _math.quat_inv(quat1))[:, 1:]
            for body, anchor, sign in zip(bodies, anchors, (1, -1), strict=True):
                if body:
                    point = data.xpos[:, body] + data.xmat[:, body] @ anchor
                    arm = point - data.subtree_com[:, model.body_rootid[body]]
                    result[:, body, :3] += sign * (torque + np.cross(arm, force))
                    result[:, body, 3:] += sign * force
    return result


def _poly_force(linear, poly, value):
    power = np.ones_like(value)
    result = linear
    for coefficient in poly.T:
        power *= value
        result = result + coefficient * power
    return result


def _tendon_force(model, data, rows):
    total = np.zeros_like(data.ten_length)
    layout = make_constraint_layout(model)
    for family in layout.families:
        ids = layout.efc_id[family.rows]
        force = rows[:, family.rows]
        if family.name == "equality_tendon":
            for index, eq in enumerate(ids):
                first, second = model.eq_obj1id[eq], model.eq_obj2id[eq]
                total[:, first] += force[:, index]
                if second >= 0:
                    delta = data.ten_length[:, second] - model.tendon_length0[second]
                    coeff = model.eq_data[eq]
                    deriv = (coeff[1] + 2 * coeff[2] * delta + 3 * coeff[3] * delta * delta
                             + 4 * coeff[4] * delta * delta * delta)
                    total[:, second] -= deriv * force[:, index]
        elif family.name == "friction_tendon":
            total[:, ids] += force
        elif family.name == "limit_tendon":
            total[:, ids[::2]] += force[:, ::2] - force[:, 1::2]

    damping = model.tendon_damping.copy()
    poly = model.tendon_dampingpoly.copy()
    for actuator in np.flatnonzero(model.actuator_trntype == TrnType.TENDON):
        tendon = model.actuator_trnid[actuator, 0]
        out = model.actuator_outadr[actuator]
        gear = model.actuator_gear[out, 0]
        total[:, tendon] += data.actuator_force[:, out] * gear
        damping[tendon] += model.actuator_damping[actuator] * (gear * gear)
        poly[tendon] += model.actuator_dampingpoly[actuator] * (gear * gear)

    lower, upper = model.tendon_lengthspring.T
    stretch = data.ten_length - np.clip(data.ten_length, lower, upper)
    spring = np.zeros_like(total)
    damper = np.zeros_like(total)
    if not model.opt.disableflags & DisableBit.SPRING:
        spring = stretch * _poly_force(model.tendon_stiffness, model.tendon_stiffnesspoly, stretch)
    if not model.opt.disableflags & DisableBit.DAMPER:
        damper = data.ten_velocity * _poly_force(damping, poly, np.abs(data.ten_velocity))
    cable = (lower == 0) & (upper > 0)
    passive = spring + damper
    if np.any(cable):
        passive[:, cable], _ = cable_tension(stretch[:, cable], spring[:, cable], damper[:, cable])
    total -= passive
    if np.any(model.tendon_armature):
        acc = np.sum(tendon_dot(model, data) * data.qvel[:, None], axis=-1)
        acc += np.sum(data.ten_J * data.qacc[:, None], axis=-1)
        total -= model.tendon_armature * acc
    return total


def run(model: Model, data: Data) -> Data:
    model = model.cast(data.dtype)
    cacc = post_cacc_from_motion(model, data.cdof, data.cdof_dot, data.qvel, data.qacc)
    force = data.xfrc_applied[..., :3]
    arm = data.xipos - data.subtree_com[:, model.body_rootid]
    moment = data.xfrc_applied[..., 3:] + np.cross(arm, force)
    user = np.concatenate((moment, force), axis=-1)
    user[:, 0] = 0
    contact = postconstraint_adhesion(model, data, data.contact_adhesion)
    rows = np.where(data.efc_active, data.efc_force, 0)
    equality = _equality_wrench(model, data, rows)
    tendon = np.zeros_like(user)
    if np.any(model.tendon_type == TendonType.SPATIAL):
        tendon = spatial_tendon_body_force(model, data.ten_wrapadr, data.ten_wrapnum, data.wrap_obj,
                                           data.wrap_xpos, _tendon_force(model, data, rows), data.subtree_com)
    return postconstraint_force_handoff(model, data.replace(cacc=cacc), contact, equality, tendon, user)
