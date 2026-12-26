# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
# Changes: C -> NumPy, explicit environment axis, static loops.
"""equality_body_force adapted to resident NKI Context tiles."""

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.types import ObjType

OPERATOR = Operator(
    name="postconstraint_equality_force",
    summary="Body wrenches of solved connect and weld equality constraints, as torque:force rows.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def _constant(cx, values):
    result = cx.temp(1, len(values))
    for col, value in enumerate(values):
        target = result.cols(col)
        cx.issue('fill', target, target, float(value))
    return result


def _row_vector(cx, rows, start):
    result = cx.temp(1, 3)
    for col in range(3):
        cx.issue('copy', result.cols(col), rows.rows(start + col, 1))
    return result


def _oriented(cx, world, local):
    rotation = _constant(cx, local)
    result = _math.emit_quat_mul(cx, world, rotation)
    cx.release(rotation)
    return result


def _weld_torque(cx, angular, frames, rotations, scale):
    first = _oriented(cx, frames[0], rotations[0])
    inverse = _math.emit_quat_inv(cx, first)
    cx.release(first)
    second = frames[1] if rotations[1] is None else _oriented(cx, frames[1], rotations[1])
    pure = _math.emit_quat_mul_axis(cx, second, angular)
    if rotations[1] is not None:
        cx.release(second)
    product = _math.emit_quat_mul(cx, pure, inverse)
    _math._release(cx, inverse, pure)
    torque = cx.binary('scale', product.cols(1, 3), float(.5 * scale))
    cx.release(product)
    return torque


def emit(cx, model, efc_force, xpos, xquat, subtree_com):
    """Borrow (nefc_max,1),(nbody,3/4/3); return owned (nbody,6) torque:force.

    Row indices are absolute in the fixed layout; inactive multipliers must be zero.
    No DMA, solver state, or other external forces participate.
    """
    model = model.cast(np.float32)
    layout = make_constraint_layout(model)
    result = cx.temp(model.nbody, 6)
    cx.issue('fill', result, result, 0.)
    for family in layout.families:
        if family.name not in ('equality_connect', 'equality_weld'):
            continue
        weld = family.name == 'equality_weld'
        for row in range(family.rows.start, family.rows.stop, 6 if weld else 3):
            eq = layout.efc_id[row]
            data = model.eq_data[eq]
            first, second = model.eq_obj1id[eq], model.eq_obj2id[eq]
            if model.eq_objtype[eq] == ObjType.SITE:
                bodies = model.site_bodyid[[first, second]]
                anchors = model.site_pos[[first, second]]
                rotations = model.site_quat[[first, second]] if weld else None
            else:
                bodies = (first, second)
                anchors = (data[3:6], data[:3]) if weld else (data[:3], data[3:6])
                rotations = (data[6:10], None)
            frames = [xquat.rows(int(body), 1) for body in bodies]
            force = _row_vector(cx, efc_force, row)
            if weld:
                angular = _row_vector(cx, efc_force, row + 3)
                torque = _weld_torque(cx, angular, frames, rotations, data[10])
                cx.release(angular)
            for body, anchor, frame, op in zip(bodies, anchors, frames, ('add', 'sub'), strict=True):
                if not body:
                    continue
                local = _constant(cx, anchor)
                arm = _math.emit_rotate(cx, local, frame)
                cx.release(local)
                cx.issue('add', arm, xpos.rows(int(body), 1), arm)
                cx.issue('sub', arm, arm, subtree_com.rows(int(model.body_rootid[body]), 1))
                moment = _math.emit_cross(cx, arm, force)
                cx.release(arm)
                if weld:
                    cx.issue('add', moment, moment, torque)
                target = result.rows(int(body), 1)
                cx.issue(op, target.cols(0, 3), target.cols(0, 3), moment)
                cx.issue(op, target.cols(3, 3), target.cols(3, 3), force)
                cx.release(moment)
            if weld:
                cx.release(torque)
            cx.release(force)
    return result
