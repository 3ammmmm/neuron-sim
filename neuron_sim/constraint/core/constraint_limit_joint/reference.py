# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/constraint.py (MuJoCo 4.1.0).
# Changes: batch environments and split limit sides.
"""Construct joint-limit rows without disturbing the other constraint families."""

import numpy as np

from neuron_sim.constraint.core.constraint_limit_joint.static import BINDING, slots
from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.types import Data, EnableBit, Model


def run(m: Model, d: Data) -> Data:
    group = slots(m)
    if group is None:
        return d
    if m.opt.enableflags & EnableBit.SLEEP:
        raise NotImplementedError('constraint_limit_joint: sleeping tree filtering')

    joint, ball, scalar = group.joint, group.ball, group.scalar
    dist = np.empty((d.nenv, joint.size), dtype=d.dtype)
    jac = np.zeros((*dist.shape, m.nv), dtype=d.dtype)
    if ball.size:
        quat = _math.normalize(d.qpos[:, group.ball_qpos])
        axis, angle = _math.quat_to_axis_angle(quat)
        axis, angle = _math.normalize_with_norm(axis * angle[..., None])
        dist[:, ball] = m.jnt_range[joint[ball]].max(axis=-1) - angle
        jac[:, ball[:, None], group.ball_dof] = -axis
    if scalar.size:
        sign = np.where(group.side == 0, d.dtype.type(1), d.dtype.type(-1))
        dist[:, scalar] = sign * (d.qpos[:, group.scalar_qpos] - m.jnt_range[joint[scalar], group.side])
        jac[:, scalar, group.scalar_dof] = sign

    margin = m.jnt_margin[joint]
    active = dist < margin
    values = (jac * active[..., None], dist * active, margin * active, 0, active,
              (dist - margin) * active, m.dof_invweight0[m.jnt_dofadr[joint]] * active,
              m.jnt_solref[joint] * active[..., None], m.jnt_solimp[joint] * active[..., None])
    outputs = {}
    for name, value in zip(BINDING.writes, values, strict=True):
        field = getattr(d, name).copy()
        field[:, group.rows] = value
        outputs[name] = field
    return d.replace(**outputs)
