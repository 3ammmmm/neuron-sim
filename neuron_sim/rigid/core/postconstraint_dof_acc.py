# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
# Changes: batched, local DOF sums only.
"""Local acceleration terms of mj_rnePostConstraint."""

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.types import Model

OPERATOR = Operator(
    name="postconstraint_dof_acc",
    summary="Per-body sums of the joint velocity and acceleration terms of the body acceleration.",
    reference=("postconstraint_dof_acc",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def postconstraint_dof_acc(model: Model, cdof, cdof_dot, qvel, qacc):
    """Return (nenv, nbody, 6) angular:linear contributions, excluding parent cacc."""
    velocity_term = np.zeros((qvel.shape[0], model.nbody, 6), dtype=cdof.dtype)
    acceleration_term = np.zeros_like(velocity_term)
    for dof, body in enumerate(model.dof_bodyid):
        velocity_term[:, body] += cdof_dot[:, dof] * qvel[:, dof, None]
        acceleration_term[:, body] += cdof[:, dof] * qacc[:, dof, None]
    return velocity_term + acceleration_term
