# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
# Changes: batched cacc via shared sweep.
"""Acceleration-only forward pass of mj_rnePostConstraint."""

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.rigid.core.postconstraint_dof_acc import postconstraint_dof_acc
from neuron_sim.primitives.scan import sweep_down
from neuron_sim.types import DisableBit, Model

OPERATOR = Operator(
    name="post_cacc_from_motion",
    summary="Body accelerations in the centre-of-mass frame for a prescribed joint acceleration.",
    reference=("post_cacc_from_motion",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def post_cacc_from_motion(model: Model, cdof, cdof_dot, qvel, qacc) -> np.ndarray:
    """Return COM-frame cacc (nenv, nbody, 6) for the prescribed qacc."""
    local = postconstraint_dof_acc(model, cdof, cdof_dot, qvel, qacc).swapaxes(0, 1)
    if not model.opt.disableflags & DisableBit.GRAVITY:
        local[0, :, 3:] = -model.opt.gravity

    def accumulate(bodies, parent):
        return local[bodies] if parent is None else parent + local[bodies]

    return sweep_down(model, accumulate).swapaxes(0, 1)
