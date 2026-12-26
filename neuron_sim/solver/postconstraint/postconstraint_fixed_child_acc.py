# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
# Changes: batched zero-DoF case only.
"""Fixed-child acceleration pass of mj_rnePostConstraint."""

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.types import Model

OPERATOR = Operator(
    name="postconstraint_fixed_child_acc",
    summary="Copy the parent acceleration into each fixed body of the COM-frame acceleration.",
    reference=("postconstraint_fixed_child_acc",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def postconstraint_fixed_child_acc(model: Model, cacc: np.ndarray) -> np.ndarray:
    """Fill fixed bodies in (nenv, nbody, 6) COM-frame cacc; take world and moving bodies as given."""
    result = cacc.copy()
    for body in range(1, model.nbody):
        if model.body_dofnum[body] == 0:
            result[:, body] = result[:, model.body_parentid[body]]
    return result
