# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: batched masked transpose product.

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="solver_final_generalized_force",
    summary="Generalized constraint force from the final multipliers of the active rows.",
    reference=("final_generalized_force",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def final_generalized_force(efc_force, efc_active, efc_J):
    """Return qfrc_constraint (env, dof) from final multipliers and J (env, row, dof)."""
    force = np.where(efc_active, efc_force, 0)
    return np.einsum('er,erv->ev', force, efc_J)
