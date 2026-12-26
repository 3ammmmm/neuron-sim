# Copyright 2025 DeepMind Technologies Limited
# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_util.c, src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
# Changes: batched mj_contactForce adhesion. reuse mj_rnePostConstraint sum.
"""Contact contribution to post-constraint body wrenches, including adhesion."""

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.contact.core.contact_force import contact_force
from neuron_sim.solver.postconstraint.postconstraint_contact_wrench.reference import postconstraint_contact_wrench
from neuron_sim.types import Data, Model

OPERATOR = Operator(
    name="postconstraint_adhesion",
    summary="Contact wrenches on bodies after the solve, with adhesive pulls subtracted from the normal force.",
    reference=("postconstraint_adhesion",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def postconstraint_adhesion(m: Model, d: Data, contact_adhesion: np.ndarray) -> np.ndarray:
    """Return (env, body, torque:force) given (env, contact slot) adhesive pulls."""
    local_force = contact_force(m, d)
    if contact_adhesion.shape != local_force.shape[:2]:
        raise ValueError('contact_adhesion must have shape (nenv, ncon_max)')
    local_force[..., 0] -= contact_adhesion
    return postconstraint_contact_wrench(m, d, local_force)
