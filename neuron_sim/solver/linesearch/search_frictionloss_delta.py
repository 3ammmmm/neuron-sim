# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: batched frictionCostDif.
import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="search_frictionloss_delta",
    summary="Change of each friction-loss row's cost between the origin and a trial step.",
    reference=("search_frictionloss_delta",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def search_frictionloss_delta(Jaref, Jv, alpha, efc_D, efc_frictionloss):
    """Return cost(alpha) - cost(0) per (environment, row); alpha is scalar or per environment."""
    candidate = Jaref + np.asarray(alpha, dtype=Jaref.dtype)[..., None] * Jv
    bound = efc_frictionloss / np.where(efc_D != 0, efc_D, 1e-15)
    start_inner = np.abs(Jaref) < bound
    end_inner = np.abs(candidate) < bound

    def cost(residual, inner):
        return np.where(inner, 0.5 * efc_D * residual * residual, efc_frictionloss * (np.abs(residual) - 0.5 * bound))

    change = candidate - Jaref
    same_side = (Jaref <= -bound) == (candidate <= -bound)
    return np.where(start_inner & end_inner, 0.5 * efc_D * change * (candidate + Jaref),
                    np.where(~start_inner & ~end_inner & same_side,
                             efc_frictionloss * np.where(candidate <= -bound, -change, change),
                             cost(candidate, end_inner) - cost(Jaref, start_inner)))
