# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: PrimalEvalFriction per-row slopes.
import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="search_friction_derivatives",
    summary="Slope and curvature of each friction-loss row's cost at a trial step.",
    reference=("search_friction_derivatives",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def search_friction_derivatives(Jaref, Jv, alpha, efc_D, efc_frictionloss):
    """Return slope and curvature per (environment, row); alpha is scalar or per environment."""
    residual = Jaref + np.asarray(alpha, dtype=Jaref.dtype)[..., None] * Jv
    bound = efc_frictionloss / np.where(efc_D != 0, efc_D, 1e-15)
    quadratic = np.abs(residual) < bound
    gradient = np.where(quadratic, efc_D * residual, np.where(residual <= -bound, -efc_frictionloss, efc_frictionloss))
    return gradient * Jv, np.where(quadratic, efc_D * Jv * Jv, 0)
