# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: isolate PrimalSearch equality derivatives.

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="ls_equality_derivatives",
    summary="Slope and curvature of one equality row's cost at a trial step.",
    reference=("ls_equality_derivatives",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def ls_equality_derivatives(Jaref, Jv, efc_D, alpha):
    """Return row cost slope and curvature at alpha, with the broadcast input shape."""
    initial_slope = Jv * (efc_D * Jaref)
    curvature = Jv * efc_D * Jv
    slope = initial_slope + alpha * curvature
    return slope, np.broadcast_to(curvature, np.shape(slope))
