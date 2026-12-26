# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: dense single-cone assembly.
"""Raw mass plus the current curvature of one elliptic contact."""

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.solver.core.solver_common.static import cone_rows
from neuron_sim.solver.newton.newton_mass_base.reference import mass_base

OPERATOR = Operator(
    name="newton_mass_elliptic",
    summary="Raw mass matrix plus the current Newton curvature of one elliptic contact.",
    reference=("mass_elliptic",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def mass_elliptic(model, data, ctx, cone=0):
    """Return (nenv, nv, nv); cone indexes the elliptic blocks in the Newton context."""
    cones = cone_rows(model)
    rows = cones.rows[cone, cones.valid[cone]]
    jacobian = data.efc_J[:, rows]
    curvature = ctx.h[:, cone, :rows.size, :rows.size]
    diagonal = np.where(ctx.active[:, rows], data.efc_D[:, rows], 0)
    weighted = curvature @ jacobian + diagonal[..., None] * jacobian
    return mass_base(model, data) + jacobian.swapaxes(1, 2) @ weighted
