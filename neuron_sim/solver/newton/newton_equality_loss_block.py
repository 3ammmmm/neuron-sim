# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: batched mass, equality and loss rows only.
"""Newton curvature restricted to equality and friction-loss rows."""

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.solver.newton.newton_equality_curvature.reference import equality_curvature
from neuron_sim.solver.newton.newton_friction_curvature.reference import friction_curvature
from neuron_sim.solver.newton.newton_mass_base.reference import mass_base

OPERATOR = Operator(
    name="newton_equality_loss_block",
    summary="Newton curvature of the mass matrix, equality rows and friction-loss rows.",
    reference=("equality_loss_block",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def equality_loss_block(m, d, residual):
    """Return (nenv, nv, nv) from raw d.M, row fields and (nenv, nf) loss residuals."""
    layout = make_constraint_layout(m)
    eq = slice(0, layout.ne)
    block = equality_curvature(mass_base(m, d), d.efc_J[:, eq], d.efc_D[:, eq], d.efc_active[:, eq])
    for index in range(layout.nf):
        row = layout.ne + index
        weight = np.where(d.efc_active[:, row], d.efc_D[:, row], 0)
        block += friction_curvature(d.efc_J[:, row], weight, d.efc_frictionloss[:, row], residual[:, index])
    return block
