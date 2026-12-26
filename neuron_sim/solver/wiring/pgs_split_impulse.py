"""Binds the contact rows of the last step to pgs_split_impulse on free bodies and corrects qpos."""

import numpy as np

from neuron_sim import ops
from neuron_sim.rigid.core.solve_m import reference as solve_m
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.solver.wiring import _coordinates
from neuron_sim.types import ConstraintType


def run(sim, efc_J, efc_pos, efc_margin, efc_active, qLD, qLDiagInv, qpos, qvel, *,
        slop, beta, max_speed, iterations):
    """Push penetrating free bodies apart in ``qpos`` without changing ``qvel``.

    Needs a model whose joints are all free joints: the operator's body-space rows are then the
    columns of ``efc_J`` of each free joint (world translation, local rotation). One normal row per
    contact slot: the first row of a frictionless or elliptic contact, the mean of the first two rows
    of a pyramidal contact. Penetration is ``efc_margin - efc_pos``; the response is ``M^-1 J^T``
    from the factored mass matrix of the step. Returns the corrected ``qpos`` with the operator's
    ``bias``, ``impulse`` and ``pseudo_velocity``.
    """
    dtype = qpos.dtype
    model = sim._model.cast(dtype)
    _, qpos_address, dof_address = _coordinates.free_bodies(model, 'pgs_split_impulse')
    layout = make_constraint_layout(model)
    first = layout.contact_efc_address[layout.contact_efc_address >= 0]
    normal = efc_J[:, first].copy()
    pyramid = layout.efc_type[first] == ConstraintType.CONTACT_PYRAMIDAL
    normal[:, pyramid] = (efc_J[:, first[pyramid]] + efc_J[:, first[pyramid] + 1]) / 2
    response = solve_m.solve(model, qLD, qLDiagInv, normal)
    dofs = dof_address[:, None] + np.arange(6)
    coordinates = qpos_address[:, None] + np.arange(7)
    bias, impulse, pseudo, corrected, _ = ops.reference('pgs_split_impulse')(
        normal[..., dofs], response[..., dofs], efc_margin[:, first] - efc_pos[:, first], np.asarray(slop, dtype),
        efc_active[:, first], qpos[:, coordinates], qvel[:, dofs], dtype.type(model.opt.timestep),
        dtype.type(beta), dtype.type(max_speed), int(iterations))
    result = qpos.copy()
    result[:, coordinates] = corrected
    return {'qpos': result, 'bias': bias, 'impulse': impulse, 'pseudo_velocity': pseudo}
