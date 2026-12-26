"""Compose the CG endpoint decision with the mass preconditioner."""

from typing import NamedTuple

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.primitives.chol import reference as _chol
from neuron_sim.solver.core.solver_final_generalized_force import final_generalized_force
from neuron_sim.primitives.support.reference import full_m, mul_m

OPERATOR = Operator(
    name="cg_committed_pregradient",
    summary="Commit accepted CG candidates and precondition the resulting gradient with the mass matrix.",
    reference=("CommittedPregradient", "cg_committed_pregradient"),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


class CommittedPregradient(NamedTuple):
    qacc: np.ndarray
    efc_force: np.ndarray
    qfrc_constraint: np.ndarray
    grad: np.ndarray
    Mgrad: np.ndarray


def cg_committed_pregradient(model, data, retained_qacc, retained_efc_force,
                             candidate_qacc, candidate_efc_force, accepted):
    """Use the candidate pair only where accepted[env] is true; do not re-run the search."""
    commit = accepted[:, None]
    qacc = np.where(commit, candidate_qacc, retained_qacc)
    efc_force = np.where(commit, candidate_efc_force, retained_efc_force)
    constraint = final_generalized_force(efc_force, data.efc_active, data.efc_J)
    grad = mul_m(model, data, qacc) - data.qfrc_smooth - constraint
    lower, failed = _chol.factor(full_m(model, data))
    if failed.any():
        raise ValueError('CG mass preconditioning requires a positive definite mass matrix')
    return CommittedPregradient(qacc, efc_force, constraint, grad, _chol.solve(lower, grad))
