# Copyright 2021 DeepMind Technologies Limited
# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/solver.py (MuJoCo 4.1.0).
# Changes: single friction row at the selected step.
import numpy as np

from neuron_sim.solver.newton_directions.newton_direction.reference import newton_direction
from neuron_sim.solver.newton.newton_friction_curvature.reference import friction_curvature
from neuron_sim.solver.linesearch.solver_linesearch.reference import LSPoint, _select


def newton_friction_next_direction(lo: LSPoint, hi: LSPoint, qacc, search, mass, qfrc_smooth,
                                   efc_J, efc_aref, efc_D, efc_frictionloss):
    """Solve for the next direction from the final bracket (costs relative to alpha=0).

    Each environment supplies a dense SPD mass and one active friction-loss row.
    """
    best = _select(lo.cost < hi.cost, lo, hi)
    alpha = np.where(best.cost < 0, best.alpha, 0)
    endpoint = qacc + alpha[:, None] * search
    residual = np.einsum('ev,ev->e', efc_J, endpoint) - efc_aref
    efc_force = np.clip(-efc_D * residual, -efc_frictionloss, efc_frictionloss)
    grad = np.einsum('eij,ej->ei', mass, endpoint) - qfrc_smooth - efc_J * efc_force[:, None]
    curvature = friction_curvature(efc_J, efc_D, efc_frictionloss, residual)
    return newton_direction(mass + curvature, grad)
