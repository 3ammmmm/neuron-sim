# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: batched initial limit direction.
"""First primal Newton direction after the candidate choice from MuJoCo's engine_forward.c."""
from dataclasses import dataclass

import numpy as np

from neuron_sim.solver.newton_directions.newton_direction.reference import newton_direction
from neuron_sim.solver.newton.newton_generalized_gradient import newton_generalized_gradient
from neuron_sim.solver.core.solver_common.reference import init_context
from neuron_sim.primitives.support.reference import full_m


@dataclass(frozen=True)
class InitialLimitDirection:
    use_warmstart: np.ndarray
    qacc: np.ndarray
    active: np.ndarray
    grad: np.ndarray
    direction: np.ndarray


def newton_initial_limit_direction(model, data):
    """Choose the lower-cost start and compute its first Newton direction for limit rows."""
    warm = init_context(model, data, data.qacc_warmstart)
    smooth = init_context(model, data, data.qacc_smooth)
    use_warmstart = warm.cost <= smooth.cost
    select = use_warmstart[:, None]
    qacc = np.where(select, warm.qacc, smooth.qacc)
    efc_force = np.where(select, warm.efc_force, smooth.efc_force)
    active = np.where(select, warm.active, smooth.active)
    grad = newton_generalized_gradient(model, data, qacc, efc_force).grad
    weight = np.where(active, data.efc_D, 0)
    hessian = full_m(model, data) + data.efc_J.swapaxes(1, 2) @ (weight[..., None] * data.efc_J)
    return InitialLimitDirection(use_warmstart, qacc, active, grad, newton_direction(hessian, grad))
