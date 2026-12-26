# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: batched PrimalUpdateGrad.
from dataclasses import dataclass

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.primitives.support.reference import mul_m

OPERATOR = Operator(
    name="newton_generalized_gradient",
    summary="Primal Newton gradient at a trial acceleration and row forces.",
    reference=("GeneralizedGradient", "newton_generalized_gradient"),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


@dataclass(frozen=True)
class GeneralizedGradient:
    Ma: np.ndarray
    qfrc_constraint: np.ndarray
    grad: np.ndarray


def newton_generalized_gradient(model, data, qacc, efc_force):
    """Evaluate the primal gradient at the supplied trial acceleration and row forces."""
    Ma = mul_m(model, data, qacc)
    qfrc_constraint = np.einsum('erv,er->ev', data.efc_J, efc_force)
    return GeneralizedGradient(Ma, qfrc_constraint, Ma - data.qfrc_smooth - qfrc_constraint)
