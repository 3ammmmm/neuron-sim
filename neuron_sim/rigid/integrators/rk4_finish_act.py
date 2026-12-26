# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_forward.c, src/engine/engine_support.c (MuJoCo 4.1.0).
# Changes: batched, step-scaled increments; grouped mj_nextActivation.
"""RK4 activation writeback for the actuator groups supported by the NumPy reference."""

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.rigid.integrators.integrate_euler.static import integration_tables
from neuron_sim.types import DynType, Model

OPERATOR = Operator(
    name="rk4_finish_act",
    summary="Apply the step-scaled RK4 activation increment and clamp the limited activations.",
    reference=("rk4_finish_act",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def rk4_finish_act(m: Model, act: np.ndarray, act_increment: np.ndarray) -> np.ndarray:
    """Apply the step-scaled increment to the original (nenv, na) state."""
    if act.ndim != 2 or act.shape[1] != m.na or act_increment.shape != act.shape:
        raise ValueError("act and act_increment must both have shape (nenv, na)")
    result = act.copy()
    _, activations, _ = integration_tables(m)
    for kind, limited, disabled, addresses, owners in activations:
        if not disabled:
            delta = act_increment[:, addresses]
            if kind == DynType.FILTEREXACT:
                timestep = act.dtype.type(m.opt.timestep)
                tau = np.maximum(m.actuator_dynprm[owners, 0], act.dtype.type(1e-15))
                delta = (delta / timestep) * tau * (1 - np.exp(-timestep / tau))
            result[:, addresses] += delta
        if limited:
            result[:, addresses] = np.clip(result[:, addresses], m.actuator_actrange[owners, 0],
                                           m.actuator_actrange[owners, 1])
    return result
