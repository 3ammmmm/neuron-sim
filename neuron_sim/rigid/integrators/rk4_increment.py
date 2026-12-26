# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_forward.c (MuJoCo 4.1.0).
# Changes: C -> NumPy, explicit environment axis, static loops.
"""Final tangent-space increment from the four supplied RK4 stages."""

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="rk4_increment",
    summary="Weighted sum of the four RK4 stage rates, scaled by the timestep.",
    reference=("rk4_increment",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def rk4_increment(qvel: np.ndarray, qacc: np.ndarray, act_dot: np.ndarray, timestep: float):
    """Reduce (nenv, 4, nv/nv/na) rates to position, velocity and activation increments.

    qvel holds tangent position rates (already RKMK-corrected for rotations).
    The position increment has width nv, not nq; no state is advanced here.
    """
    if qvel.ndim != 3 or qvel.shape[1] != 4 or qacc.shape != qvel.shape:
        raise ValueError("qvel and qacc must both have shape (nenv, 4, nv)")
    if act_dot.ndim != 3 or act_dot.shape[:2] != qvel.shape[:2]:
        raise ValueError("act_dot must have shape (nenv, 4, na)")

    def increment(rates):
        total = np.zeros_like(rates[:, 0])
        for stage, weight in enumerate((1 / 6, 1 / 3, 1 / 3, 1 / 6)):
            total += rates[:, stage] * rates.dtype.type(weight)
        return total * rates.dtype.type(timestep)

    return increment(qvel), increment(qacc), increment(act_dot)
