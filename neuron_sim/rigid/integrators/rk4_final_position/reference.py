# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_support.c (MuJoCo 4.1.0).
# Changes: batched mj_integratePos with pre-scaled increments.
"""Apply an RK4 tangent-space displacement to the step-start configuration."""

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.types import JointType, Model


def rk4_final_position(m: Model, qpos: np.ndarray, increment: np.ndarray) -> np.ndarray:
    """Advance (nenv, nq) from step start; rk4_increment already applied dt to (nenv, nv)."""
    if qpos.ndim != 2 or qpos.shape[1] != m.nq or increment.shape != (qpos.shape[0], m.nv):
        raise ValueError("expected qpos (nenv, nq) and increment (nenv, nv)")
    result = qpos.copy()
    for kind, pos, dof in zip(m.jnt_type, m.jnt_qposadr, m.jnt_dofadr, strict=True):
        if kind in (JointType.HINGE, JointType.SLIDE):
            result[:, pos] += increment[:, dof]
            continue
        if kind == JointType.FREE:
            result[:, pos:pos + 3] += increment[:, dof:dof + 3]
            pos, dof = pos + 3, dof + 3
        result[:, pos:pos + 4] = _math.quat_integrate(qpos[:, pos:pos + 4], increment[:, dof:dof + 3], 1)
    return result
