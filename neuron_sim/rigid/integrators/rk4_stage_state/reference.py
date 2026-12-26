# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_forward.c, src/engine/engine_support.c (MuJoCo 4.1.0).
# Changes: C -> batched NumPy.
"""Construct an intermediate mj_RungeKutta state without evaluating dynamics."""

from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.types import Data, JointType, Model


def run(m: Model, initial: Data, derivatives, stage: int) -> Data:
    """Build C's X[stage] for stage 1, 2 or 3 (X[0] is the step start).

    derivatives[j] is (position_rate, qacc, act_dot) for stage j, batched
    like (qvel, qacc, act_dot). Supply the RKMK-corrected position rate
    for noninitial stages, not the uncorrected angular velocity in Data.
    """
    if stage not in (1, 2, 3):
        raise ValueError("intermediate RK4 stage must be 1, 2 or 3")
    weight = (0.5, 0.5, 1.0)[stage - 1]
    position_rate, qacc, act_dot = derivatives[stage - 1]
    timestep = initial.dtype.type(m.opt.timestep)
    velocity = weight * position_rate
    qpos = initial.qpos.copy()
    for kind, pos, dof in zip(m.jnt_type, m.jnt_qposadr, m.jnt_dofadr, strict=True):
        if kind in (JointType.HINGE, JointType.SLIDE):
            qpos[:, pos] += timestep * velocity[:, dof]
            continue
        if kind == JointType.FREE:
            qpos[:, pos:pos + 3] += timestep * velocity[:, dof:dof + 3]
            pos, dof = pos + 3, dof + 3
        qpos[:, pos:pos + 4] = _math.quat_integrate(initial.qpos[:, pos:pos + 4], velocity[:, dof:dof + 3], timestep)
    return initial.replace(qpos=qpos, qvel=initial.qvel + timestep * (weight * qacc),
                           act=initial.act + timestep * (weight * act_dot), time=initial.time + weight * timestep)
