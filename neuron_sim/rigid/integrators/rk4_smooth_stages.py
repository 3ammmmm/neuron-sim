# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_forward.c (MuJoCo 4.1.0).
# Changes: batched smooth forward callbacks.
"""Derivative stages of mj_RungeKutta for unconstrained dynamics."""

from neuron_sim.ops.operator import Operator
from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.rigid.integrators.rk4_stage_state import reference as _rk4_stage_state
from neuron_sim.types import Data, JointType, Model

OPERATOR = Operator(
    name="rk4_smooth_stages",
    summary="Evaluate the four smooth forward stages of an RK4 step and their derivative triples.",
    reference=("run",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def run(m: Model, initial: Data, *, forward):
    """Evaluate smooth forward(model, state) four times for _rk4_final_state.run."""
    derivatives = []
    for stage, weight in enumerate((0.0, 0.5, 0.5, 1.0)):
        state = _rk4_stage_state.run(m, initial, derivatives, stage) if stage else initial
        evaluated = forward(m, state)
        rate = state.qvel.copy()
        if stage:
            previous = derivatives[-1][0]
            for kind, dof in zip(m.jnt_type, m.jnt_dofadr, strict=True):
                if kind == JointType.FREE:
                    dof += 3
                elif kind != JointType.BALL:
                    continue
                angular = slice(dof, dof + 3)
                rotation = initial.dtype.type(m.opt.timestep) * (weight * previous[:, angular])
                rate[:, angular] = _math.deriv_expmap(rotation, state.qvel[:, angular])
        derivatives.append((rate, evaluated.qacc, evaluated.act_dot))
    return tuple(derivatives)
