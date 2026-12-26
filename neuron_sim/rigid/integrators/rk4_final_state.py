# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_forward.c (MuJoCo 4.1.0).
# Changes: compose batched RK4 writebacks.
"""Final qpos, qvel and act writeback of mj_RungeKutta."""

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.rigid.integrators.rk4_final_position.reference import rk4_final_position
from neuron_sim.rigid.integrators.rk4_final_velocity.reference import rk4_final_velocity
from neuron_sim.rigid.integrators.rk4_finish_act import rk4_finish_act
from neuron_sim.rigid.integrators.rk4_increment import rk4_increment
from neuron_sim.types import Data, Model

OPERATOR = Operator(
    name="rk4_final_state",
    summary="Finish an RK4 step from the step-start state and four stage derivative triples.",
    reference=("run",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def run(m: Model, initial: Data, derivatives) -> Data:
    """Finish from step start and four (RKMK position rate, qacc, act_dot) triples."""
    rates = (np.stack(field, axis=1) for field in zip(*derivatives, strict=True))
    dqpos, dqvel, dact = rk4_increment(*rates, timestep=m.opt.timestep)
    return initial.replace(qpos=rk4_final_position(m, initial.qpos, dqpos),
                           qvel=rk4_final_velocity(initial.qvel, dqvel),
                           act=rk4_finish_act(m, initial.act, dact))
