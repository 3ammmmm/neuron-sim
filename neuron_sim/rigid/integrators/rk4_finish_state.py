# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_forward.c (MuJoCo 4.1.0).
# Changes: compose batched RK4 writebacks.
"""Caller-context NKI port of the RK4 final state writeback."""

from neuron_sim.ops.operator import Operator
from neuron_sim.rigid.integrators import rk4_commit_activation as _rk4_commit_activation, rk4_final_increment as _rk4_final_increment
from neuron_sim.rigid.integrators.rk4_final_position import kernel as _rk4_final_position
from neuron_sim.rigid.integrators.rk4_final_velocity import kernel as _rk4_final_velocity

OPERATOR = Operator(
    name="rk4_finish_state",
    summary="Emit the RK4 end-state position, velocity and activation from step-start tiles and four derivative rows.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def emit(cx, model, qpos, qvel, act, position_rate, qacc, act_dot):
    """Return fresh end-state tiles from step-start tiles and four derivative rows."""
    dqpos, dqvel, dact = _rk4_final_increment.emit(cx, position_rate, qacc, act_dot, model.opt.timestep)
    position = _rk4_final_position.emit(cx, model, qpos, dqpos)
    cx.release(dqpos)
    velocity = _rk4_final_velocity.emit(cx, qvel, dqvel)
    cx.release(dqvel)
    activation = _rk4_commit_activation.emit(cx, model, act, dact)
    cx.release(dact)
    return position, velocity, activation
