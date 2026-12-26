# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
# Changes: C -> NumPy, batched local body operation.
"""Pre-accumulation body wrench, adapted to resident NKI tiles."""

from neuron_sim.ops.operator import Operator
from neuron_sim.primitives.vector_math import kernel as _math

OPERATOR = Operator(
    name="post_body_net_force",
    summary="Net wrench of each body before accumulation, from inertia, velocity, acceleration and external wrench.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def emit(cx, cinert, cvel, cacc, cfrc_ext):
    """Return a caller-owned torque:force tile, with one independent row per body."""
    force = _math.emit_inert_mul(cx, cinert, cacc)
    momentum = _math.emit_inert_mul(cx, cinert, cvel)
    correction = _math.emit_motion_cross_force(cx, cvel, momentum)
    cx.release(momentum)
    cx.issue('add', force, force, correction)
    cx.release(correction)
    cx.issue('sub', force, force, cfrc_ext)
    return force
