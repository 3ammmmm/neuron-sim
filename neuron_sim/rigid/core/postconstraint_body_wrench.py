# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
# Changes: C -> NumPy, batched local body operation.
"""Local wrench from mj_rnePostConstraint, before child forces are added."""

from neuron_sim.ops.operator import Operator
from neuron_sim.primitives.vector_math import reference as _math

OPERATOR = Operator(
    name="postconstraint_body_wrench",
    summary="Local body wrench after the constraint solve, before child forces are added.",
    reference=("postconstraint_body_wrench",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def postconstraint_body_wrench(cinert, cvel, cacc, cfrc_ext):
    """Return (..., 6) torque:force in the same COM frame as the inputs."""
    cfrc_body = _math.inert_mul(cinert, cacc)
    momentum = _math.inert_mul(cinert, cvel)
    return cfrc_body + _math.motion_cross_force(cvel, momentum) - cfrc_ext
