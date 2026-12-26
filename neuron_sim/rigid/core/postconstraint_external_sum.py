# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
# Changes: sum batched body wrenches.

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="postconstraint_external_sum",
    summary="Sum of the contact, equality, tendon and user body wrenches.",
    reference=("postconstraint_external_sum",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def postconstraint_external_sum(contact, equality, tendon, user):
    """Sum (nenv, nbody, 6) world torque:force arrays about the same root COM."""
    cfrc_ext = user.copy()
    cfrc_ext += contact
    cfrc_ext += equality
    cfrc_ext += tendon
    return cfrc_ext
