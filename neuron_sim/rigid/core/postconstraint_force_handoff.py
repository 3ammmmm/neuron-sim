# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
# Changes: compose batched force passes.

from neuron_sim.ops.operator import Operator
from neuron_sim.rigid.core.postconstraint_body_wrench import postconstraint_body_wrench
from neuron_sim.rigid.core.postconstraint_external_sum import postconstraint_external_sum
from neuron_sim.solver.postconstraint.postconstraint_force_scan.reference import postconstraint_force_scan

OPERATOR = Operator(
    name="postconstraint_force_handoff",
    summary="External and internal body force fields after the constraint solve.",
    reference=("postconstraint_force_handoff",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def postconstraint_force_handoff(model, data, contact, equality, tendon, user):
    """Replace both force fields from current root-COM torque:force contributions."""
    cfrc_ext = postconstraint_external_sum(contact, equality, tendon, user)
    net_force = postconstraint_body_wrench(data.cinert, data.cvel, data.cacc, cfrc_ext)
    return data.replace(cfrc_ext=cfrc_ext, cfrc_int=postconstraint_force_scan(model, net_force))
