"""Constraint rows owned by elliptic contact cones."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="constraint_contact_elliptic",
    summary="Constraint rows owned by elliptic contact cones.",
    reference=("run",),
    kernel=("build", "emit", "execute_ops", "sbuf_bytes"),
    static=("BINDING", "STAGES", "Group", "groups", "candidate_table"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
