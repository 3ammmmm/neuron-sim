"""Composite rigid-body inertia and the joint-space mass matrix in lower CSR form."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="crb",
    summary="Composite rigid-body inertia and lower-CSR joint-space mass, including tendon armature.",
    reference=("run",),
    kernel=("build", "emit", "sbuf_bytes"),
    static=("BINDING", "indices"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
