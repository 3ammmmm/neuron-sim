"""Directed world-frame contact loads from committed contact slots."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="contact_wrench_view",
    summary="Directed contact loads from committed slots, without a solver launch.",
    reference=("contact_wrench_view",),
    kernel=("build", "BINDING", "bind", "emit", "contact_wrench_view"),
    static=(),
    host=(),
    device_entry="contact_wrench_view",
    status="simulator",
    internal=False,
)
