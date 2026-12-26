"""Addressed pyramidal contact rows assembled with this frame's compact friction records."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pyramid_slot_friction",
    summary="Assemble addressed pyramidal contact rows using this frame's compact friction records.",
    reference=("pyramid_slot_friction",),
    kernel=("build", "BINDING", "emit", "execute_ops", "sbuf_bytes"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)
