"""Finish frictionless contact rows with this frame's fixed-slot solver parameters."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="frictionless_slot_finish",
    summary="Finish active frictionless contact rows with the solver parameters of their fixed slots.",
    reference=("frictionless_slot_finish",),
    kernel=("build", "BINDING", "emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)
