"""Compaction of narrowphase candidates into fixed contact slots."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="contact_compact",
    summary="Select the active narrowphase candidates and write them into the fixed contact slots.",
    reference=("assemble", "compact"),
    kernel=("build", "BLOCK", "BINDING", "execute_ops", "emit_compact", "streamed"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
    reference_entry="compact",
)
