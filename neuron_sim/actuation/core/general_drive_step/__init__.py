"""One drive frame: current actuator forces and the committed drive history."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="general_drive_step",
    summary="One drive frame that evaluates actuator forces and commits activation and chamber pressure history.",
    reference=("run",),
    kernel=("build", "emit", "sbuf_bytes"),
    static=("STAGES", "BINDING", "with_chambers", "scalar_view"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
