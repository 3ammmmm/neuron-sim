"""Ordered XPBD coincidence constraints between MPM particles and PBD nodes with one-step history."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_pbd_attachment",
    summary="Ordered XPBD coincidence constraints between MPM particles and PBD nodes with one-step history.",
    reference=("run",),
    kernel=("build", "emit", "AttachmentKernel", "run"),
    static=("STAGES", "History", "Result", "BINDING"),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
