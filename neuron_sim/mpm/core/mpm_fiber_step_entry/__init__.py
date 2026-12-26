"""One trilinear PIC advance for models declaring MPM fiber slots."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_fiber_step_entry",
    summary="Fused PIC advance with a fixed fiber ABI, including zero group capacity.",
    reference=("run",),
    kernel=("build",),
    static=("STAGES", "BINDING", "EXTENSION"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
