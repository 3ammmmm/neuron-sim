"""Per-edge material switches for one XPBD distance step."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_compliance_switch",
    summary="One resident XPBD frame with dynamic material and force-history policies.",
    reference=("KEEP_FORCE", "RESET", "DISABLE", "pbd_compliance_switch"),
    kernel=("build", "KEEP_FORCE", "RESET", "DISABLE", "BINDING", "Model", "FrameHistory", "FrameStep", "emit",
            "pbd_compliance_switch"),
    static=(),
    host=(),
    device_entry="pbd_compliance_switch",
    status="simulator",
    internal=False,
)
