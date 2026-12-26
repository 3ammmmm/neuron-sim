"""World angular momentum and material rotation of cable sections."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_section_motion",
    summary="World angular momentum, endpoint torques and rotation update of rigid cable sections.",
    reference=("CableSectionMotion", "run"),
    kernel=("build", "CableSectionMotion", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
