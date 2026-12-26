"""Two-way coupling of cable ends to body-local anchors."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_rigid_coupling",
    summary="Two-way coupling of cable ends to body-local anchors, advanced as one step.",
    reference=("CableRigidStep", "run"),
    kernel=("build", "FreeMotionResult", "CableRigidStep", "BINDING", "emit", "pack", "unpack", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="chip",
    internal=False,
)
