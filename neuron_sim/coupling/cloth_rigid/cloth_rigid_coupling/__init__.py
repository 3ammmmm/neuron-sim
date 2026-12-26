"""Two-way cloth attachments to maximal-coordinate bodies, advanced as one step."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_rigid_coupling",
    summary="Two-way cloth attachments to maximal-coordinate bodies, advanced as one step.",
    reference=("ClothRigidCoupling", "cloth_rigid_coupling"),
    kernel=("build", "BINDING", "FreeMotionResult", "ClothRigidCoupling", "emit", "cloth_rigid_coupling"),
    static=(),
    host=(),
    device_entry="cloth_rigid_coupling",
    status="simulator",
    internal=False,
)
