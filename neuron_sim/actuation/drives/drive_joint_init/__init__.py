"""Identity-aware initialization and one electrothermal frame on shared supplies."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="drive_joint_init",
    summary="Joins drive snapshots by environment identity and advances one electrothermal frame on shared supplies.",
    reference=("KEEP", "COLD", "POINT", "RESTORE", "DriveState", "DriveSnapshot", "JointInitResult", "run"),
    kernel=("build", "DriveState", "DriveSnapshot", "JointInitResult", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
