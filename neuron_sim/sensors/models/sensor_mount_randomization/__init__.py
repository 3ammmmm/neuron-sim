"""Per-environment rigid sensor mount errors and committed world mounts."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sensor_mount_randomization",
    summary="Per-environment rigid sensor mount errors composed with support poses into world mounts.",
    reference=("sensor_mount_randomization", "sensor_mount_world"),
    kernel=("build", "BINDING", "MountData", "prepare", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
