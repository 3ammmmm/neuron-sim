"""Per-episode joint and DOF load utilization, excess, overload duration and peaks."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="joint_load_envelope",
    summary="Track per-episode load utilization, excess, overload duration and peaks for each DOF and joint.",
    reference=("LoadView", "JointLoadEnvelope", "joint_load_envelope"),
    kernel=("build", "BINDING", "bind", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
