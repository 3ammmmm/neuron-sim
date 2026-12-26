"""Joint SPH, quadratic PIC and shared rigid-body step on a dense grid."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_mpm_body",
    summary="Advance SPH particles, quadratic PIC material points and shared rigid bodies in one step.",
    reference=("run",),
    kernel=("build", "Neighbors", "Drag", "Rigid", "GROUPS", "DEFAULTS", "DISCRETE", "BINDING", "Value", "emit",
            "JointKernel", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
