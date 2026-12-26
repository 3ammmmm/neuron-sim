"""Two tension-only drives acting against each other on a shared joint system."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="actuator_antagonistic",
    summary="Two bounded tension drives coupled through a runtime dense joint inertia.",
    reference=("DriveResult", "step"),
    kernel=("build", "BINDING", "DriveResult", "emit", "bind", "step"),
    static=(),
    host=(),
    device_entry="step",
    status="simulator",
    internal=False,
    reference_entry="step",
)
