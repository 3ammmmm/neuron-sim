"""History-based revolute joint targets with coupled implicit feedback."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pd_periodic_track",
    summary="Periodic coupled PD. Only the number of axes is static.",
    reference=("Phase", "History", "StepResult", "step"),
    kernel=("build", "Phase", "History", "StepResult", "BINDING", "execute_ops", "emit", "bind", "unpack", "step"),
    static=(),
    host=(),
    device_entry="step",
    reference_entry="step",
    status="simulator",
    internal=False,
)
