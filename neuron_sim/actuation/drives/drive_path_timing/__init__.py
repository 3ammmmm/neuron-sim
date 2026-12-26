"""Local time scaling for batched coupled joint paths."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="drive_path_timing",
    summary="Signed path timing with coupled inverse dynamics for batched joint paths.",
    reference=("StepResult", "step"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    reference_entry="step",
    status="simulator",
    internal=False,
)
