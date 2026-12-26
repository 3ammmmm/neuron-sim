"""Variable transmission with a power port conjugate to its signed ratio."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="variable_ratio_drive",
    summary="Variable-ratio drive with separate load and ratio-setter power ports.",
    reference=("VariableRatioResult", "run"),
    kernel=("build", "VariableRatioResult", "BINDING", "emit", "prepare", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
