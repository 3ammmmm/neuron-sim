"""Joint backlash with bristle presliding friction on one transmission branch."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="drive_reversal",
    summary="Joint backlash, bristle presliding history and transmitted load on one transmission branch.",
    reference=("ReversalResult", "advance"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
    reference_entry="advance",
)
