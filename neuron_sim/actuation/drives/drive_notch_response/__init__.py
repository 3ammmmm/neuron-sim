"""Second-order motor request notch followed by a limited series-elastic drive."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="drive_notch_response",
    summary="Notch-filtered motor request driving a limited series-elastic actuator for one step.",
    reference=("NotchResult", "step"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
    reference_entry="step",
)
