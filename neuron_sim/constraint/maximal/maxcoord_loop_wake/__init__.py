"""Frame-local connectivity and simultaneous point-joint response for maximal-coordinate loops."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="maxcoord_loop_wake",
    summary="Wake dynamic islands and solve their point joints simultaneously.",
    reference=("LoopWakeResult", "run"),
    kernel=("build", "execute_ops", "emit"),
    static=("STAGES", "BINDING"),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
