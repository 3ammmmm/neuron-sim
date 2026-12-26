"""Variable-duration XPBD distance substeps that carry history bound to constraint identity."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_variable_history",
    summary="Variable-step XPBD with resident, identity-bound warm starts.",
    reference=("pbd_variable_history",),
    kernel=("build", "FrameHistory", "FrameStep", "BINDING", "emit", "pbd_variable_history"),
    static=(),
    host=(),
    device_entry="pbd_variable_history",
    status="simulator",
    internal=False,
)
