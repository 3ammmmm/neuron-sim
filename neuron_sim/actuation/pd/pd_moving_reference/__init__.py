"""World-frame implicit pose tracking of a trajectory on a prescribed frame."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pd_moving_reference",
    summary="One fused prescribed-frame pose drive, with world-axis feedback.",
    reference=("MovingReferenceResult", "step"),
    kernel=("build", "BINDING", "MovingReferenceResult", "emit", "bind", "step"),
    static=(),
    host=(),
    device_entry="step",
    reference_entry="step",
    status="simulator",
    internal=False,
)
