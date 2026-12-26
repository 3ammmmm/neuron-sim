"""Batched unconstrained rigid-body step in world coordinates."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="maximal_free_motion",
    summary="Batched unconstrained rigid-body step in world coordinates.",
    reference=("FreeMotionResult", "run"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)
