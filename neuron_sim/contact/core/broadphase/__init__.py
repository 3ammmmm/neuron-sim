"""Static-pose broadphase pair filter."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="broadphase",
    summary="Static-pose broadphase pair tests with sphere, plane and world-AABB filters.",
    reference=("run",),
    kernel=("build", "execute_ops", "emit", "sbuf_bytes"),
    static=("BINDING", "STAGES", "tables", "squared_limit", "coefficients"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
