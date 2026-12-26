"""Hybrid position and force drives in frozen Cartesian task frames."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pd_hybrid_force",
    summary="Hybrid position and force drives in frozen task frames with one shared implicit solve.",
    reference=("HybridResult", "step"),
    kernel=("build", "BINDING", "HybridResult", "emit", "bind", "step"),
    static=(),
    host=(),
    device_entry="step",
    status="simulator",
    internal=False,
    reference_entry="step",
)
