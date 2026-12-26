"""Fused TGS joint and contact substeps with a single generalized Data commit."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="tgs_integrated_solve",
    summary="Run fused TGS joint and contact substeps and commit one generalized Data frame.",
    reference=("solve", "run"),
    kernel=("build", "IntegratedKernel", "emit"),
    static=("BINDING", "joint_groups"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
