"""Warm-started velocity projected Gauss-Seidel for equality, joint and tendon limit, and friction-loss rows."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pgs_mixed_history",
    summary="Warm-started velocity projected Gauss-Seidel for equality, joint and tendon limit, and friction-loss rows.",
    reference=("MixedHistory", "MixedStep", "pgs_mixed_history"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)
