"""Fixed-budget scalar PGS on dynamic rigid-body islands."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pgs_island_step",
    summary="Runtime rigid-body island labels and fixed-budget scalar projected Gauss-Seidel sweeps per island.",
    reference=("IslandStep", "pgs_island_step"),
    kernel=("build", "BINDING", "execute_ops", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
