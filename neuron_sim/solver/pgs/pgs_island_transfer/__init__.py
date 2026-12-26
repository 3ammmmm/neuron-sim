"""One frame of mixed rigid-body PGS with island-independent history."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pgs_island_transfer",
    summary="One frame of mixed-row rigid-body projected Gauss-Seidel with island-independent history transfer.",
    reference=("EQUALITY", "LIMIT", "CONTACT", "IslandHistory", "IslandTransfer", "pgs_island_transfer"),
    kernel=("build", "HISTORY", "BINDING", "execute_ops", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
