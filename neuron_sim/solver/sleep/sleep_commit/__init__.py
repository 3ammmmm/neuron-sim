"""Maximal-coordinate state commit after the island sleep decision."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sleep_commit",
    summary="Maximal-coordinate state commit after the island sleep decision, with the pre-solve seed.",
    reference=("SleepState", "solver_seed", "run"),
    kernel=("build", "SleepState", "BINDING", "emit", "launch", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="chip",
    internal=False,
)
