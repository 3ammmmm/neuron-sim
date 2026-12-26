"""Correct reduced velocities with noslip and commit maximal-coordinate sleep history in one step."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sleep_after_noslip",
    summary="Corrects reduced velocities with noslip and commits maximal-coordinate sleep history in one step.",
    reference=("run",),
    kernel=("build", "emit"),
    static=("STAGES", "SOLVE_READS", "SOLVE_WRITES", "BINDING", "FIELDS"),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
    pattern="segment",
)
