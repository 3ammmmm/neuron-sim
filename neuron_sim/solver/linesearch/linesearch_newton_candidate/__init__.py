"""Newton step candidate of the line search from the evaluated slope and curvature."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="linesearch_newton_candidate",
    summary="Newton trial step of the line search from the current point's slope and curvature.",
    reference=("newton_candidate",),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)
