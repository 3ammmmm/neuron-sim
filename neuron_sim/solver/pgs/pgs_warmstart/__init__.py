"""Transfer of accumulated PGS contact impulses between consecutive frames."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pgs_warmstart",
    summary="Transfer accumulated projected Gauss-Seidel contact impulses between consecutive frames.",
    reference=("pgs_warmstart",),
    kernel=("build", "BINDING", "execute_ops", "emit", "pgs_warmstart"),
    static=(),
    host=(),
    device_entry="pgs_warmstart",
    status="chip",
    internal=False,
)
