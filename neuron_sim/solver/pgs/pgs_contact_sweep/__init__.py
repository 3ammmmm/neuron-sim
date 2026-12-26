"""Fixed-budget contact projected Gauss-Seidel with a joint tangential disk projection."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pgs_contact_sweep",
    summary="Fixed-budget contact projected Gauss-Seidel with a joint tangential disk projection.",
    reference=("pgs_contact_sweep",),
    kernel=("build", "BINDING", "emit", "pgs_contact_sweep"),
    static=(),
    host=(),
    device_entry="pgs_contact_sweep",
    status="chip",
    internal=False,
)
