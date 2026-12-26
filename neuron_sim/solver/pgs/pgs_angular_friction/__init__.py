"""Fixed-sweep projected Gauss-Seidel for pure torque impulses at rigid contacts."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pgs_angular_friction",
    summary="Fixed-sweep projected Gauss-Seidel for pure torque impulses at rigid contacts.",
    reference=("pgs_angular_friction",),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)
