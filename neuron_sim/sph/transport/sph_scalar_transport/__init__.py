"""Conservative SPH transport of passive mass fractions on neighbor slots."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_scalar_transport",
    summary="Conservative SPH transport of passive mass fractions with fixed reservoirs and exchange ledgers.",
    reference=("run",),
    kernel=("build", "BINDING", "execute_ops", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
