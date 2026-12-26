"""One explicit SPH, tetrahedral solid and rigid support step."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_fem_body",
    summary="Advance SPH particles, tetrahedral solid nodes and linked rigid supports through one explicit step.",
    reference=("sph_fem_body",),
    kernel=("build", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
