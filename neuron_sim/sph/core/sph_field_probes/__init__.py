"""Moving SPH probes that read density and carried fields from a particle snapshot."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_field_probes",
    summary="Poly6 probes that sample density, velocity, temperature and concentration from SPH particles.",
    reference=("run",),
    kernel=("build", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
