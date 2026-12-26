"""Reversible adsorption of one SPH mass fraction onto finite wall reservoirs."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_wall_adsorption",
    summary="Reversible exchange of one SPH mass fraction with finite wall reservoirs.",
    reference=("run",),
    kernel=("build", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
