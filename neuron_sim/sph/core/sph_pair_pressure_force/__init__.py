"""Symmetric SPH pressure force for one supplied pair per environment."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_pair_pressure_force",
    summary="Symmetric SPH pressure force for one supplied particle pair per environment.",
    reference=("sph_pair_pressure_force",),
    kernel=("build", "BINDING", "emit", "sph_pair_pressure_force"),
    static=(),
    host=(),
    device_entry="sph_pair_pressure_force",
    status="simulator",
    internal=False,
)
