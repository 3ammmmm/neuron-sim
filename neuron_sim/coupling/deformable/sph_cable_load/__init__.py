"""Distributed SPH boundary loads on moving cable centerlines."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_cable_load",
    summary="Evaluate two-way SPH boundary loads on cable quadrature samples and distribute them to nodes.",
    reference=("CableLoad", "run"),
    kernel=("build", "CableLoad", "emit", "prepare", "run"),
    static=("STAGES", "BINDING", "Samples"),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
