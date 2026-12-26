"""Finite-rate interphase partition of one species on a two-material MPM grid."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_species_partition",
    summary="Explicit finite-rate species exchange between two MPM materials across shared and adjacent grid nodes.",
    reference=("SpeciesPartition", "interface_nodes", "run"),
    kernel=("build", "BINDING", "ParticleData", "SpeciesPartition", "Grid", "execute_ops", "emit", "prepare", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
