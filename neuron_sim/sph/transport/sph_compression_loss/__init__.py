"""Approach-only SPH artificial viscosity with pair work and per-particle specific heating."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_compression_loss",
    summary="Approach-only SPH artificial viscosity with pair forces, pair power and specific heating.",
    reference=("sph_compression_loss",),
    kernel=("build", "BINDING", "emit", "sph_compression_loss"),
    static=(),
    host=(),
    device_entry="sph_compression_loss",
    status="simulator",
    internal=False,
)
