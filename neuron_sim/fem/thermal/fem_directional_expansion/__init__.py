"""Multiplicative thermal expansion in tetrahedral material axes."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_directional_expansion",
    summary="Multiplicative thermal expansion in tetrahedral material axes.",
    reference=("FemDirectionalExpansion", "fem_directional_expansion"),
    kernel=("build", "BINDING", "FemDirectionalExpansion", "emit", "ExpansionKernel", "fem_directional_expansion"),
    static=(),
    host=(),
    device_entry="fem_directional_expansion",
    status="simulator",
    internal=False,
)
