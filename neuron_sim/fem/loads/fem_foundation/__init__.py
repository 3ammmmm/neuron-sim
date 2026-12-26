"""Distributed spring and dashpot loads on a triangular FEM boundary."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_foundation",
    summary="Bilateral spring and dashpot support loads integrated over a triangular FEM boundary.",
    reference=("FemFoundation", "fem_foundation"),
    kernel=("build", "BINDING", "FemFoundation", "emit", "FoundationKernel", "fem_foundation"),
    static=(),
    host=(),
    device_entry="fem_foundation",
    status="simulator",
    internal=False,
)
