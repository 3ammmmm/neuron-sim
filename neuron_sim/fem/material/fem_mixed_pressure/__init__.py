"""Explicit mixed displacement/pressure rounds for linear tetrahedra."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_mixed_pressure",
    summary="Explicit mixed displacement/pressure rounds for linear tetrahedra.",
    reference=("FemMixedPressure", "fem_mixed_pressure"),
    kernel=("build", "BINDING", "FemMixedPressure", "emit", "MixedKernel", "fem_mixed_pressure"),
    static=(),
    host=(),
    device_entry="fem_mixed_pressure",
    status="simulator",
    internal=False,
)
