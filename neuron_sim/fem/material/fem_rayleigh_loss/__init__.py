"""Rayleigh damping on a reference mesh of linear tetrahedra."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_rayleigh_loss",
    summary="Rayleigh damping on a reference mesh of linear tetrahedra.",
    reference=("FemRayleighLoss", "fem_rayleigh_loss"),
    kernel=("build", "FemRayleighLoss", "BINDING", "emit", "fem_rayleigh_loss"),
    static=(),
    host=(),
    device_entry="fem_rayleigh_loss",
    status="simulator",
    internal=False,
)
