"""Convected-domain PIC: eight-corner quadrature on a finite quadratic grid."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_convected_domain",
    summary="Force-free PIC step averaging eight convected-corner quadratic stencils with compacted support.",
    reference=("Transfer", "run"),
    kernel=("build", "BINDING", "Transfer", "ParticleData", "SLOTS", "Grid", "emit", "execute_ops", "pack", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
