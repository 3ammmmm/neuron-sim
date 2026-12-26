"""Quadratic MPM transfer on a grid with periodic and bounded axes."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_mixed_boundary",
    summary="Runtime quadratic MPM stencil, affine transfer and advection on a mixed periodic and bounded grid.",
    reference=("Transfer", "run"),
    kernel=("build", "BINDING", "Transfer", "ParticleData", "Grid", "emit", "execute_ops", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
