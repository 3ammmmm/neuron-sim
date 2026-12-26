"""Spatially varying MPM body loads on a supplied particle stencil."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_spatial_load",
    summary="Affine body-force fields in moving boxes deposited on the MPM grid with region reaction impulses.",
    reference=("mpm_spatial_load",),
    kernel=("build", "BINDING", "emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
