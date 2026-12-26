"""Newtonian MPM viscous stress on a supplied stencil with node-owned force reductions."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_viscous_stress",
    summary="Newtonian shear and bulk viscous stress on an existing spatial MPM stencil.",
    reference=("ViscousResult", "scatter"),
    kernel=("build", "BINDING", "emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
    reference_entry="scatter",
)
