"""Explicit impulse exchange between MPM grid nodes and bound FEM triangles."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_fem_coupling",
    summary="One grid and triangle impulse exchange followed by particle velocity transfer and advection.",
    reference=("MpmFemCoupling", "mpm_fem_coupling"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=False,
)
