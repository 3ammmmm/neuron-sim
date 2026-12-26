"""Tetrahedral load assembly and semi-implicit nodal integration."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_nodal_step",
    summary="Assemble tetrahedral element forces on the nodes and advance free nodes by semi-implicit Euler.",
    reference=("FemNodalStep", "fem_nodal_step"),
    kernel=("build", "BINDING", "FemNodalStep", "emit", "NodalKernel", "fem_nodal_step"),
    static=(),
    host=(),
    device_entry="fem_nodal_step",
    status="chip",
    internal=False,
)
