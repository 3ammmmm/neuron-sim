"""Zero-rest springs and dashpots that link a material cable to a FEM surface."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_fem_attachment",
    summary="Zero-rest springs and dashpots that link a material cable to a FEM surface.",
    reference=("CableFemAttachment", "run"),
    kernel=("build", "CableFemAttachment", "emit", "prepare", "run"),
    static=("STAGES", "BINDING"),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
