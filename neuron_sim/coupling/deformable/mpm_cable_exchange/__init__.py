"""Two-way drag exchange between cable segments and an MPM grid."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_cable_exchange",
    summary="Two-way cable exchange on supplied stencils or a particle-built MPM grid.",
    reference=("Exchange", "exchange", "Transfer", "run"),
    kernel=("build", "TransferData", "TransferModel", "prepare", "emit", "execute_ops", "emit_transfer"),
    static=("STAGES", "BINDING", "TRANSFER_BINDING"),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
    pattern="prepared",
    prepare="prepare",
    reference_entry="run",
)
