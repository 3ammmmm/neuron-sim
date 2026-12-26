"""Batched control leases with sparse, simultaneous command delivery."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="view_control_ownership",
    summary="Batched control leases resolved from simultaneous bids with sequence and lease history.",
    reference=("ControlCommand", "OwnershipResult", "ControlOwnership"),
    kernel=("build", "BINDING", "OwnershipSpec", "OwnershipResult", "ControlOwnership", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
