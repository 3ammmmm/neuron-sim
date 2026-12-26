"""Inverse dynamics: the generalized force that explains a given acceleration."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="inverse",
    summary="Inverse-dynamics force assembly, with the discrete-time acceleration conversion.",
    reference=("discrete_acc", "run"),
    kernel=("build", "emit", "sbuf_bytes"),
    static=("STAGES", "BINDING", "euler_damping", "check_options"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
