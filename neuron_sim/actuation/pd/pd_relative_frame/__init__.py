"""Implicit pose control in a moving reference frame."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pd_relative_frame",
    summary="Frozen relative-frame implicit PD, with both world frames supplied at launch.",
    reference=("RelativeResult", "step"),
    kernel=("build", "BINDING", "RelativeResult", "emit", "bind", "step"),
    static=(),
    host=(),
    device_entry="step",
    reference_entry="step",
    status="simulator",
    internal=False,
)
