"""Opposing efc_J rows for one selected pyramidal friction direction."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pyramid_row_pair",
    summary="Opposing constraint Jacobian rows for one selected pyramidal friction direction.",
    reference=("pyramid_row_pair",),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
    pattern="emitter",
)
