"""Batched fixed-frame projection for two maximal-coordinate bodies."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="maximal_fixed",
    summary="Batched fixed-frame projection for two maximal-coordinate bodies.",
    reference=("FixedResult", "run"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)
