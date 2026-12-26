"""Batched ideal DC link capacitors with branch routing and an upper voltage shunt."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="drive_dc_link",
    summary="One constant-current step of batched DC link capacitors with branch routing and a voltage shunt.",
    reference=("DCLinkResult", "run"),
    kernel=("build", "BINDING", "DCLinkResult", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
