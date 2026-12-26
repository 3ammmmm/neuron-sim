"""Renders every camera of every environment from the current world poses in one launch."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="batch_camera",
    summary="Renders every camera of every environment from the current world poses in one launch.",
    reference=("run",),
    kernel=("build", "build_resident"),
    static=("BINDING", "prepare_terrain"),
    host=("BatchCamera", "CHAIN", "run"),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
