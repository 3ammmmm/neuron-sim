"""Coupled warp and weft stretch projection on triangular UV charts."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_woven_response",
    summary="Coupled warp and weft stretch projection with separate tension and compression compliance.",
    reference=("WovenResponseStep", "pbd_woven_response"),
    kernel=("build", "Model", "WovenResponseStep", "BINDING", "emit", "prepare", "pbd_woven_response"),
    static=(),
    host=(),
    device_entry="pbd_woven_response",
    status="simulator",
    internal=False,
)
