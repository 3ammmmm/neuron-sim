"""Per-environment texture streaming demand from visible camera samples."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="texture_page_requests",
    summary="Ranks missing texture pages by visible sample weight in one request queue per environment.",
    reference=("TexturePageRequests", "texture_page_requests"),
    kernel=("build", "BINDING", "TexturePageRequests", "RequestSpec", "bind", "emit", "texture_page_requests"),
    static=(),
    host=(),
    device_entry="texture_page_requests",
    status="simulator",
    internal=False,
)
