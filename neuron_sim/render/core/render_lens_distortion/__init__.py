"""Dynamic Brown-Conrady sampling coordinates and ideal camera rays for batched views."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="render_lens_distortion",
    summary="Brown-Conrady sampling maps and ideal camera rays for batched camera views.",
    reference=("LensMap", "render_lens_distortion"),
    kernel=("build", "LensMap", "BINDING", "LensSpec", "bind", "emit", "render_lens_distortion"),
    static=(),
    host=(),
    device_entry="render_lens_distortion",
    status="simulator",
    internal=False,
)
