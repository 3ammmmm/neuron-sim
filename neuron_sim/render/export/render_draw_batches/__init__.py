"""Stable indexed draws from an external renderer's packed visibility frame."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="render_draw_batches",
    summary="Stable indexed draw batches grouped from a renderer's packed visibility frame.",
    reference=("RenderDrawBatches", "run"),
    kernel=("build", "BINDING", "RenderDrawBatches", "DrawSpec", "bind", "DrawKernel", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
    pattern="prepared",
    prepare="bind",
)
