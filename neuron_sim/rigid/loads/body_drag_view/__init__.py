"""Directional drag on body-mounted samples in an affine flow."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="body_drag_view",
    summary="Directional drag on body-mounted samples in a runtime affine flow, summed into body loads.",
    reference=("BodyDragView", "body_drag_view"),
    kernel=("build", "BINDING", "BodyDragView", "emit", "DragKernel", "body_drag_view"),
    static=(),
    host=(),
    device_entry="body_drag_view",
    status="simulator",
    internal=False,
)
