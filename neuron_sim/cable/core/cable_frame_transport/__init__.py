"""Rotation-minimizing frames and material angles on open cable chains."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_frame_transport",
    summary="Transported reference frames, spun directors and unwrapped hinge twist on open cable chains.",
    reference=("CableFrames", "run"),
    kernel=("build", "CableFrames", "BINDING", "emit", "inputs", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
