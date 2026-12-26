"""Joint PBD alignment of two directed material axes."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_frame_alignment",
    summary="Jacobi projection that aligns weighted material frames of particle groups with target directions.",
    reference=("FrameAlignment", "pbd_frame_alignment"),
    kernel=("build", "BINDING", "EPS", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
