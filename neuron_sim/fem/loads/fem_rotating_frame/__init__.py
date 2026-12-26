"""Consistent fictitious loads on linear tetrahedra in a moving frame."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_rotating_frame",
    summary="Consistent translation, centrifugal, Coriolis and Euler frame loads on linear tetrahedra.",
    reference=("FemRotatingFrame", "fem_rotating_frame"),
    kernel=("build", "BINDING", "FemRotatingFrame", "emit", "FrameKernel", "fem_rotating_frame"),
    static=(),
    host=(),
    device_entry="fem_rotating_frame",
    status="simulator",
    internal=False,
)
