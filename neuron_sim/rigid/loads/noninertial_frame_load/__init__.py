"""Rigid-body fictitious loads in translating and rotating environments."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="noninertial_frame_load",
    summary="Fictitious translation, centrifugal, Coriolis and Euler loads on bodies in a moving frame.",
    reference=("NoninertialFrameLoad", "noninertial_frame_load"),
    kernel=("build", "NoninertialFrameLoad", "BINDING", "emit", "LoadKernel", "noninertial_frame_load"),
    static=(),
    host=(),
    device_entry="noninertial_frame_load",
    status="simulator",
    internal=False,
)
