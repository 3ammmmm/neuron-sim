"""Axis-wise prescribed motion and support loads for lumped FEM nodes."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_prescribed_motion",
    summary="Per-axis prescribed node motion with constraint impulses and support wrenches for lumped FEM nodes.",
    reference=("FemPrescribedMotion", "fem_prescribed_motion"),
    kernel=("build", "FemPrescribedMotion", "BINDING", "emit", "MotionKernel", "fem_prescribed_motion"),
    static=(),
    host=(),
    device_entry="fem_prescribed_motion",
    status="simulator",
    internal=False,
)
