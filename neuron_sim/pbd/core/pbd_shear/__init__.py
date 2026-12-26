"""Compliant in-plane shear of triangular material patches."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_shear",
    summary="One PBD step of prediction, compliant Jacobi projections of in-plane triangle shear and velocity recovery.",
    reference=("ShearStep", "pbd_shear"),
    kernel=("build", "ShearStep", "BINDING", "emit", "pbd_shear"),
    static=(),
    host=(),
    device_entry="pbd_shear",
    status="simulator",
    internal=False,
)
