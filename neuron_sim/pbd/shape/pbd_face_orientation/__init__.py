"""Unilateral compliant bounds on projected, oriented triangle areas."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_face_orientation",
    summary="Resident Jacobi projection of unilateral signed triangle areas.",
    reference=("FaceOrientationStep", "pbd_face_orientation"),
    kernel=("build", "FaceOrientationStep", "BINDING", "emit", "pbd_face_orientation"),
    static=(),
    host=(),
    device_entry="pbd_face_orientation",
    status="simulator",
    internal=False,
)
