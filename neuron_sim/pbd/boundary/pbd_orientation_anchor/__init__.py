"""Distributed XPBD swing anchors on oriented material triangles."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_orientation_anchor",
    summary="Jacobi XPBD swing constraints aligning a material triangle normal with a target axis.",
    reference=("OrientationAnchor", "pbd_orientation_anchor"),
    kernel=("build", "BINDING", "EPS", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
