"""Compliant attachments between embedded FEM points and PBD material points."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_pbd_binding",
    summary="Compliant XPBD attachments between embedded FEM points and PBD material points.",
    reference=("FemPbdProjection", "project"),
    kernel=("build", "BINDING", "FemPbdProjection", "emit", "pack", "run", "project"),
    static=(),
    host=(),
    device_entry="project",
    status="simulator",
    internal=False,
    reference_entry="project",
)
