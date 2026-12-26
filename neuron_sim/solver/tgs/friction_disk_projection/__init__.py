"""Coulomb friction disk projection with a fixed normal impulse."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="friction_disk_projection",
    summary="Project tangential friction impulses onto the Coulomb disk of a fixed normal impulse.",
    reference=("friction_disk_projection",),
    kernel=("build", "BINDING", "emit", "friction_disk_projection"),
    static=(),
    host=(),
    device_entry="friction_disk_projection",
    status="chip",
    internal=False,
)
