"""Compliant shear locking between two yarns in a triangular UV chart."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_weave_lock",
    summary="Compliant XPBD locking of the angle between two yarn directions on each triangle.",
    reference=("WeaveLockStep", "pbd_weave_lock"),
    kernel=("build", "BINDING", "WeaveModel", "WeaveLockStep", "emit", "pbd_weave_lock"),
    static=(),
    host=(),
    device_entry="pbd_weave_lock",
    status="simulator",
    internal=False,
)
