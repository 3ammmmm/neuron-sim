"""Fixed-round rigid contact solve from free world velocities, with a contact history."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pgs_rigid_step",
    summary="Fixed-round rigid contact solve from free world velocities, with a contact history.",
    reference=("ContactHistory", "RigidStep", "pgs_rigid_step"),
    kernel=("build", "BINDING", "execute_ops", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)
