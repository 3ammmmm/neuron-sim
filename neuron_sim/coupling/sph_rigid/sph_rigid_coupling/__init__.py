"""Two-way SPH boundary exchange with semi-implicit fluid and free rigid motion."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_rigid_coupling",
    summary="Two-way SPH boundary sample exchange followed by fluid and free rigid body motion.",
    reference=("sph_rigid_coupling",),
    kernel=("build", "BINDING", "emit", "bind", "execute", "run", "sph_rigid_coupling"),
    static=(),
    host=(),
    device_entry="run",
    status="chip",
    internal=False,
)
