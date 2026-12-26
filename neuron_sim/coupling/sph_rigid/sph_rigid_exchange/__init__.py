"""SPH and rigid-body exchange with sample ownership resolved through walls."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_rigid_exchange",
    summary="Resolve wall ownership of boundary samples, then exchange loads and advance fluid and rigid bodies once.",
    reference=("Exchange", "run"),
    kernel=("build", "Exchange", "emit", "bind", "run"),
    static=("STAGES", "STATE", "BINDING"),
    host=(),
    device_entry="run",
    status="chip",
    internal=False,
)
