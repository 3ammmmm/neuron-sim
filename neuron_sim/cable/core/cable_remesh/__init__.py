"""Conservative remeshing of an ordered cable paid out at its high-arc end."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_remesh",
    summary="Conservative remeshing of an ordered cable paid out at its high-arc end.",
    reference=("Material", "CableMesh", "CableRemesh", "run"),
    kernel=("build", "Material", "CableMesh", "CableRemesh", "BINDING", "emit", "bind", "unpack", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
