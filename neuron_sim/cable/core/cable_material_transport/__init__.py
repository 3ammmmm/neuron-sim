"""Conservative material remap on an ordered open cable."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_material_transport",
    summary="Conservative remap of cable mass, momentum and markers under payout and length change.",
    reference=("Inflow", "Flux", "CableMaterialTransport", "run"),
    kernel=("build", "Inflow", "Flux", "CableMaterialTransport", "BINDING", "emit", "pack", "unpack", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
