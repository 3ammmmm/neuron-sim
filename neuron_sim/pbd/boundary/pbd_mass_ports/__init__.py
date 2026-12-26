"""Open mass exchange followed by a batched compliant distance step."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_mass_ports",
    summary="Open-boundary mass exchange through node ports, compliant distance projection and momentum recovery.",
    reference=("MassPortStep", "pbd_mass_ports"),
    kernel=("build", "BINDING", "MassPortStep", "emit", "pbd_mass_ports"),
    static=(),
    host=(),
    device_entry="pbd_mass_ports",
    status="simulator",
    internal=False,
)
