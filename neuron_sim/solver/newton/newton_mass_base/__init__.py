"""Raw mass term of the Newton matrix, expanded from lower-CSR inertia."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="newton_mass_base",
    summary="Expand the raw lower-CSR inertia into the dense Newton mass term.",
    reference=("mass_base",),
    kernel=("build", "BINDING", "emit_mass_base"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)
